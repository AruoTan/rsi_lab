"""Pure-Python continual learner supporting Monolithic MLP and Slot-EM-EMA.

Implements forward/backward passes, diagonal Fisher regularization, episodic
replay with anchor mixing, and intra-sample closed-form Slot-EM routing paired
with task-decayed slow EMA prototype consolidation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypedDict

from .env import CLASSES_PER_TASK, NUM_DIMS, TOTAL_CLASSES, Sample, TaskSplit
from .harness import HarnessProgram


class ForwardCache(TypedDict, total=False):
    gated_x: List[float]
    pre_h: List[float]
    group_feats: List[List[float]]
    attn_gk: List[List[float]]
    slots: List[List[float]]


def _softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(max(-30.0, min(30.0, z - m))) for z in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _entropy(probs: Sequence[float]) -> float:
    return -sum(p * math.log(max(p, 1e-12)) for p in probs)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class EvalMetrics:
    avg_acc: float
    bwt: float
    forgetting: float
    tail_recall: float
    pred_entropy: float
    eff_rank: float
    channel_snr_ratio: float
    per_task_acc: List[float]


class ContinualLearner:
    """Base learner theta_t trained under an executable HarnessProgram H_t."""

    def __init__(self, harness: HarnessProgram, seed: int = 0) -> None:
        self.harness = harness
        self.policies = harness.compile_all()
        self.rng = random.Random(seed + 77)
        self.params = harness.params

        self.hidden_dim = 16
        self.num_slots = int(round(self.params["num_slots"]))
        self.slot_dim = 6
        self.num_groups = 6  # 24 dims -> 6 groups of 4 channels each
        self.group_dim = 4

        # Monolithic weights: W1 (hidden_dim x NUM_DIMS), b1, W2 (TOTAL_CLASSES x hidden_dim), b2
        scale1 = 0.25 / math.sqrt(NUM_DIMS)
        self.W1 = [[self.rng.gauss(0.0, scale1) for _ in range(NUM_DIMS)] for _ in range(self.hidden_dim)]
        self.b1 = [0.0] * self.hidden_dim

        # Slot-EM weights:
        # Group projector: maps each 4-dim channel group to slot_dim (shared or per-group lightweight proj)
        scale_g = 0.35 / math.sqrt(self.group_dim)
        self.Wg = [
            [[self.rng.gauss(0.0, scale_g) for _ in range(self.group_dim)] for _ in range(self.slot_dim)]
            for _ in range(self.num_groups)
        ]
        # Slow EMA Slot Prototypes (num_slots x slot_dim) - evolved across samples/tasks without BPTT-GRU!
        self.slot_protos = [
            [self.rng.gauss(0.0, 0.25) for _ in range(self.slot_dim)]
            for _ in range(self.num_slots)
        ]

        feat_dim = (self.num_slots * self.slot_dim) if harness.arch_mode == "slot_em" else self.hidden_dim
        scale2 = 0.22 / math.sqrt(feat_dim)
        self.W2 = [[self.rng.gauss(0.0, scale2) for _ in range(feat_dim)] for _ in range(TOTAL_CLASSES)]
        self.b2 = [0.0] * TOTAL_CLASSES

        # EWC anchors & Fisher diagonal approximations
        self.fisher_W2 = [[0.0] * feat_dim for _ in range(TOTAL_CLASSES)]
        self.anchor_W2 = [[w for w in row] for row in self.W2]
        self.fisher_W1 = [[0.0] * NUM_DIMS for _ in range(self.hidden_dim)]
        self.anchor_W1 = [[w for w in row] for row in self.W1]
        self.fisher_Wg = [[[0.0] * self.group_dim for _ in range(self.slot_dim)] for _ in range(self.num_groups)]
        self.anchor_Wg = [[[w for w in row] for row in grp] for grp in self.Wg]

        # Channel statistics for interpretable channel filtering
        self.channel_gates = [1.0] * NUM_DIMS
        self.replay_buffer: List[Tuple[Tuple[float, ...], int, bool]] = []
        self.seen_class_counts = [0] * TOTAL_CLASSES
        self.slot_usage = [0.0] * self.num_slots

    def _update_channel_gates(self, samples: Sequence[Sample]) -> None:
        """Estimate per-channel SNR & cross-task drift and invoke Harness channel_gate_policy."""
        if not samples:
            return
        by_cls: Dict[int, List[Tuple[float, ...]]] = {}
        for s in samples:
            by_cls.setdefault(s.y, []).append(s.x)
        snr_list: List[float] = []
        drift_list: List[float] = []
        for d in range(NUM_DIMS):
            vals = [s.x[d] for s in samples]
            global_mean = sum(vals) / len(vals)
            global_var = sum((v - global_mean) ** 2 for v in vals) / max(1, len(vals))
            between_var = 0.0
            within_var = 0.0
            for c, xs in by_cls.items():
                c_vals = [x[d] for x in xs]
                c_mean = sum(c_vals) / len(c_vals)
                w = len(c_vals) / len(vals)
                between_var += w * (c_mean - global_mean) ** 2
                within_var += w * (sum((v - c_mean) ** 2 for v in c_vals) / max(1, len(c_vals)))
            snr = between_var / (within_var + 1e-4)
            drift = abs(global_mean) + 0.15 * max(0.0, global_var - 1.5)
            snr_list.append(snr)
            drift_list.append(drift)
        self.channel_gates = self.policies["channel_gate_policy"](snr_list, drift_list, self.params)

    def _forward_features(self, x: Sequence[float]) -> Tuple[List[float], ForwardCache]:
        gated_x = [xi * gi for xi, gi in zip(x, self.channel_gates)]
        if self.harness.arch_mode == "monolithic":
            pre_h = [_dot(self.W1[i], gated_x) + self.b1[i] for i in range(self.hidden_dim)]
            h = [max(0.0, z) for z in pre_h]
            return h, {"gated_x": gated_x, "pre_h": pre_h}

        group_feats: List[List[float]] = []
        for g in range(self.num_groups):
            xg = gated_x[g * self.group_dim : (g + 1) * self.group_dim]
            fg = [math.tanh(_dot(self.Wg[g][k], xg)) for k in range(self.slot_dim)]
            group_feats.append(fg)

        slots = [[v for v in proto] for proto in self.slot_protos]
        em_iters = max(1, int(round(self.params["em_iters"])))
        temp = max(0.25, self.params["em_temp"])
        inv_scale = 1.0 / (math.sqrt(self.slot_dim) * temp)
        last_attn: List[List[float]] = []

        for _ in range(em_iters):
            attn_gk = [
                _softmax([_dot(group_feats[g], slots[k]) * inv_scale for k in range(self.num_slots)])
                for g in range(self.num_groups)
            ]
            last_attn = attn_gk
            new_slots: List[List[float]] = []
            for k in range(self.num_slots):
                denom = sum(attn_gk[g][k] for g in range(self.num_groups)) + 1e-4
                agg = [
                    sum(attn_gk[g][k] * group_feats[g][d] for g in range(self.num_groups)) / denom
                    for d in range(self.slot_dim)
                ]
                # Blend aggregated group features with slow prior and apply 1.4x gain for classifier gradient flow.
                new_slots.append([1.4 * (0.80 * agg[d] + 0.20 * self.slot_protos[k][d]) for d in range(self.slot_dim)])
            slots = new_slots

        flat = [v for s in slots for v in s]
        return flat, {"gated_x": gated_x, "group_feats": group_feats, "attn_gk": last_attn, "slots": slots}

    def predict_probs(self, x: Sequence[float], max_class: int) -> Tuple[List[float], List[float], ForwardCache]:
        feat, cache = self._forward_features(x)
        logits = [_dot(self.W2[c], feat) + self.b2[c] for c in range(max_class)]
        return _softmax(logits), feat, cache

    def _slot_group_dtanh(
        self,
        dfeat: Sequence[float],
        group_feats: Sequence[Sequence[float]],
        attn_gk: Sequence[Sequence[float]],
        g: int,
        d: int,
    ) -> float:
        d_fg = 0.0
        for k in range(self.num_slots):
            denom = sum(attn_gk[gg][k] for gg in range(self.num_groups)) + 1e-4
            d_fg += dfeat[k * self.slot_dim + d] * (1.4 * 0.80) * attn_gk[g][k] / denom
        return d_fg * (1.0 - group_feats[g][d] ** 2)

    def _train_step(
        self,
        x: Sequence[float],
        y: int,
        max_class: int,
        lr: float,
        weight: float,
        ewc_lambda: float,
    ) -> float:
        probs, feat, cache = self.predict_probs(x, max_class)
        dlogits = [weight * (probs[c] - (1.0 if c == y else 0.0)) for c in range(max_class)]
        grad_norm_sq = 0.0

        dfeat = [0.0] * len(feat)
        for c in range(max_class):
            dl = dlogits[c]
            self.b2[c] -= lr * dl
            row_w = self.W2[c]
            row_f = self.fisher_W2[c]
            row_a = self.anchor_W2[c]
            for j in range(len(feat)):
                dfeat[j] += dl * row_w[j]
                g = dl * feat[j] + ewc_lambda * row_f[j] * (row_w[j] - row_a[j])
                grad_norm_sq += g * g
                row_w[j] -= lr * max(-2.0, min(2.0, g))

        gated_x = cache["gated_x"]
        if self.harness.arch_mode == "monolithic":
            pre_h = cache["pre_h"]
            for i in range(self.hidden_dim):
                if pre_h[i] <= 0.0:
                    continue
                dh = dfeat[i]
                self.b1[i] -= lr * dh
                row_w = self.W1[i]
                row_f = self.fisher_W1[i]
                row_a = self.anchor_W1[i]
                for d in range(NUM_DIMS):
                    g = dh * gated_x[d] + ewc_lambda * row_f[d] * (row_w[d] - row_a[d])
                    grad_norm_sq += g * g
                    row_w[d] -= lr * max(-2.0, min(2.0, g))
        else:
            group_feats = cache["group_feats"]
            attn_gk = cache["attn_gk"]
            slots = cache["slots"]

            # Decay EMA momentum across tasks so prototype coordinates stabilize for W2.
            base_mom = min(0.25, max(0.02, self.params["ema_momentum"]))
            mom = base_mom / (1.0 + 0.8 * max(0, (max_class // CLASSES_PER_TASK) - 1))
            for k in range(self.num_slots):
                act = sum(attn_gk[g][k] for g in range(self.num_groups)) / self.num_groups
                self.slot_usage[k] = 0.9 * self.slot_usage[k] + 0.1 * act
                if act > 0.08:
                    for d in range(self.slot_dim):
                        self.slot_protos[k][d] = (1.0 - mom * act) * self.slot_protos[k][d] + (mom * act) * (slots[k][d] / 1.4)

            for g in range(self.num_groups):
                xg = gated_x[g * self.group_dim : (g + 1) * self.group_dim]
                for d in range(self.slot_dim):
                    dtanh = self._slot_group_dtanh(dfeat, group_feats, attn_gk, g, d)
                    row_w = self.Wg[g][d]
                    row_f = self.fisher_Wg[g][d]
                    row_a = self.anchor_Wg[g][d]
                    for j in range(self.group_dim):
                        grad = dtanh * xg[j] + ewc_lambda * row_f[j] * (row_w[j] - row_a[j])
                        grad_norm_sq += grad * grad
                        row_w[j] -= lr * max(-2.0, min(2.0, grad))

        return math.sqrt(grad_norm_sq)

    def _consolidate_fisher_and_plasticity(
        self, task_samples: Sequence[Sample], max_class: int, cbp_reset_frac: float
    ) -> None:
        """Update diagonal Fisher approximations and refresh low-utility units."""
        n = max(1, len(task_samples))
        for s in task_samples:
            probs, feat, cache = self.predict_probs(s.x, max_class)
            dlogits = [probs[c] - (1.0 if c == s.y else 0.0) for c in range(max_class)]
            dfeat = [0.0] * len(feat)
            for c in range(max_class):
                p_err = dlogits[c]
                for j in range(len(feat)):
                    dfeat[j] += p_err * self.W2[c][j]
                    self.fisher_W2[c][j] += (p_err * feat[j]) ** 2 / n

            gated_x = cache["gated_x"]
            if self.harness.arch_mode == "monolithic":
                pre_h = cache["pre_h"]
                for i in range(self.hidden_dim):
                    if pre_h[i] <= 0.0:
                        continue
                    dh = dfeat[i]
                    for d in range(NUM_DIMS):
                        self.fisher_W1[i][d] += (dh * gated_x[d]) ** 2 / n
            else:
                group_feats = cache["group_feats"]
                attn_gk = cache["attn_gk"]
                for g in range(self.num_groups):
                    xg = gated_x[g * self.group_dim : (g + 1) * self.group_dim]
                    for d in range(self.slot_dim):
                        dtanh = self._slot_group_dtanh(dfeat, group_feats, attn_gk, g, d)
                        for j in range(self.group_dim):
                            self.fisher_Wg[g][d][j] += (dtanh * xg[j]) ** 2 / n

        self.anchor_W2 = [[w for w in row] for row in self.W2]
        self.anchor_W1 = [[w for w in row] for row in self.W1]
        self.anchor_Wg = [[[w for w in row] for row in grp] for grp in self.Wg]

        # Continual Backpropagation (CBP) inspired low-utility unit refresh
        if cbp_reset_frac > 0.0:
            if self.harness.arch_mode == "monolithic":
                utils = [sum(abs(self.W2[c][i]) for c in range(max_class)) for i in range(self.hidden_dim)]
                k_reset = max(1, int(round(cbp_reset_frac * self.hidden_dim)))
                lowest = sorted(range(self.hidden_dim), key=lambda idx: utils[idx])[:k_reset]
                for idx in lowest:
                    self.W1[idx] = [self.rng.gauss(0.0, 0.08) for _ in range(NUM_DIMS)]
                    self.b1[idx] = 0.0
                    for c in range(max_class):
                        self.W2[c][idx] = self.rng.gauss(0.0, 0.05)
            else:
                k_reset = max(1, int(round(cbp_reset_frac * self.num_slots)))
                lowest = sorted(range(self.num_slots), key=lambda idx: self.slot_usage[idx])[:k_reset]
                for idx in lowest:
                    if self.slot_usage[idx] < 0.14:
                        self.slot_protos[idx] = [self.rng.gauss(0.0, 0.25) for _ in range(self.slot_dim)]

    def _effective_rank(self, samples: Sequence[Sample], max_class: int) -> float:
        """Compute approximate representation effective rank via feature variance spectrum."""
        if not samples:
            return 1.0
        feats = [self._forward_features(s.x)[0] for s in samples[:32]]
        dim = len(feats[0])
        means = [sum(f[j] for f in feats) / len(feats) for j in range(dim)]
        vars_j = [
            sum((f[j] - means[j]) ** 2 for f in feats) / max(1, len(feats))
            for j in range(dim)
        ]
        total = sum(vars_j) + 1e-9
        probs = [v / total for v in vars_j if v > 1e-12]
        ent = -sum(p * math.log(p) for p in probs)
        return math.exp(ent)

    def evaluate(self, splits: Sequence[TaskSplit], split_attr: str, upto_task: int) -> EvalMetrics:
        max_class = (upto_task + 1) * CLASSES_PER_TASK
        per_task_acc: List[float] = []
        tail_correct = 0
        tail_total = 0
        entropies: List[float] = []
        probe_samples: List[Sample] = []

        for t in range(upto_task + 1):
            samples: List[Sample] = getattr(splits[t], split_attr)
            probe_samples.extend(samples[:10])
            correct = 0
            for s in samples:
                probs, _, _ = self.predict_probs(s.x, max_class)
                pred = probs.index(max(probs))
                entropies.append(_entropy(probs))
                if pred == s.y:
                    correct += 1
                    if s.is_minority:
                        tail_correct += 1
                if s.is_minority:
                    tail_total += 1
            per_task_acc.append(correct / max(1, len(samples)))

        avg_acc = sum(per_task_acc) / len(per_task_acc)
        tail_rec = tail_correct / max(1, tail_total)
        pred_entropy = sum(entropies) / max(1, len(entropies))
        eff_rank = self._effective_rank(probe_samples, max_class)

        sem_gate = sum(self.channel_gates[:12]) / 12.0
        noise_gate = sum(self.channel_gates[16:]) / 8.0
        channel_snr_ratio = sem_gate / max(0.05, noise_gate)

        return EvalMetrics(
            avg_acc=avg_acc,
            bwt=0.0,
            forgetting=0.0,
            tail_recall=tail_rec,
            pred_entropy=pred_entropy,
            eff_rank=eff_rank,
            channel_snr_ratio=channel_snr_ratio,
            per_task_acc=per_task_acc,
        )

    def run_continual_stream(
        self,
        splits: Sequence[TaskSplit],
        eval_split: str = "holdout_test",
        stop_after_task: Optional[int] = None,
        prefix_gate_fn: Optional[Callable[[EvalMetrics], bool]] = None,
    ) -> Tuple[Optional[EvalMetrics], List[float], int]:
        """Train sequentially across tasks 0..T-1 and track continual metrics."""
        r_matrix: List[List[float]] = []
        last_grad = 1.0
        val_drift = 0.0
        limit_t = (stop_after_task + 1) if stop_after_task is not None else len(splits)
        tasks_executed = 0

        for t in range(limit_t):
            tasks_executed += 1
            split = splits[t]
            max_class = (t + 1) * CLASSES_PER_TASK

            anchor_samples = [
                Sample(x=rx, y=ry, task_id=0, is_minority=rm)
                for rx, ry, rm in self.replay_buffer[:24]
            ]
            self._update_channel_gates(list(split.labeled_train) + anchor_samples)

            eff_rank = self._effective_rank(split.labeled_train, max_class)
            sched = self.policies["continual_update_policy"](t, last_grad, val_drift, eff_rank, self.params)
            lr = self.params["lr"] * sched["lr_scale"]
            ewc_lam = sched["ewc_lambda"]
            rep_ratio = sched["replay_ratio"]
            cbp_frac = sched["cbp_reset_frac"]

            epochs = max(4, int(round(self.params["epochs"])))
            for _ in range(epochs):
                batch = list(split.labeled_train)
                self.rng.shuffle(batch)
                for s in batch:
                    self.seen_class_counts[s.y] += 1
                    w_s = 1.25 if s.is_minority else 1.0
                    last_grad = self._train_step(s.x, s.y, max_class, lr, w_s, ewc_lam)
                    if self.replay_buffer and self.rng.random() < rep_ratio:
                        rx, ry, r_min = self.rng.choice(self.replay_buffer)
                        rw = 1.25 if r_min else 1.0
                        self._train_step(rx, ry, max_class, lr * 0.9, rw, ewc_lam)

            for s in split.labeled_train:
                self.replay_buffer.append((s.x, s.y, s.is_minority))
            if len(self.replay_buffer) > 80:
                self.replay_buffer = self.replay_buffer[-80:]

            pseudo_accepted: List[Tuple[Tuple[float, ...], int, float, bool]] = []
            for s in split.unlabeled_train:
                probs, _, _ = self.predict_probs(s.x, max_class)
                sorted_p = sorted(probs, reverse=True)
                margin = sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0)
                ent = _entropy(probs)
                accept, weight = self.policies["pseudo_filter_policy"](
                    probs, ent, margin, self.seen_class_counts[:max_class], self.params
                )
                if accept:
                    pred = probs.index(max(probs))
                    pseudo_accepted.append((s.x, pred, weight, s.is_minority))

            anchor_mix = min(1.0, max(0.0, self.params["anchor_mix"]))
            for _ in range(4):
                self.rng.shuffle(pseudo_accepted)
                for px, py, pw, _ in pseudo_accepted:
                    self._train_step(px, py, max_class, lr * 0.55, pw * 0.7, ewc_lam)
                    if self.replay_buffer and self.rng.random() < anchor_mix:
                        ax, ay, a_min = self.rng.choice(self.replay_buffer)
                        self._train_step(ax, ay, max_class, lr * 0.65, 1.1 if a_min else 0.9, ewc_lam)

            self._consolidate_fisher_and_plasticity(split.labeled_train, max_class, cbp_frac)

            step_eval = self.evaluate(splits, eval_split, t)
            r_matrix.append(step_eval.per_task_acc)
            if t > 0:
                val_drift = max(0.0, r_matrix[0][0] - step_eval.per_task_acc[0])

            if prefix_gate_fn is not None and t == 1:
                step_bwt = r_matrix[1][0] - r_matrix[0][0]
                step_eval.bwt = step_bwt
                if not prefix_gate_fn(step_eval):
                    return None, r_matrix[-1], tasks_executed

        final_eval = self.evaluate(splits, eval_split, limit_t - 1)
        if limit_t > 1:
            bwt = sum(r_matrix[-1][j] - r_matrix[j][j] for j in range(limit_t - 1)) / (limit_t - 1)
            forgetting = sum(
                max(r_matrix[k][j] for k in range(j, limit_t)) - r_matrix[-1][j]
                for j in range(limit_t - 1)
            ) / (limit_t - 1)
        else:
            bwt = 0.0
            forgetting = 0.0

        final_eval.bwt = bwt
        final_eval.forgetting = forgetting
        return final_eval, r_matrix[-1], tasks_executed
