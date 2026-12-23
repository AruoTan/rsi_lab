"""Outer-loop Recursive Self-Improvement (RSI) engines and controlled regimes."""

from __future__ import annotations

import random
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .env import CLASSES_PER_TASK, build_continual_stream
from .harness import HarnessProgram, make_seed_harness
from .learner import ContinualLearner, EvalMetrics

ArchiveEntry = Tuple[HarnessProgram, Dict[str, float], float]


def evaluate_harness_multi_seed(
    harness: HarnessProgram,
    seeds: Sequence[int],
    eval_split: str,
    stop_after_task: Optional[int] = None,
    proxy_fn: Optional[Callable[[float, float, float, Dict[str, float]], bool]] = None,
    seed0_gate_fn: Optional[Callable[[EvalMetrics], bool]] = None,
) -> Tuple[Optional[List[EvalMetrics]], int]:
    """Evaluate a HarnessProgram across multiple environment and learner seeds.

    Supports two-stage proxy early-stopping:
    1) Prefix probe after Task 1 on seed 0.
    2) Single-seed full-horizon probe on seed 0 before running remaining seeds.
    """
    results: List[EvalMetrics] = []
    task_units = 0
    for idx, s in enumerate(seeds):
        splits = build_continual_stream(seed=s)
        learner = ContinualLearner(harness, seed=s)

        def _prefix_cb(pm: EvalMetrics) -> bool:
            assert proxy_fn is not None
            return bool(proxy_fn(pm.avg_acc, pm.tail_recall, pm.bwt, harness.params))

        gate_cb = _prefix_cb if (proxy_fn is not None and idx == 0) else None
        m, _, units = learner.run_continual_stream(
            splits, eval_split=eval_split, stop_after_task=stop_after_task, prefix_gate_fn=gate_cb
        )
        task_units += units
        if m is None:
            return None, task_units
        results.append(m)
        if seed0_gate_fn is not None and idx == 0 and len(seeds) > 1:
            if not seed0_gate_fn(m):
                return None, task_units
    return results, task_units


def _require_metrics(metrics_list: Optional[List[EvalMetrics]], context: str) -> List[EvalMetrics]:
    if metrics_list is None:
        raise RuntimeError(f"Expected full evaluation metrics during {context}, got None")
    return metrics_list


def aggregate_metrics(metrics_list: Sequence[EvalMetrics]) -> Dict[str, float]:
    def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
        if len(vals) == 1:
            return vals[0], 0.0
        return statistics.mean(vals), statistics.stdev(vals)

    acc_m, acc_s = _mean_std([m.avg_acc for m in metrics_list])
    bwt_m, bwt_s = _mean_std([m.bwt for m in metrics_list])
    fgt_m, _ = _mean_std([m.forgetting for m in metrics_list])
    tail_m, tail_s = _mean_std([m.tail_recall for m in metrics_list])
    ent_m, _ = _mean_std([m.pred_entropy for m in metrics_list])
    rank_m, _ = _mean_std([m.eff_rank for m in metrics_list])
    snr_m, _ = _mean_std([m.channel_snr_ratio for m in metrics_list])
    return {
        "avg_acc_mean": acc_m,
        "avg_acc_std": acc_s,
        "bwt_mean": bwt_m,
        "bwt_std": bwt_s,
        "forgetting_mean": fgt_m,
        "tail_recall_mean": tail_m,
        "tail_recall_std": tail_s,
        "pred_entropy_mean": ent_m,
        "eff_rank_mean": rank_m,
        "channel_snr_mean": snr_m,
    }


def diagnose_bottleneck(m: Dict[str, float], harness: HarnessProgram) -> str:
    """Diagnostic Critic inspecting execution trace to choose targeted operator."""
    if m["channel_snr_mean"] < 2.2:
        return "NOISY_CHANNEL"
    if m["tail_recall_mean"] < 0.65:
        return "TAIL_COLLAPSE"
    if harness.arch_mode == "monolithic":
        return "ENTANGLED_ARCH"
    if m["bwt_mean"] < -0.06:
        return "FORGETTING"
    if m["eff_rank_mean"] < 2.8:
        return "PLASTICITY_LOSS"
    return "JOINT_REFINEMENT"


def mutate_harness(
    parent: HarnessProgram,
    new_gen_id: int,
    diagnosis: str,
    rng: random.Random,
    allow_slot_em: bool = True,
    crossover_partner: Optional[HarnessProgram] = None,
    operator_override: Optional[str] = None,
) -> HarnessProgram:
    """Apply typed program-evolution operators (Improve / DebugGuard / Crossover / MetaProxy)."""
    op = operator_override
    if op is None:
        if crossover_partner is not None and rng.random() < 0.28:
            op = "Crossover"
        elif diagnosis == "NOISY_CHANNEL":
            op = "Improve_ChannelGate"
        elif diagnosis == "TAIL_COLLAPSE":
            op = "DebugGuard_AntiCollapse"
        elif diagnosis == "ENTANGLED_ARCH" and allow_slot_em:
            op = "Improve_Arch_SlotEM"
        elif diagnosis == "FORGETTING":
            op = "Improve_ContinualGuard"
        elif diagnosis == "PLASTICITY_LOSS":
            op = "Improve_Plasticity"
        else:
            op = rng.choice(["Joint_Refine", "MetaProxy_Tune"])

    child = parent.clone(new_gen_id=new_gen_id, operator_used=op, diagnosis=diagnosis)
    p = child.params

    if op == "Improve_ChannelGate":
        if child.channel_policy_name == "identity":
            child.channel_policy_name = "snr_threshold"
        elif child.channel_policy_name == "snr_threshold":
            child.channel_policy_name = "snr_drift_softgate"
        p["snr_thresh"] = max(0.25, min(1.4, p["snr_thresh"] + rng.uniform(-0.15, 0.22)))
        p["drift_penalty"] = max(0.10, min(1.5, p["drift_penalty"] + rng.uniform(0.05, 0.25)))

    elif op == "DebugGuard_AntiCollapse":
        if child.pseudo_policy_name != "margin_class_balanced":
            child.pseudo_policy_name = "margin_class_balanced"
        p["anchor_mix"] = min(0.85, max(0.25, p["anchor_mix"] + rng.uniform(0.12, 0.28)))
        p["tail_boost"] = min(2.2, max(1.1, p["tail_boost"] + rng.uniform(0.08, 0.25)))
        p["pseudo_conf"] = max(0.45, min(0.82, p["pseudo_conf"] + rng.uniform(-0.08, 0.04)))
        p["pseudo_margin"] = max(0.08, min(0.35, p["pseudo_margin"] + rng.uniform(-0.04, 0.05)))

    elif op == "Improve_Arch_SlotEM":
        child.arch_mode = "slot_em" if allow_slot_em else "monolithic"
        p["num_slots"] = float(rng.choice([4, 5, 6]))
        p["em_iters"] = float(rng.choice([3, 4]))
        p["em_temp"] = max(0.55, min(1.6, p["em_temp"] + rng.uniform(-0.25, 0.15)))
        p["ema_momentum"] = max(0.06, min(0.32, p["ema_momentum"] + rng.uniform(-0.05, 0.06)))

    elif op == "Improve_ContinualGuard":
        child.continual_policy_name = "adaptive_plasticity_guard"
        p["ewc_lambda"] = min(8.0, max(0.5, p["ewc_lambda"] * rng.uniform(1.1, 1.55) + 0.3))
        p["replay_ratio"] = min(0.95, max(0.25, p["replay_ratio"] + rng.uniform(0.10, 0.22)))
        p["anchor_mix"] = min(0.90, max(0.30, p["anchor_mix"] + rng.uniform(0.05, 0.18)))

    elif op == "Improve_Plasticity":
        child.continual_policy_name = "adaptive_plasticity_guard"
        p["cbp_reset_frac"] = min(0.30, max(0.08, p["cbp_reset_frac"] + rng.uniform(0.05, 0.12)))
        p["em_temp"] = max(0.50, min(1.5, p["em_temp"] + rng.uniform(-0.15, 0.15)))
        p["lr"] = max(0.03, min(0.14, p["lr"] * rng.uniform(0.90, 1.15)))

    elif op == "Crossover" and crossover_partner is not None:
        # Recombine best code policies and blend continuous params from two archive ancestors
        if rng.random() < 0.5:
            child.channel_policy_name = crossover_partner.channel_policy_name
        if rng.random() < 0.5:
            child.pseudo_policy_name = crossover_partner.pseudo_policy_name
        if rng.random() < 0.5:
            child.continual_policy_name = crossover_partner.continual_policy_name
        if allow_slot_em and (child.arch_mode == "slot_em" or crossover_partner.arch_mode == "slot_em"):
            child.arch_mode = "slot_em"
        for k in p:
            w = rng.uniform(0.35, 0.65)
            p[k] = w * p[k] + (1.0 - w) * crossover_partner.params[k]

    elif op == "MetaProxy_Tune":
        # Meta-level refinement of proxy gate & training epochs/lr
        p["lr"] = max(0.035, min(0.14, p["lr"] * rng.uniform(0.88, 1.12)))
        p["epochs"] = float(max(10, min(20, int(round(p["epochs"] + rng.choice([-2, 0, 2]))))))
        p["ema_momentum"] = max(0.05, min(0.35, p["ema_momentum"] + rng.uniform(-0.04, 0.04)))
        p["proxy_threshold"] = max(0.30, min(0.65, p["proxy_threshold"] + rng.uniform(-0.03, 0.04)))

    else:  # Joint_Refine (also used by greedy single-line random/local step)
        if rng.random() < 0.45 and child.channel_policy_name == "identity":
            child.channel_policy_name = "snr_threshold"
        if rng.random() < 0.45 and child.pseudo_policy_name == "conf_threshold":
            child.pseudo_policy_name = "margin_class_balanced"
        if rng.random() < 0.45 and child.continual_policy_name == "naive_sgd":
            child.continual_policy_name = "static_ewc_replay"
        p["lr"] = max(0.03, min(0.15, p["lr"] * rng.uniform(0.85, 1.18)))
        p["ewc_lambda"] = max(0.0, min(8.0, p["ewc_lambda"] + rng.uniform(-0.5, 1.2)))
        p["replay_ratio"] = max(0.0, min(0.95, p["replay_ratio"] + rng.uniform(-0.1, 0.2)))
        p["pseudo_conf"] = max(0.45, min(0.90, p["pseudo_conf"] + rng.uniform(-0.08, 0.08)))
        p["anchor_mix"] = max(0.0, min(0.90, p["anchor_mix"] + rng.uniform(-0.1, 0.2)))

    return child


def run_static_baseline(eval_seeds: Sequence[int]) -> Dict[str, Any]:
    h0 = make_seed_harness("baseline")
    val_m, _ = evaluate_harness_multi_seed(h0, eval_seeds[:2], "search_val")
    ho_m, ho_units = evaluate_harness_multi_seed(h0, eval_seeds, "holdout_test")
    ood_m, _ = evaluate_harness_multi_seed(h0, eval_seeds, "ood_test")
    return {
        "regime": "StaticBaseline",
        "harness": h0,
        "search_val": aggregate_metrics(_require_metrics(val_m, "StaticBaseline/search_val")),
        "holdout": aggregate_metrics(_require_metrics(ho_m, "StaticBaseline/holdout")),
        "ood": aggregate_metrics(_require_metrics(ood_m, "StaticBaseline/ood")),
        "total_eval_task_units": ho_units,
    }


def run_naive_self_train_collapse(seed: int = 10, generations: int = 8) -> Dict[str, Any]:
    """Demonstrate Model Collapse when an agent recursively trains on its own pseudo-labels
    without ground-truth anchor protection or a regression gate."""
    h = make_seed_harness("naive_selftrain")
    splits = build_continual_stream(seed=seed)
    learner = ContinualLearner(h, seed=seed)

    # First train lightly on task 0..3 labeled warm-starts so model is initially competent
    for t, sp in enumerate(splits):
        max_c = (t + 1) * CLASSES_PER_TASK
        for _ in range(10):
            for s in sp.labeled_train:
                learner._train_step(s.x, s.y, max_c, lr=0.07, weight=1.0, ewc_lambda=0.0)

    trace: List[Dict[str, float]] = []
    # Recursive self-consumption loop: each generation labels unlabeled stream & retrains ONLY on self outputs
    unlabeled_pool = [s for sp in splits for s in sp.unlabeled_train]
    max_c = len(splits) * CLASSES_PER_TASK

    for gen in range(generations + 1):
        ho = learner.evaluate(splits, "holdout_test", len(splits) - 1)
        ood = learner.evaluate(splits, "ood_test", len(splits) - 1)
        trace.append(
            {
                "generation": float(gen),
                "holdout_acc": ho.avg_acc,
                "tail_recall": ho.tail_recall,
                "pred_entropy": ho.pred_entropy,
                "ood_acc": ood.avg_acc,
            }
        )
        if gen == generations:
            break
        # Generate synthetic self-predictions and train recursively without anchor data
        synth: List[Tuple[Tuple[float, ...], int]] = []
        for s in unlabeled_pool:
            probs, _, _ = learner.predict_probs(s.x, max_c)
            pred = probs.index(max(probs))
            synth.append((s.x, pred))
        for _ in range(5):
            learner.rng.shuffle(synth)
            for sx, sy in synth:
                learner._train_step(sx, sy, max_c, lr=0.055, weight=1.0, ewc_lambda=0.0)

    return {"regime": "NaiveSelfTrainRSI", "trace": trace}


def run_greedy_single_line_rsi(
    generations: int = 10,
    candidates_per_gen: int = 3,
    search_seed: int = 11,
    holdout_seeds: Sequence[int] = (101, 102, 103),
) -> Dict[str, Any]:
    """Single-lineage greedy hill-climbing on single-seed search_val accuracy."""
    rng = random.Random(search_seed + 500)
    current = make_seed_harness("baseline")
    cur_val_m_opt, units = evaluate_harness_multi_seed(current, [search_seed], "search_val")
    cur_val_m = _require_metrics(cur_val_m_opt, "GreedySingleLineRSI/init")
    cur_score = cur_val_m[0].avg_acc

    cur_ho_m = _require_metrics(
        evaluate_harness_multi_seed(current, holdout_seeds, "holdout_test")[0], "GreedySingleLineRSI/ho"
    )
    cur_ood_m = _require_metrics(
        evaluate_harness_multi_seed(current, holdout_seeds, "ood_test")[0], "GreedySingleLineRSI/ood"
    )

    trace: List[Dict[str, Any]] = [
        {
            "generation": 0,
            "search_acc": cur_score,
            "holdout": aggregate_metrics(cur_ho_m),
            "ood": aggregate_metrics(cur_ood_m),
            "eval_task_units": units,
            "accepted_gen": 0,
        }
    ]
    total_units = units
    gen_counter = 1

    for g in range(1, generations + 1):
        best_cand = None
        best_cand_score = cur_score
        for _ in range(candidates_per_gen):
            cand = mutate_harness(
                current,
                new_gen_id=gen_counter,
                diagnosis="GREEDY",
                rng=rng,
                allow_slot_em=False,
                operator_override="Joint_Refine",
            )
            gen_counter += 1
            val_m_opt, u = evaluate_harness_multi_seed(cand, [search_seed], "search_val")
            val_m = _require_metrics(val_m_opt, f"GreedySingleLineRSI/gen_{g}")
            total_units += u
            if val_m[0].avg_acc > best_cand_score + 1e-4:
                best_cand_score = val_m[0].avg_acc
                best_cand = cand
        if best_cand is not None:
            current = best_cand
            cur_score = best_cand_score
            cur_ho_m = _require_metrics(
                evaluate_harness_multi_seed(current, holdout_seeds, "holdout_test")[0], "Greedy/ho"
            )
            cur_ood_m = _require_metrics(
                evaluate_harness_multi_seed(current, holdout_seeds, "ood_test")[0], "Greedy/ood"
            )
        trace.append(
            {
                "generation": g,
                "search_acc": cur_score,
                "holdout": aggregate_metrics(cur_ho_m),
                "ood": aggregate_metrics(cur_ood_m),
                "eval_task_units": total_units,
                "accepted_gen": current.gen_id,
            }
        )

    return {
        "regime": "GreedySingleLineRSI",
        "best_harness": current,
        "trace": trace,
        "total_eval_task_units": total_units,
    }


def _compute_utility(agg: Dict[str, float]) -> float:
    return (
        0.48 * agg["avg_acc_mean"]
        + 0.24 * agg["tail_recall_mean"]
        + 0.18 * max(0.0, 1.0 + agg["bwt_mean"])
        + 0.10 * min(1.0, agg["eff_rank_mean"] / 5.0)
        - 0.20 * agg["avg_acc_std"]
    )


def _select_parent_and_partner(
    archive: Sequence[ArchiveEntry],
    best_entry: ArchiveEntry,
    use_archive: bool,
    rng: random.Random,
) -> Tuple[ArchiveEntry, Optional[HarnessProgram]]:
    if not use_archive or len(archive) <= 1:
        return best_entry, None
    weights = [max(0.05, u - 0.35) ** 2 for _, _, u in archive]
    parent_entry = rng.choices(archive, weights=weights, k=1)[0]
    partner = rng.choice(archive)[0]
    if partner.gen_id == parent_entry[0].gen_id:
        partner = None
    return parent_entry, partner


def _select_operator_override(
    c_idx: int, parent: HarnessProgram, use_slot_em: bool
) -> Optional[str]:
    if c_idx == 0:
        return None
    if c_idx == 1 and parent.continual_policy_name == "naive_sgd":
        return "Improve_ContinualGuard"
    if c_idx == 2 and use_slot_em and parent.arch_mode == "monolithic":
        return "Improve_Arch_SlotEM"
    if c_idx == 3 and parent.pseudo_policy_name != "margin_class_balanced":
        return "DebugGuard_AntiCollapse"
    return None


def _check_regression_gate(
    c_agg: Dict[str, float], best_agg: Dict[str, float]
) -> Tuple[bool, str]:
    bwt_floor = min(-0.18, best_agg["bwt_mean"] - 0.08)
    if best_agg["avg_acc_mean"] > 0.70 and c_agg["bwt_mean"] < bwt_floor:
        return False, "BWT_REGRESSION"
    if best_agg["tail_recall_mean"] > 0.65 and c_agg["tail_recall_mean"] < best_agg["tail_recall_mean"] - 0.10:
        return False, "TAIL_COLLAPSE_REGRESSION"
    if c_agg["pred_entropy_mean"] < 0.08 or (
        c_agg["pred_entropy_mean"] < 0.18 and c_agg["tail_recall_mean"] < 0.58
    ):
        return False, "ENTROPY_COLLAPSE"
    return True, ""


def run_continual_micro_rsi(
    generations: int = 8,
    candidates_per_gen: int = 4,
    search_seeds: Sequence[int] = (11, 22),
    holdout_seeds: Sequence[int] = (101, 102, 103, 104),
    use_slot_em: bool = True,
    use_archive: bool = True,
    use_regression_gate: bool = True,
    use_proxy_early_stop: bool = True,
    rng_seed: int = 2026,
    regime_name: str = "ContinualMicroRSI",
) -> Dict[str, Any]:
    """Run closed-loop Continual Micro-RSI with archive, proxy pruning, and regression gate."""
    t_start = time.perf_counter()
    rng = random.Random(rng_seed)

    h0 = make_seed_harness("baseline")
    h0.operator_used = "seed_shared_h0"
    if use_proxy_early_stop:
        h0.proxy_policy_name = "early_prune"

    val_m0, units0 = evaluate_harness_multi_seed(h0, search_seeds, "search_val")
    agg0 = aggregate_metrics(_require_metrics(val_m0, "MicroRSI/init_val"))
    ho_m0, _ = evaluate_harness_multi_seed(h0, holdout_seeds, "holdout_test")
    ood_m0, _ = evaluate_harness_multi_seed(h0, holdout_seeds, "ood_test")

    best_harness = h0
    best_agg = agg0
    best_util = _compute_utility(agg0)
    archive: List[ArchiveEntry] = [(h0, agg0, best_util)]
    best_ho = aggregate_metrics(_require_metrics(ho_m0, "MicroRSI/init_ho"))
    best_ood = aggregate_metrics(_require_metrics(ood_m0, "MicroRSI/init_ood"))

    total_task_units = units0
    full_eval_units_without_proxy = units0
    proxy_pruned_count = 0
    rejected_gate_count = 0
    accepted_count = 0
    gen_counter = 1
    op_stats: Dict[str, List[int]] = {}
    trace: List[Dict[str, Any]] = [
        {
            "generation": 0,
            "search_util": best_util,
            "search_acc": agg0["avg_acc_mean"],
            "holdout": best_ho,
            "ood": best_ood,
            "archive_size": len(archive),
            "eval_task_units": total_task_units,
            "best_gen_id": best_harness.gen_id,
            "best_arch": best_harness.arch_mode,
        }
    ]
    candidate_logs: List[Dict[str, Any]] = []

    for g in range(1, generations + 1):
        for c_idx in range(candidates_per_gen):
            (parent, parent_agg, parent_util), partner = _select_parent_and_partner(
                archive, (best_harness, best_agg, best_util), use_archive, rng
            )
            diag = diagnose_bottleneck(parent_agg, parent)
            op_override = _select_operator_override(c_idx, parent, use_slot_em)

            cand = mutate_harness(
                parent,
                new_gen_id=gen_counter,
                diagnosis=diag,
                rng=rng,
                allow_slot_em=use_slot_em,
                crossover_partner=partner,
                operator_override=op_override,
            )
            gen_counter += 1

            full_eval_units_without_proxy += len(search_seeds) * 4
            proxy_fn = None
            seed0_gate_fn = None
            if use_proxy_early_stop and cand.proxy_policy_name == "early_prune":
                cand.params["proxy_threshold"] = max(
                    cand.params["proxy_threshold"],
                    min(0.88, 0.90 * best_agg["avg_acc_mean"]),
                )
                proxy_fn = cand.compile_all()["proxy_gate_policy"]
                if best_agg["avg_acc_mean"] > 0.70:
                    min_s0_acc = 0.90 * best_agg["avg_acc_mean"]
                    min_s0_bwt = best_agg["bwt_mean"] - 0.10

                    def _seed0_gate(m: EvalMetrics) -> bool:
                        return m.avg_acc >= min_s0_acc and m.bwt >= min_s0_bwt

                    seed0_gate_fn = _seed0_gate

            c_val_m, c_units = evaluate_harness_multi_seed(
                cand, search_seeds, "search_val", proxy_fn=proxy_fn, seed0_gate_fn=seed0_gate_fn
            )
            total_task_units += c_units
            if c_val_m is None:
                proxy_pruned_count += 1
                candidate_logs.append(
                    {
                        "gen": g,
                        "cand_id": cand.gen_id,
                        "parent_id": parent.gen_id,
                        "op": cand.operator_used,
                        "diag": diag,
                        "status": "PROXY_PRUNED",
                        "units": c_units,
                    }
                )
                continue

            c_agg = aggregate_metrics(c_val_m)
            c_util = _compute_utility(c_agg)
            gate_ok, reject_reason = (
                _check_regression_gate(c_agg, best_agg) if use_regression_gate else (True, "")
            )

            accepted = False
            if gate_ok and (c_util > parent_util + 0.002 or c_util > best_util - 0.015):
                if cand.signature() not in {h.signature() for h, _, _ in archive}:
                    accepted = True
                    accepted_count += 1
                    if use_archive:
                        archive.append((cand, c_agg, c_util))
                        archive.sort(key=lambda item: item[2], reverse=True)
                        archive = archive[:6]
                    if c_util > best_util:
                        best_harness = cand
                        best_agg = c_agg
                        best_util = c_util
                        ho_m, _ = evaluate_harness_multi_seed(best_harness, holdout_seeds, "holdout_test")
                        ood_m, _ = evaluate_harness_multi_seed(best_harness, holdout_seeds, "ood_test")
                        best_ho = aggregate_metrics(_require_metrics(ho_m, "MicroRSI/ho"))
                        best_ood = aggregate_metrics(_require_metrics(ood_m, "MicroRSI/ood"))
            elif not gate_ok:
                rejected_gate_count += 1
            else:
                reject_reason = "NO_IMPROVEMENT"

            stat = op_stats.setdefault(cand.operator_used, [0, 0])
            stat[0] += 1
            if accepted:
                stat[1] += 1

            candidate_logs.append(
                {
                    "gen": g,
                    "cand_id": cand.gen_id,
                    "parent_id": parent.gen_id,
                    "op": cand.operator_used,
                    "diag": diag,
                    "status": "ACCEPTED" if accepted else f"REJECTED:{reject_reason}",
                    "search_util": round(c_util, 4),
                    "search_acc": round(c_agg["avg_acc_mean"], 4),
                    "search_bwt": round(c_agg["bwt_mean"], 4),
                    "search_tail": round(c_agg["tail_recall_mean"], 4),
                }
            )

        if use_proxy_early_stop and g % 3 == 0 and best_agg["avg_acc_mean"] > 0.60:
            best_harness.params["proxy_threshold"] = min(
                0.58, max(best_harness.params["proxy_threshold"], 0.45 + 0.02 * (g // 3))
            )

        trace.append(
            {
                "generation": g,
                "search_util": best_util,
                "search_acc": best_agg["avg_acc_mean"],
                "holdout": best_ho,
                "ood": best_ood,
                "archive_size": len(archive),
                "eval_task_units": total_task_units,
                "best_gen_id": best_harness.gen_id,
                "best_arch": best_harness.arch_mode,
            }
        )

    elapsed_sec = time.perf_counter() - t_start
    return {
        "regime": regime_name,
        "best_harness": best_harness,
        "search_val": best_agg,
        "holdout": best_ho,
        "ood": best_ood,
        "trace": trace,
        "candidate_logs": candidate_logs,
        "total_eval_task_units": total_task_units,
        "full_eval_units_without_proxy": full_eval_units_without_proxy,
        "proxy_pruned_count": proxy_pruned_count,
        "rejected_gate_count": rejected_gate_count,
        "accepted_count": accepted_count,
        "op_stats": op_stats,
        "elapsed_sec": elapsed_sec,
    }
