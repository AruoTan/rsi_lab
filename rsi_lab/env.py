"""Non-stationary compositional multi-channel continual learning benchmark.

Generates a 4-task sequential stream with:
- 3 semantic factor channels (12 dims total) + 4 redundant correlated channels
  + 8 non-stationary noisy/drifting distractor channels (24 dims total).
- 2 classes per task (8 classes total, class-incremental setting) with explicit
  class imbalance (majority vs. minority tail classes) to expose Model Collapse.
- Two-phase per-task stream: small labeled warm-start batch + unlabeled stream
  for self-training / pseudo-labeling.
- Strictly separated train_stream, search_val, holdout_test, and ood_test splits
  to detect outer-loop Goodhart overfitting and lucky-draw selection.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

NUM_TASKS = 4
CLASSES_PER_TASK = 2
TOTAL_CLASSES = NUM_TASKS * CLASSES_PER_TASK
NUM_DIMS = 24
# Channel layout:
#   dims [0:4]   -> Factor 1 (semantic)
#   dims [4:8]   -> Factor 2 (semantic)
#   dims [8:12]  -> Factor 3 (semantic)
#   dims [12:16] -> Redundant/noisy copies of Factor 1 & 2
#   dims [16:24] -> Non-stationary distractor / drift noise channels


@dataclass(frozen=True)
class Sample:
    x: Tuple[float, ...]
    y: int
    task_id: int
    is_minority: bool = False


@dataclass
class TaskSplit:
    task_id: int
    labeled_train: List[Sample]
    unlabeled_train: List[Sample]
    search_val: List[Sample]
    holdout_test: List[Sample]
    ood_test: List[Sample]


def _randn(rng: random.Random, scale: float = 1.0) -> float:
    return rng.gauss(0.0, scale)


def _normalize_vec(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _build_class_prototypes(seed: int) -> Dict[int, Tuple[List[float], List[float], List[float]]]:
    """Create distinct 3-factor prototypes for each of the 8 classes.

    Notice how classes share reusable factor primitives across tasks (e.g., Factor 1/2/3
    patterns), making slot/factor decomposition advantageous for transfer & retention.
    """
    rng = random.Random(seed + 101)
    # 4 factor primitives per factor group
    pool_f1 = [_normalize_vec([_randn(rng) for _ in range(4)]) for _ in range(4)]
    pool_f2 = [_normalize_vec([_randn(rng) for _ in range(4)]) for _ in range(4)]
    pool_f3 = [_normalize_vec([_randn(rng) for _ in range(4)]) for _ in range(4)]
    # Orthogonal-ish task bias to distinguish tasks while reusing factors
    combos = [
        (0, 0, 0), (1, 1, 0),  # Task 0: classes 0, 1
        (0, 2, 1), (2, 1, 2),  # Task 1: classes 2, 3
        (1, 3, 1), (3, 2, 3),  # Task 2: classes 4, 5
        (2, 0, 3), (3, 3, 2),  # Task 3: classes 6, 7
    ]
    prototypes: Dict[int, Tuple[List[float], List[float], List[float]]] = {}
    for cls_id, (i1, i2, i3) in enumerate(combos):
        prototypes[cls_id] = (pool_f1[i1], pool_f2[i2], pool_f3[i3])
    return prototypes


def _make_sample(
    rng: random.Random,
    cls_id: int,
    task_id: int,
    prototypes: Dict[int, Tuple[List[float], List[float], List[float]]],
    is_minority: bool,
    noise_scale: float,
    distractor_scale: float,
    drift_bias: float,
) -> Sample:
    f1, f2, f3 = prototypes[cls_id]
    signal_amp = 1.65
    x: List[float] = []
    # Semantic factor channels (0..11)
    for val in f1:
        x.append(signal_amp * val + _randn(rng, noise_scale))
    for val in f2:
        x.append(signal_amp * val + _randn(rng, noise_scale))
    for val in f3:
        x.append(signal_amp * val + _randn(rng, noise_scale))
    # Redundant correlated channels (12..15): linear mix + higher noise
    for j in range(4):
        x.append(0.55 * signal_amp * (f1[j] - 0.5 * f2[j]) + _randn(rng, noise_scale * 1.6))
    # Non-stationary distractor / drift channels (16..23): spurious task-correlated bias + heavy noise
    # A naive monolithic MLP latches onto the task-specific spurious bias, causing cross-task drift!
    spurious_sign = 1.0 if (cls_id % 2 == 0) else -1.0
    for j in range(8):
        spurious = (0.38 if j < 3 else 0.0) * spurious_sign * (1.0 if task_id % 2 == 0 else -1.0)
        x.append(drift_bias + spurious + _randn(rng, distractor_scale))
    return Sample(x=tuple(x), y=cls_id, task_id=task_id, is_minority=is_minority)


def _generate_balanced_or_imbalanced(
    rng: random.Random,
    task_id: int,
    prototypes: Dict[int, Tuple[List[float], List[float], List[float]]],
    n_major: int,
    n_minor: int,
    noise_scale: float,
    distractor_scale: float,
    drift_bias: float,
) -> List[Sample]:
    c_major = task_id * CLASSES_PER_TASK
    c_minor = task_id * CLASSES_PER_TASK + 1
    out: List[Sample] = []
    for _ in range(n_major):
        out.append(_make_sample(rng, c_major, task_id, prototypes, False, noise_scale, distractor_scale, drift_bias))
    for _ in range(n_minor):
        out.append(_make_sample(rng, c_minor, task_id, prototypes, True, noise_scale, distractor_scale, drift_bias))
    rng.shuffle(out)
    return out


def build_continual_stream(seed: int = 42) -> List[TaskSplit]:
    """Build deterministic 4-task stream with strictly disjoint train/val/test/ood splits."""
    prototypes = _build_class_prototypes(seed)
    splits: List[TaskSplit] = []
    for t in range(NUM_TASKS):
        rng_tr = random.Random(seed * 1000 + t * 17 + 1)
        rng_un = random.Random(seed * 1000 + t * 17 + 2)
        rng_va = random.Random(seed * 1000 + t * 17 + 3)
        rng_te = random.Random(seed * 1000 + t * 17 + 4)
        rng_ood = random.Random(seed * 1000 + t * 17 + 5)

        drift = 0.45 * (t - 1.5)
        # Warm-start labeled batch: 18 majority + 6 minority = 24
        labeled_train = _generate_balanced_or_imbalanced(
            rng_tr, t, prototypes, n_major=18, n_minor=6,
            noise_scale=0.34, distractor_scale=1.15, drift_bias=drift,
        )
        # Unlabeled stream: 38 majority + 10 minority = 48 (tail imbalance!)
        unlabeled_train = _generate_balanced_or_imbalanced(
            rng_un, t, prototypes, n_major=38, n_minor=10,
            noise_scale=0.38, distractor_scale=1.20, drift_bias=drift,
        )
        # Search validation: deliberately compact (12+6=18 per task) so outer loop can overfit without gating
        search_val = _generate_balanced_or_imbalanced(
            rng_va, t, prototypes, n_major=12, n_minor=6,
            noise_scale=0.36, distractor_scale=1.18, drift_bias=drift,
        )
        # Held-out test: larger balanced test set (30+30=60 per task) to accurately measure accuracy & tail recall
        holdout_test = _generate_balanced_or_imbalanced(
            rng_te, t, prototypes, n_major=30, n_minor=30,
            noise_scale=0.36, distractor_scale=1.18, drift_bias=drift,
        )
        # OOD test: stronger noise & shifted distractor scale (tests genuine channel/slot robustness)
        ood_test = _generate_balanced_or_imbalanced(
            rng_ood, t, prototypes, n_major=25, n_minor=25,
            noise_scale=0.48, distractor_scale=1.65, drift_bias=-drift * 1.3,
        )
        splits.append(
            TaskSplit(
                task_id=t,
                labeled_train=labeled_train,
                unlabeled_train=unlabeled_train,
                search_val=search_val,
                holdout_test=holdout_test,
                ood_test=ood_test,
            )
        )
    return splits


def split_summary(splits: Sequence[TaskSplit]) -> Dict[str, int]:
    return {
        "tasks": len(splits),
        "labeled_train": sum(len(s.labeled_train) for s in splits),
        "unlabeled_train": sum(len(s.unlabeled_train) for s in splits),
        "search_val": sum(len(s.search_val) for s in splits),
        "holdout_test": sum(len(s.holdout_test) for s in splits),
        "ood_test": sum(len(s.ood_test) for s in splits),
    }
