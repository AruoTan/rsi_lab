"""Reproducible experiment runner for Micro-RSI Lab.

Executes all 4 main regimes + 4 controlled ablations, writes verified JSON/CSV outputs
and the best evolved Harness Python source code to rsi_lab/results/.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from rsi_lab.env import build_continual_stream, split_summary
from rsi_lab.rsi_engine import (
    run_continual_micro_rsi,
    run_greedy_single_line_rsi,
    run_naive_self_train_collapse,
    run_static_baseline,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    holdout_seeds = (101, 102, 103, 104)
    search_seeds = (11, 22)

    print("=== Dataset Summary (per seed) ===")
    print(json.dumps(split_summary(build_continual_stream(seed=101)), indent=2))

    # 1. Static Baseline
    static_res = run_static_baseline(eval_seeds=holdout_seeds)

    # 2. Naive Self-Training (Model Collapse Demo)
    collapse_res = run_naive_self_train_collapse(seed=101, generations=8)

    # 3. Greedy Single-Line RSI (Goodhart / Forgetting Demo)
    greedy_res = run_greedy_single_line_rsi(
        generations=6, candidates_per_gen=3, search_seed=11, holdout_seeds=holdout_seeds
    )

    # 4. Proposed Continual Micro-RSI
    micro_res = run_continual_micro_rsi(
        generations=6,
        candidates_per_gen=4,
        search_seeds=search_seeds,
        holdout_seeds=holdout_seeds,
        use_slot_em=True,
        use_archive=True,
        use_regression_gate=True,
        use_proxy_early_stop=True,
        rng_seed=2026,
        regime_name="ContinualMicroRSI",
    )

    # 5. Controlled Ablations
    abl_no_slot = run_continual_micro_rsi(
        generations=6, candidates_per_gen=4, search_seeds=search_seeds, holdout_seeds=holdout_seeds,
        use_slot_em=False, use_archive=True, use_regression_gate=True, use_proxy_early_stop=True,
        rng_seed=2026, regime_name="Ablation_NoSlotEM",
    )
    abl_no_gate = run_continual_micro_rsi(
        generations=6, candidates_per_gen=4, search_seeds=search_seeds, holdout_seeds=holdout_seeds,
        use_slot_em=True, use_archive=True, use_regression_gate=False, use_proxy_early_stop=True,
        rng_seed=2026, regime_name="Ablation_NoRegressionGate",
    )
    abl_no_arch = run_continual_micro_rsi(
        generations=6, candidates_per_gen=4, search_seeds=search_seeds, holdout_seeds=holdout_seeds,
        use_slot_em=True, use_archive=False, use_regression_gate=True, use_proxy_early_stop=True,
        rng_seed=2026, regime_name="Ablation_NoArchive",
    )
    abl_no_proxy = run_continual_micro_rsi(
        generations=6, candidates_per_gen=4, search_seeds=search_seeds, holdout_seeds=holdout_seeds,
        use_slot_em=True, use_archive=True, use_regression_gate=True, use_proxy_early_stop=False,
        rng_seed=2026, regime_name="Ablation_NoProxy",
    )

    # Save best evolved Harness Python source code
    best_src_path = os.path.join(RESULTS_DIR, "best_harness_evolved.py")
    with open(best_src_path, "w", encoding="utf-8") as f:
        f.write(micro_res["best_harness"].to_python_source())

    # Assemble serializable summary
    def _pack_final(res: Dict[str, Any]) -> Dict[str, Any]:
        if res["regime"] == "GreedySingleLineRSI":
            last = res["trace"][-1]
            return {
                "regime": res["regime"],
                "search_acc": last["search_acc"],
                "holdout": last["holdout"],
                "ood": last["ood"],
                "total_eval_task_units": res["total_eval_task_units"],
                "best_arch": res["best_harness"].arch_mode,
                "best_policies": {
                    "channel": res["best_harness"].channel_policy_name,
                    "pseudo": res["best_harness"].pseudo_policy_name,
                    "continual": res["best_harness"].continual_policy_name,
                },
            }
        h_obj = res.get("best_harness") or res["harness"]
        return {
            "regime": res["regime"],
            "search_val": res["search_val"],
            "holdout": res["holdout"],
            "ood": res["ood"],
            "total_eval_task_units": res["total_eval_task_units"],
            "full_eval_units_without_proxy": res.get("full_eval_units_without_proxy", res["total_eval_task_units"]),
            "proxy_pruned_count": res.get("proxy_pruned_count", 0),
            "rejected_gate_count": res.get("rejected_gate_count", 0),
            "accepted_count": res.get("accepted_count", 0),
            "elapsed_sec": round(res.get("elapsed_sec", 0.0), 3),
            "best_arch": h_obj.arch_mode,
            "best_policies": {
                "channel": h_obj.channel_policy_name,
                "pseudo": h_obj.pseudo_policy_name,
                "continual": h_obj.continual_policy_name,
                "proxy": h_obj.proxy_policy_name,
            },
            "best_params": h_obj.params,
        }

    all_summaries: List[Dict[str, Any]] = [
        _pack_final(static_res),
        _pack_final(greedy_res),
        _pack_final(micro_res),
        _pack_final(abl_no_slot),
        _pack_final(abl_no_gate),
        _pack_final(abl_no_arch),
        _pack_final(abl_no_proxy),
    ]

    full_payload = {
        "summaries": all_summaries,
        "naive_collapse_trace": collapse_res["trace"],
        "greedy_trace": greedy_res["trace"],
        "micro_rsi_trace": micro_res["trace"],
        "micro_rsi_candidate_logs": micro_res["candidate_logs"],
        "micro_rsi_op_stats": micro_res["op_stats"],
    }

    with open(os.path.join(RESULTS_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_payload, f, indent=2, ensure_ascii=False)

    print("\n=== Main & Ablation Summary (Held-Out 4 Seeds) ===")
    header = f"{'Regime':<25} | {'HO Acc':>8} | {'HO BWT':>8} | {'TailRec':>8} | {'OOD Acc':>8} | {'Units/NoPrx':>11} | {'Pruned/Rej/Acc':>14}"
    print(header)
    print("-" * len(header))
    for item in all_summaries:
        ho = item["holdout"]
        ood = item["ood"]
        u_str = f"{item['total_eval_task_units']}/{item.get('full_eval_units_without_proxy', item['total_eval_task_units'])}"
        p_str = f"{item.get('proxy_pruned_count',0)}/{item.get('rejected_gate_count',0)}/{item.get('accepted_count',0)}"
        print(
            f"{item['regime']:<25} | {_fmt_pct(ho['avg_acc_mean']):>8} | "
            f"{ho['bwt_mean']:>+8.4f} | {_fmt_pct(ho['tail_recall_mean']):>8} | "
            f"{_fmt_pct(ood['avg_acc_mean']):>8} | {u_str:>11} | {p_str:>14}"
        )

    print("\n=== Naive Self-Training Model Collapse Trace ===")
    for row in collapse_res["trace"]:
        print(
            f"Gen {int(row['generation'])}: HO_Acc={_fmt_pct(row['holdout_acc'])}, "
            f"TailRec={_fmt_pct(row['tail_recall'])}, Entropy={row['pred_entropy']:.4f}"
        )

    print("\n=== ContinualMicroRSI Generational Trajectory ===")
    for row in micro_res["trace"]:
        ho = row["holdout"]
        ood = row["ood"]
        print(
            f"Gen {row['generation']}: SearchUtil={row['search_util']:.4f}, "
            f"HO_Acc={_fmt_pct(ho['avg_acc_mean'])}, HO_BWT={ho['bwt_mean']:+.4f}, "
            f"TailRec={_fmt_pct(ho['tail_recall_mean'])}, OOD_Acc={_fmt_pct(ood['avg_acc_mean'])}, "
            f"Arch={row['best_arch']}, Units={row['eval_task_units']}"
        )

    print(f"\nSaved full JSON results and evolved Python harness to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
