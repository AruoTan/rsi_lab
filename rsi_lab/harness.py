"""Executable, AST-verified Harness representation for Micro-RSI.

A HarnessProgram bundles:
1. Architectural representation mode ('monolithic' vs 'slot_em').
2. Executable Python policy functions (compiled via ast.parse + safety whitelist)
   governing channel gating, slot EM/EMA routing, pseudo-label filtering,
   continual plasticity/anti-forgetting scheduling, and proxy early-stopping.
3. Structured parameters tuned alongside symbolic code variants.
"""

from __future__ import annotations

import ast
import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

ALLOWED_AST_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
    ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.If, ast.For,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
    ast.Subscript, ast.Index, ast.Slice, ast.List, ast.Tuple, ast.Dict,
    ast.ListComp, ast.comprehension, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.Attribute,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.In, ast.NotIn,
)

SAFE_BUILTINS: Dict[str, Any] = {
    "min": min,
    "max": max,
    "abs": abs,
    "sum": sum,
    "len": len,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "float": float,
    "int": int,
    "bool": bool,
    "round": round,
    "math": math,
}

# Library of valid, interpretable Python policy snippets that RSI operators can select/mutate.
CHANNEL_GATE_POLICIES: Dict[str, str] = {
    "identity": (
        "def channel_gate_policy(snr_list, drift_list, params):\n"
        "    return [1.0 for _ in snr_list]\n"
    ),
    "snr_threshold": (
        "def channel_gate_policy(snr_list, drift_list, params):\n"
        "    tau = params['snr_thresh']\n"
        "    return [1.0 if s >= tau else 0.15 for s in snr_list]\n"
    ),
    "snr_drift_softgate": (
        "def channel_gate_policy(snr_list, drift_list, params):\n"
        "    tau = params['snr_thresh']\n"
        "    dp = params['drift_penalty']\n"
        "    gates = []\n"
        "    for s, d in zip(snr_list, drift_list):\n"
        "        score = (s - tau) * 2.5 - dp * d\n"
        "        g = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, score))))\n"
        "        gates.append(max(0.02, g))\n"
        "    return gates\n"
    ),
}

PSEUDO_FILTER_POLICIES: Dict[str, str] = {
    "accept_all": (
        "def pseudo_filter_policy(probs, entropy, margin, class_counts, params):\n"
        "    return True, 1.0\n"
    ),
    "conf_threshold": (
        "def pseudo_filter_policy(probs, entropy, margin, class_counts, params):\n"
        "    conf = max(probs)\n"
        "    if conf >= params['pseudo_conf']:\n"
        "        return True, 1.0\n"
        "    return False, 0.0\n"
    ),
    "margin_class_balanced": (
        "def pseudo_filter_policy(probs, entropy, margin, class_counts, params):\n"
        "    conf = max(probs)\n"
        "    pred = probs.index(conf)\n"
        "    avg_c = sum(class_counts) / max(1, len(class_counts))\n"
        "    is_tail = class_counts[pred] < 0.75 * avg_c\n"
        "    req_conf = params['pseudo_conf'] - (0.12 if is_tail else 0.0)\n"
        "    req_margin = params['pseudo_margin'] * (0.65 if is_tail else 1.0)\n"
        "    if conf >= req_conf and margin >= req_margin:\n"
        "        w = params['tail_boost'] if is_tail else 0.85\n"
        "        return True, w\n"
        "    return False, 0.0\n"
    ),
}

CONTINUAL_UPDATE_POLICIES: Dict[str, str] = {
    "naive_sgd": (
        "def continual_update_policy(task_idx, grad_norm, val_drift, eff_rank, params):\n"
        "    return {\n"
        "        'ewc_lambda': 0.0,\n"
        "        'replay_ratio': 0.0,\n"
        "        'cbp_reset_frac': 0.0,\n"
        "        'lr_scale': 1.0,\n"
        "    }\n"
    ),
    "static_ewc_replay": (
        "def continual_update_policy(task_idx, grad_norm, val_drift, eff_rank, params):\n"
        "    return {\n"
        "        'ewc_lambda': params['ewc_lambda'],\n"
        "        'replay_ratio': params['replay_ratio'],\n"
        "        'cbp_reset_frac': 0.0,\n"
        "        'lr_scale': 1.0,\n"
        "    }\n"
    ),
    "adaptive_plasticity_guard": (
        "def continual_update_policy(task_idx, grad_norm, val_drift, eff_rank, params):\n"
        "    rank_drop = max(0.0, 1.0 - eff_rank / max(1.0, params['target_rank']))\n"
        "    ewc = params['ewc_lambda'] * (1.0 + 0.4 * val_drift)\n"
        "    rep = min(1.0, params['replay_ratio'] + 0.15 * (task_idx > 0))\n"
        "    cbp = params['cbp_reset_frac'] * (1.0 + 1.5 * rank_drop)\n"
        "    lr_s = 1.0 / (1.0 + 0.12 * task_idx)\n"
        "    return {\n"
        "        'ewc_lambda': ewc,\n"
        "        'replay_ratio': rep,\n"
        "        'cbp_reset_frac': min(0.35, cbp),\n"
        "        'lr_scale': lr_s,\n"
        "    }\n"
    ),
}

PROXY_GATE_POLICIES: Dict[str, str] = {
    "always_full": (
        "def proxy_gate_policy(prefix_acc, prefix_tail, prefix_bwt, params):\n"
        "    return True\n"
    ),
    "early_prune": (
        "def proxy_gate_policy(prefix_acc, prefix_tail, prefix_bwt, params):\n"
        "    score = 0.50 * prefix_acc + 0.30 * prefix_tail + 0.20 * max(0.0, 1.0 + prefix_bwt)\n"
        "    return score >= params['proxy_threshold'] and prefix_bwt >= -0.35\n"
    ),
}


def verify_ast_safety(code_str: str, expected_fn_name: str) -> None:
    """Ensure candidate Python policy code only uses safe AST constructs."""
    tree = ast.parse(code_str)
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST node {type(node).__name__} in {expected_fn_name}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Disallowed dunder name {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute {node.attr}")
    fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(fn_defs) != 1 or fn_defs[0].name != expected_fn_name:
        raise ValueError(f"Expected single function '{expected_fn_name}'")


def compile_policy(code_str: str, fn_name: str) -> Callable[..., Any]:
    verify_ast_safety(code_str, fn_name)
    ns: Dict[str, Any] = dict(SAFE_BUILTINS)
    exec(compile(code_str, f"<{fn_name}>", "exec"), ns, ns)
    return ns[fn_name]


@dataclass
class HarnessProgram:
    gen_id: int
    parent_id: Optional[int]
    arch_mode: str  # 'monolithic' or 'slot_em'
    channel_policy_name: str
    pseudo_policy_name: str
    continual_policy_name: str
    proxy_policy_name: str
    params: Dict[str, float]
    operator_used: str = "init"
    diagnosis: str = "baseline"

    def get_code(self, key: str) -> str:
        mapping = {
            "channel_gate_policy": CHANNEL_GATE_POLICIES[self.channel_policy_name],
            "pseudo_filter_policy": PSEUDO_FILTER_POLICIES[self.pseudo_policy_name],
            "continual_update_policy": CONTINUAL_UPDATE_POLICIES[self.continual_policy_name],
            "proxy_gate_policy": PROXY_GATE_POLICIES[self.proxy_policy_name],
        }
        return mapping[key]

    def compile_all(self) -> Dict[str, Callable[..., Any]]:
        return {
            "channel_gate_policy": compile_policy(self.get_code("channel_gate_policy"), "channel_gate_policy"),
            "pseudo_filter_policy": compile_policy(self.get_code("pseudo_filter_policy"), "pseudo_filter_policy"),
            "continual_update_policy": compile_policy(self.get_code("continual_update_policy"), "continual_update_policy"),
            "proxy_gate_policy": compile_policy(self.get_code("proxy_gate_policy"), "proxy_gate_policy"),
        }

    def clone(self, new_gen_id: int, operator_used: str, diagnosis: str) -> "HarnessProgram":
        return HarnessProgram(
            gen_id=new_gen_id,
            parent_id=self.gen_id,
            arch_mode=self.arch_mode,
            channel_policy_name=self.channel_policy_name,
            pseudo_policy_name=self.pseudo_policy_name,
            continual_policy_name=self.continual_policy_name,
            proxy_policy_name=self.proxy_policy_name,
            params=copy.deepcopy(self.params),
            operator_used=operator_used,
            diagnosis=diagnosis,
        )

    def to_python_source(self) -> str:
        """Render the full self-contained executable Harness specification as Python source."""
        header = (
            f'"""Auto-evolved HarnessProgram gen={self.gen_id} '
            f'(parent={self.parent_id}, op={self.operator_used}, diag={self.diagnosis})."""\n\n'
            f"import math\n\n"
            f"ARCH_MODE = {self.arch_mode!r}\n"
            f"PARAMS = {self.params!r}\n\n"
        )
        bodies = "\n".join(
            [
                self.get_code("channel_gate_policy"),
                self.get_code("pseudo_filter_policy"),
                self.get_code("continual_update_policy"),
                self.get_code("proxy_gate_policy"),
            ]
        )
        return header + bodies

    def signature(self) -> Tuple[Any, ...]:
        rounded_p = tuple((k, round(v, 3)) for k, v in sorted(self.params.items()))
        return (
            self.arch_mode,
            self.channel_policy_name,
            self.pseudo_policy_name,
            self.continual_policy_name,
            rounded_p,
        )


def make_seed_harness(mode: str = "baseline") -> HarnessProgram:
    """Create initial seed Harness H_0."""
    base_params = {
        "lr": 0.08,
        "epochs": 14.0,
        "num_slots": 4.0,
        "em_iters": 3.0,
        "em_temp": 1.2,
        "ema_momentum": 0.18,
        "snr_thresh": 0.70,
        "drift_penalty": 0.35,
        "pseudo_conf": 0.65,
        "pseudo_margin": 0.20,
        "tail_boost": 1.35,
        "anchor_mix": 0.0,
        "ewc_lambda": 0.0,
        "replay_ratio": 0.0,
        "cbp_reset_frac": 0.0,
        "target_rank": 3.2,
        "proxy_threshold": 0.42,
    }
    if mode == "naive_selftrain":
        return HarnessProgram(
            gen_id=0,
            parent_id=None,
            arch_mode="monolithic",
            channel_policy_name="identity",
            pseudo_policy_name="accept_all",
            continual_policy_name="naive_sgd",
            proxy_policy_name="always_full",
            params=base_params,
            operator_used="seed_naive",
            diagnosis="init",
        )
    if mode == "baseline":
        return HarnessProgram(
            gen_id=0,
            parent_id=None,
            arch_mode="monolithic",
            channel_policy_name="identity",
            pseudo_policy_name="conf_threshold",
            continual_policy_name="naive_sgd",
            proxy_policy_name="always_full",
            params=base_params,
            operator_used="seed_baseline",
            diagnosis="init",
        )
    if mode == "micro_rsi_init":
        p = dict(base_params)
        p.update({"ewc_lambda": 1.5, "replay_ratio": 0.35, "anchor_mix": 0.40})
        return HarnessProgram(
            gen_id=0,
            parent_id=None,
            arch_mode="monolithic",
            channel_policy_name="identity",
            pseudo_policy_name="conf_threshold",
            continual_policy_name="static_ewc_replay",
            proxy_policy_name="early_prune",
            params=p,
            operator_used="seed_micro_rsi",
            diagnosis="init",
        )
    raise ValueError(f"Unknown seed mode: {mode}")
