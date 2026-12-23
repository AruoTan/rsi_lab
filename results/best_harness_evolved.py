"""Auto-evolved HarnessProgram gen=17 (parent=12, op=Improve_ChannelGate, diag=NOISY_CHANNEL)."""

import math

ARCH_MODE = 'monolithic'
PARAMS = {'lr': 0.08, 'epochs': 14.0, 'num_slots': 4.0, 'em_iters': 3.0, 'em_temp': 1.2, 'ema_momentum': 0.18, 'snr_thresh': 0.8436951239671776, 'drift_penalty': 0.449567522288589, 'pseudo_conf': 0.6182337654528619, 'pseudo_margin': 0.1782278205938166, 'tail_boost': 1.5668320318338016, 'anchor_mix': 0.5317317694173966, 'ewc_lambda': 0.5, 'replay_ratio': 0.25, 'cbp_reset_frac': 0.0, 'target_rank': 3.2, 'proxy_threshold': 0.58}

def channel_gate_policy(snr_list, drift_list, params):
    tau = params['snr_thresh']
    return [1.0 if s >= tau else 0.15 for s in snr_list]

def pseudo_filter_policy(probs, entropy, margin, class_counts, params):
    conf = max(probs)
    pred = probs.index(conf)
    avg_c = sum(class_counts) / max(1, len(class_counts))
    is_tail = class_counts[pred] < 0.75 * avg_c
    req_conf = params['pseudo_conf'] - (0.12 if is_tail else 0.0)
    req_margin = params['pseudo_margin'] * (0.65 if is_tail else 1.0)
    if conf >= req_conf and margin >= req_margin:
        w = params['tail_boost'] if is_tail else 0.85
        return True, w
    return False, 0.0

def continual_update_policy(task_idx, grad_norm, val_drift, eff_rank, params):
    rank_drop = max(0.0, 1.0 - eff_rank / max(1.0, params['target_rank']))
    ewc = params['ewc_lambda'] * (1.0 + 0.4 * val_drift)
    rep = min(1.0, params['replay_ratio'] + 0.15 * (task_idx > 0))
    cbp = params['cbp_reset_frac'] * (1.0 + 1.5 * rank_drop)
    lr_s = 1.0 / (1.0 + 0.12 * task_idx)
    return {
        'ewc_lambda': ewc,
        'replay_ratio': rep,
        'cbp_reset_frac': min(0.35, cbp),
        'lr_scale': lr_s,
    }

def proxy_gate_policy(prefix_acc, prefix_tail, prefix_bwt, params):
    score = 0.50 * prefix_acc + 0.30 * prefix_tail + 0.20 * max(0.0, 1.0 + prefix_bwt)
    return score >= params['proxy_threshold'] and prefix_bwt >= -0.35
