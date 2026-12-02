import numpy as np


def print_metrics(metrics_dict):
    for key, value in metrics_dict.items():
        print(f"-- {key}: {value:.5f} \n")


def log_sigmoid(x, inf_val=-100):
    out = np.log(1 / (1 + np.exp(-x))).reshape(-1)
    out = [v if np.isfinite(v) else inf_val for v in out]
    return out


def score(logits, y):
    """Skill score: ignorance loss minus the base-rate ignorance loss."""
    base_rate = np.sum(y) / len(y)
    ignorance = y * log_sigmoid(logits) + (1 - y) * log_sigmoid(-logits)
    ignorance = np.mean(ignorance)
    ignorance_base = base_rate * np.log(base_rate) + (1 - base_rate) * np.log(
        1 - base_rate
    )
    return ignorance - ignorance_base
