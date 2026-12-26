"""Validation diagnostics. Errors use the same global + spatial MSE as evaluation."""

import torch

from .losses import prediction_loss


def variation(features):
    # Within-batch variance
    return sum(x.float().var(dim=0, unbiased=False).mean() for x in features)


def prediction_metrics(start, predicted, target):
    result = {
        "unchanged": prediction_loss(start, target),
        "correct": prediction_loss(predicted, target),
        "residual_magnitude": prediction_loss(predicted, start).sqrt(),
        "target_magnitude": prediction_loss(target, start).sqrt(),
    }

    # Skip singletons
    count = len(start[0])
    if count > 1:
        result["prediction_variance"] = variation(predicted).expand(count)
        result["target_variance"] = variation(target).expand(count)
    return result


def action_metrics(name, predicted, alternative, target, changed):
    # Matched examples
    return {
        name: prediction_loss(alternative, target)[changed],
        f"correct_on_{name}_subset": prediction_loss(predicted, target)[changed],
        f"{name}_sensitivity": prediction_loss(alternative, predicted)[changed].sqrt(),
    }


def ratios(table):
    # Aggregate first
    pairs = {
        "persistence_ratio": ("correct", "unchanged"),
        "residual_ratio": ("residual_magnitude", "target_magnitude"),
        "variance_ratio": ("prediction_variance", "target_variance"),
    }
    result = {}
    for name, (a, b) in pairs.items():
        if a in table and b in table and table[b]["mean"] > 0:
            result[name] = {
                "mean": table[a]["mean"] / table[b]["mean"],
                "samples": table[a]["samples"],
            }
    return result
