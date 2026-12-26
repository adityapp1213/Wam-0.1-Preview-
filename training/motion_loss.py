import torch


def motion_loss(prediction, target, previous, strength):
    # Recorded changes
    with torch.no_grad():
        change = (target.float() - previous.float()).norm(dim=-1)
        average = change.mean(dim=(1, 2, 3), keepdim=True)
        relative = change / average.clamp_min(1e-6)
        weights = 1 + strength * relative.clamp(max=3)

    # Weighted patches
    error = (prediction.float() - target.float()).square().mean(dim=-1)
    return (weights * error).sum((1, 2, 3)) / weights.sum((1, 2, 3))
