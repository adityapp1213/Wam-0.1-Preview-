import torch
from .losses import prediction_loss


@torch.no_grad()
def rollout_endpoint(lower, start, actions, context):
    if actions.shape[1:] != (8, 7):
        raise ValueError("Expected eight ordered Panda actions")
    current = start
    for action in actions.unbind(1):
        current = lower(*current, action, *context)
    return current


def consistency_loss(predicted, teacher, target):
    # Trust better endpoints
    teacher = tuple(x.detach() for x in teacher)
    with torch.no_grad():
        better = prediction_loss(teacher, target) < prediction_loss(predicted, target)
    return (prediction_loss(predicted, teacher) * better).mean()
