import math

from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


def build_optimizer(model, lr=3e-4, weight_decay=0.01):
    decay, no_decay = [], []
    excluded = ("position", "readout", "camera.weight", "source.weight", "action_token")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith(excluded):
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)


def build_scheduler(optimizer, total_steps, warmup_ratio=0.05, min_ratio=0.1):
    if total_steps < 2:
        raise ValueError("Need at least two training steps")
    if not 0 <= warmup_ratio < 1 or not 0 <= min_ratio <= 1:
        raise ValueError("Invalid learning rate ratios")

    warmup_steps = int(total_steps * warmup_ratio)
    decay_steps = total_steps - warmup_steps

    def lr_schedule(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if decay_steps == 1:
            return min_ratio
        progress = min((step - warmup_steps) / (decay_steps - 1), 1.0)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_ratio + (1 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_schedule)
