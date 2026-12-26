import torch


def save_checkpoint(path, identity, model, optimizer, cursor, scheduler=None):
    state = {
        "identity": identity,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cursor": cursor.copy(),
    }
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    temporary = path.with_suffix(".pt.partial")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_checkpoint(path, identity, model, optimizer, scheduler=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity:
        raise ValueError("Training data, schedule or configuration changed.")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
        if scheduler.last_epoch != state["cursor"]["steps"]:
            raise ValueError("Scheduler and checkpoint steps disagree")
    return state["cursor"]
