"""Panda joint targets. Slices are zero-based, end exclusive."""

import torch

# qpos and qvel widths, excluding simulation time
LAYOUT = {
    "Door": (11, 11), "Lift": (16, 15), "Wipe": (7, 7),
    "Stack": (23, 21), "NutAssemblySquare": (23, 21),
    **{"PickPlace" + name: (37, 33) for name in ("Bread", "Can", "Cereal", "Milk", "Single")},
}


def joints(state, task):
    if task == "robocasa":
        if state.shape[-1] != 30:
            raise ValueError("Expected 30 RoboCasa values")
        return torch.cat((state[..., :7], state[..., 14:16]), dim=-1)

    nq, nv = LAYOUT[task]
    if state.shape[-1] != 1 + nq + nv:
        raise ValueError(f"Unexpected simulator state for {task}")
    if task == "Wipe":
        return torch.nn.functional.pad(state[..., 1:8], (0, 2))
    return state[..., 1:10]


def joint_target(data, task, start, end):
    # Exclusive endpoint
    before = joints(data["input_state"][start], task)
    after = joints(data["observation_state"][end - 1], task)
    mask = torch.ones(9, dtype=torch.bool)
    if task == "Wipe":
        mask[7:] = False
    return {"joint_delta": after - before, "joint_mask": mask}
