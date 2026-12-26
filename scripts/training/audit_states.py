import json
import torch

from pathlib import Path


ROOT = Path(
    "/mnt/c/Users/adity/wam-0.1-features/dinov2_vits14"
)


def inspect_trajectory(path):
    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
        mmap=True
    )
    current = data["input_state"].float()
    future = data["observation_state"].float()
    delta = future - current

    print("\n" + "=" * 60)

    print("Task :", data["task"])
    print("File :", path.name)

    print("Input shape :", current.shape)
    print("Output shape :", future.shape)
    print("Actions :", data["actions"].shape)

    metadata = data.get("metadata", {})

    print("\nMetadata keys :")
    print(list(metadata.keys()))


    for key, value in metadata.items():

        if any(word in key.lower() for word in [
            "state", "joint", "robot",
            "qpos", "qvel", "eef",
            "gripper", "layout"
        ]):
            print(key, ":", str(value)[:500])

    continuity = torch.equal(
        current[1:],
        future[:-1]
    )

    print("\nState continuity :", continuity)
    print("\nState statistics")

    print(
        f"{'Dim':>5}"
        f"{'Mean':>12}"
        f"{'Std':>12}"
        f"{'Min':>12}"
        f"{'Max':>12}"
        f"{'Change':>12}"
    )

    for i in range(current.shape[1]):

        values = current[:, i]

        change = delta[:, i].abs().mean()

        print(
            f"{i:>5}"
            f"{values.mean().item():>12.5f}"
            f"{values.std(unbiased=False).item():>12.5f}"
            f"{values.min().item():>12.5f}"
            f"{values.max().item():>12.5f}"
            f"{change.item():>12.5f}"
        )

    variation = delta.abs().amax(dim=0)

    constant = torch.where(
        variation < 1e-6
    )[0]

    print("\nConstant dimensions :", constant.tolist())

    print("Finite input :", torch.isfinite(current).all().item())
    print("Finite output :", torch.isfinite(future).all().item())


def main():

    index = json.loads(
        (ROOT / "dataset_index.json").read_text()
    )

    split = json.loads(
        (ROOT / "train_val_split.json").read_text()
    )

    train = set(
        split["splits"]["train"]["trajectories"]
    )

    inspected = set()

    for row in index["trajectories"]:

        trajectory = row["trajectory"]

        if trajectory not in train:
            continue

        parts = trajectory.split("/")

        task = parts[1]

        if task in inspected:
            continue

        path = ROOT / row["file"]

        inspect_trajectory(path)

        inspected.add(task)

    print("\nTasks inspected :", len(inspected))
    print("STATE INSPECTION COMPLETE")


if __name__ == "__main__":
    main()