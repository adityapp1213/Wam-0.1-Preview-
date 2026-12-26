"""Train either world model on the frozen features and save resumable checkpoints."""

import argparse
import math
import fcntl
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from scripts.common import DEFAULT_CONFIG, load_config, sha256_file, write_json
from scripts.dataset.split_dataset import feature_root, read_json
from .training_data import TrajectoryBatchSampler, WAMDataset
from .world_models import WorldModel
from models.level_0 import Level0
from models.level_1 import Level1
from training.checkpoint import save_checkpoint, restore_checkpoint
from training.losses import prediction_loss, rollout_loss
from training.optimizer import build_optimizer, build_scheduler
from training.state_loss import state_loss
from training.consistency_loss import consistency_loss, rollout_endpoint
from training.sampler import MultiTrajectorySampler


CHECKPOINT_SCHEMA = "wam-0.1-world-model-v1"


def training_root(config):
    return Path(config["training"]["output_dir"]).expanduser().resolve()


def feature_identity(root):
    split = sha256_file(root / "train_val_split.json")
    action_stats = read_json(root / "action_stats.json")
    if action_stats["split_sha256"] != split:
        raise ValueError("Action scales must match this train/validation split. Run action-stats again.")
    return {"split_sha256": split, "action_stats_sha256": sha256_file(root / "action_stats.json")}, action_stats


def choose_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def precision(device):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())


def to_device(batch, device):
    return {key: tensor.to(device, non_blocking=True) for key, tensor in batch.items()}


def inputs(batch, level):
    prefix = "input" if level == 0 else "start"
    return batch[f"{prefix}_global"], batch[f"{prefix}_spatial"]


def model_loss(model, batch, rollout_weight, motion_weight=0.0, *, state_weight=0.0,
               lower=None, consistency_weight=0.0):
    level = model.level
    action = batch["action" if level == 0 else "action_chunk"]
    context = (batch["camera_ids"], batch["source_id"])
    start = inputs(batch, level)
    if state_weight:
        prediction, joints = model(*start, action, *context, return_state=True)
    else:
        prediction = model(*start, action, *context)
    target = batch["target_global"], batch["target_spatial"]
    loss = prediction_loss(prediction, target, previous=inputs(batch, level)[1],
                           motion_weight=motion_weight).mean()
    if state_weight:
        loss = loss + state_weight * state_loss(joints, batch["joint_delta"], batch["joint_mask"])
    if consistency_weight:
        endpoint = rollout_endpoint(lower, start, action, context)
        loss = loss + consistency_weight * consistency_loss(prediction, endpoint, target)
    if "rollout_actions" in batch:
        mask = batch["rollout_valid"]
        errors = []
        for step in range(mask.shape[1]):
            prediction = model(*prediction, batch["rollout_actions"][:, step], *context)
            previous = target[1]
            target = batch["rollout_global"][:, step], batch["rollout_spatial"][:, step]
            errors.append(prediction_loss(prediction, target, previous=previous,
                                          motion_weight=motion_weight))
        loss = loss + rollout_weight * rollout_loss(errors, mask)
    return loss


def build_model(level, settings, stats, action_free, modular):
    if modular and not action_free:
        if level == 0:
            return Level0(stats, settings["width"], settings["depth"], settings["heads"],
                          adaptive=settings.get("adaptive", False),
                          state_head=settings.get("state_head", False))
        return Level1(stats, **settings)
    return WorldModel(level, settings, stats, action_free)


def train(args, config, directory):
    settings = config["training"]
    root = feature_root(config)
    data_id, action_stats = feature_identity(root)
    level = args.level
    if args.scaled:
        settings = dict(settings, model=settings["scaled"][f"level_{level}"])
    if args.adaptive:
        settings = dict(settings, model=dict(settings["model"], adaptive=True))
    if args.state_weight:
        settings = dict(settings, model=dict(settings["model"], state_head=True))
    batch_size = args.batch_size or settings["batch_size"]
    rollout_steps = settings["rollout_steps"] if level == 0 else 1
    modular = args.schedule_steps is not None
    dataset = WAMDataset(root, "train", level, cache_size=16 if modular else 4,
                         context=True, rollout_steps=rollout_steps, state_targets=bool(args.state_weight))
    if modular:
        sampler = MultiTrajectorySampler(dataset, batch_size, pool_size=16, seed=settings["seed"])
    else:
        sampler = TrajectoryBatchSampler(dataset, batch_size, shuffle=True, seed=settings["seed"])
    batches_per_epoch = len(sampler)
    device = choose_device()
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("The smoke test requires CUDA.")
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=device.type == "cuda")
    torch.manual_seed(settings["seed"])
    model = build_model(level, settings["model"], action_stats, args.action_free, modular).to(device)
    model.train()
    scheduler = None
    if modular:
        optimizer = build_optimizer(model, settings["learning_rate"], settings["weight_decay"])
        scheduler = build_scheduler(optimizer, args.schedule_steps)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                      weight_decay=settings["weight_decay"])
    identity = {
        "schema": CHECKPOINT_SCHEMA, "level": level, "action_free": args.action_free,
        "data": data_id, "model": settings["model"], "batch_size": batch_size,
        "seed": settings["seed"], "learning_rate": settings["learning_rate"],
        "weight_decay": settings["weight_decay"], "rollout_steps": rollout_steps,
        "rollout_weight": settings["rollout_weight"],
    }
    if modular:
        identity.update(schedule_steps=args.schedule_steps, pool_size=16)
    if args.motion_weight:
        identity["motion_weight"] = args.motion_weight
    lower = None
    if args.state_weight:
        identity["state_weight"] = args.state_weight
    if args.consistency_weight:
        saved = torch.load(args.teacher, map_location="cpu", weights_only=True)
        meta = saved["identity"]
        if (meta["schema"] != CHECKPOINT_SCHEMA or meta["level"] != 0 or meta["action_free"]
                or meta["data"] != data_id or saved["cursor"]["steps"] < 1):
            raise ValueError("Expected a compatible Level 0 teacher")
        lower = build_model(0, meta["model"], action_stats, False, "schedule_steps" in meta)
        lower.load_state_dict(saved["model"])
        lower.requires_grad_(False).eval().to(device)
        del saved
        identity.update(teacher_sha256=sha256_file(args.teacher), consistency_weight=args.consistency_weight)
    checkpoint_path = directory / "latest.pt"
    cursor = {"steps": 0, "epoch": 0, "next_batch": 0, "samples": 0, "last_loss": None}
    if args.resume:
        cursor = restore_checkpoint(checkpoint_path, identity, model, optimizer, scheduler)
        print(f"Resumed at step {cursor['steps']}, epoch {cursor['epoch']}, batch {cursor['next_batch']}")
    elif checkpoint_path.exists():
        raise FileExistsError("A checkpoint already exists. Pass --resume or choose a new run name.")
    if cursor["steps"] > args.steps:
        raise ValueError("--steps is the total target and must be at least the saved step.")

    parameters = sum(parameter.numel() for parameter in model.parameters())
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Level {level} | {parameters:,} parameters | {gpu_name} | batch {batch_size} | rollout {rollout_steps}")
    start = perf_counter()
    starting_step, starting_samples = cursor["steps"], cursor["samples"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    stop = False
    while cursor["steps"] < args.steps and not stop:
        sampler.set_epoch(cursor["epoch"], cursor["next_batch"])
        for batch in loader:
            if args.max_seconds and perf_counter() - start >= args.max_seconds:
                stop = True
                break
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with precision(device):
                loss = model_loss(model, batch, settings["rollout_weight"], args.motion_weight,
                                  state_weight=args.state_weight, lower=lower,
                                  consistency_weight=args.consistency_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Training produced a non-finite loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if scheduler is not None:
                cursor["lr"] = optimizer.param_groups[0]["lr"]
                scheduler.step()

            cursor["steps"] += 1
            cursor["next_batch"] += 1
            cursor["samples"] += len(batch["source_id"])
            cursor["last_loss"] = loss.item()
            if cursor["next_batch"] == batches_per_epoch:
                cursor["epoch"] += 1
                cursor["next_batch"] = 0
            step = cursor["steps"]
            if step == starting_step + 1 or step % args.log_every == 0 or step == args.steps:
                print(f"step {step:,}/{args.steps:,} | loss {cursor['last_loss']:.6f}")
            if step % args.checkpoint_every == 0 and step < args.steps:
                save_checkpoint(checkpoint_path, identity, model, optimizer, cursor, scheduler)
            if step >= args.steps:
                break
    save_checkpoint(checkpoint_path, identity, model, optimizer, cursor, scheduler)
    elapsed = perf_counter() - start
    write_json(directory / "training_report.json", {
        "level": level, "device": gpu_name, "parameters": parameters, "cursor": cursor,
        "new_steps": cursor["steps"] - starting_step, "elapsed_seconds": round(elapsed, 3),
        "samples_per_second": round((cursor["samples"] - starting_samples) / elapsed, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else None,
        "stopped_at_deadline": stop,
    })
    print(f"Saved {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--level", type=int, choices=(0, 1), required=True)
    parser.add_argument("--steps", type=int, required=True, help="Total optimizer steps, including previous runs.")
    parser.add_argument("--run", required=True, help="Name for this experiment's output folder.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--schedule-steps", type=int,
                        help="Enable modular models and pooled sampling with this fixed cosine schedule length.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--action-free", action="store_true", help="Train the action-free comparison model.")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-seconds", type=float, help="Time limit for this invocation.")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--scaled", action="store_true", help="Use the larger per-level model settings.")
    parser.add_argument("--adaptive", action="store_true", help="Condition each transformer block on the encoded action.")
    parser.add_argument("--motion-weight", type=float, default=0.0,
                        help="Weight spatial errors by recorded feature change (0 disables).")
    parser.add_argument("--state-weight", type=float, default=0.0)
    parser.add_argument("--consistency-weight", type=float, default=0.0)
    parser.add_argument("--teacher", type=Path, help="Frozen Level 0 checkpoint for Level 1")
    args = parser.parse_args()
    if any(not math.isfinite(w) or w < 0 for w in (args.state_weight, args.consistency_weight)):
        parser.error("Auxiliary weights must be finite and nonnegative")
    if (args.state_weight or args.consistency_weight) and (args.action_free or not args.schedule_steps):
        parser.error("Auxiliary losses require --schedule-steps and actions")
    if bool(args.teacher) != bool(args.consistency_weight) or (args.teacher and args.level != 1):
        parser.error("Use --teacher and positive --consistency-weight together on Level 1")
    if not math.isfinite(args.motion_weight) or not 0 <= args.motion_weight <= 1:
        parser.error("--motion-weight must be between 0 and 1")
    if args.adaptive and (args.schedule_steps is None or args.action_free):
        parser.error("--adaptive requires --schedule-steps and an action-conditioned model")
    if args.scaled and args.schedule_steps is None:
        parser.error("--scaled requires --schedule-steps")
    if args.schedule_steps is not None and args.schedule_steps < max(2, args.steps):
        parser.error("Schedule length must cover the requested steps and be at least two.")
    if (min(args.steps, args.checkpoint_every, args.log_every) < 1
            or (args.batch_size is not None and args.batch_size < 1)
            or (args.max_seconds is not None and args.max_seconds <= 0)):
        parser.error("Steps, checkpoint interval, batch size, and time limit must be positive.")
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        parser.error("--run must be a single directory name.")
    config, _ = load_config(args.config)
    variant = f"level_{args.level}" + ("_action_free" if args.action_free else "")
    directory = training_root(config) / args.run / variant
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".training.lock").open("a") as lock:
        try:    
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"Training is already running in {directory}.") from error
        train(args, config, directory)


if __name__ == "__main__":
    main()
