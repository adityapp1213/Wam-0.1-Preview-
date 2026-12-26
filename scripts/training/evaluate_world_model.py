"""Compare a trained predictor against persistence, shuffled actions, and learned controls."""

import argparse
from training.consistency_loss import rollout_endpoint
from training.diagnostics import prediction_metrics, action_metrics, ratios
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.common import DEFAULT_CONFIG, load_config, write_json
from scripts.dataset.split_dataset import feature_root, source_group
from .train_world_model import (
    CHECKPOINT_SCHEMA, build_model, choose_device, feature_identity, inputs, precision, to_device, training_root,
)
from .training_data import CHUNK_LENGTH, TrajectoryBatchSampler, WAMDataset
from training.losses import prediction_loss as prediction_error


def load_model(path, level, no_action, data_id, action_stats, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    if (identity["schema"] != CHECKPOINT_SCHEMA or identity["data"] != data_id
            or identity["level"] != level or identity["action_free"] != no_action
            or not saved["cursor"]["steps"]):
        raise ValueError(f"Checkpoint is incompatible with this evaluation: {path}")
    model = build_model(level, identity["model"], action_stats, no_action, "schedule_steps" in identity).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), saved["cursor"]["steps"]


def evaluation_batches(dataset, cap):
    batches, tasks = [], []
    per_source = defaultdict(int)
    for batch in TrajectoryBatchSampler(dataset, batch_size=8):
        position = bisect_right(dataset.offsets, batch[0]) - 1
        key = dataset.rows[position]["trajectory"]
        source = source_group(key)
        if cap is None or per_source[source] < cap:
            batches.append(batch)
            tasks.append((source, key.rsplit("/", 1)[0]))
            per_source[source] += 1
    return batches, tasks


def metrics_table(accumulator):
    table = {
        metric: {"mean": total / count, "samples": count}
        for metric, (total, count) in accumulator.items() if count
    }
    table.update(ratios(table))
    return table


@torch.inference_mode()
def evaluate(model, dataset, device, cap, action_free=None, lower=None):
    batches, groups = evaluation_batches(dataset, cap)
    loader = DataLoader(dataset, batch_sampler=batches, num_workers=0, pin_memory=device.type == "cuda")
    by_source = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    by_task = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    overall = defaultdict(lambda: [0.0, 0])
    for host_batch, (source, task) in zip(loader, groups):
        batch = to_device(host_batch, device)
        start = inputs(batch, model.level)
        target = batch["target_global"], batch["target_spatial"]
        action = batch["action" if model.level == 0 else "action_chunk"]
        context = batch["camera_ids"], batch["source_id"]
        with precision(device):
            if "joint_delta" in batch:
                predicted, joints = model(*start, action, *context, return_state=True)
            else:
                predicted = model(*start, action, *context)
            result = prediction_metrics(start, predicted, target)
            if "joint_delta" in batch:
                error = (joints.float() - batch["joint_delta"]).abs()
                result["arm_mae_rad"] = error[:, :7].mean(1)
                fingers = batch["joint_mask"][:, 7]
                if fingers.any():
                    result["finger_mae_m"] = error[fingers, 7:].mean(1)
            permuted = action.roll(1, dims=0)
            changed = (action != permuted).flatten(1).any(1)
            if changed.any():
                result.update(action_metrics("shuffled", predicted, model(*start, permuted, *context), target, changed))
            if model.level == 1:
                reverse = action.flip(1)
                reordered = (action != reverse).flatten(1).any(1)
                if reordered.any():
                    result.update(action_metrics("reversed", predicted, model(*start, reverse, *context), target, reordered))
            if action_free is not None:
                result["trained_action_free"] = prediction_error(action_free(*start, action, *context), target)
            if lower is not None:
                chained = rollout_endpoint(lower, start, action, context)
                result["endpoint_disagreement"] = prediction_error(predicted, chained)
                result["eight_level0_steps"] = prediction_error(chained, target)

        for metric, errors in result.items():
            if not torch.isfinite(errors).all():
                raise FloatingPointError(f"Non-finite {metric} errors for {task}.")
            total, count = errors.sum().item(), len(errors)
            for group in (overall, by_source[source], by_task[task]):
                group[metric][0] += total
                group[metric][1] += count
    return {
        "overall": metrics_table(overall),
        "by_source": {name: metrics_table(group) for name, group in by_source.items()},
        "by_task": {name: metrics_table(group) for name, group in by_task.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--level", type=int, choices=(0, 1), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--batches-per-source", type=int, help="Limit batches for a quick check.")
    parser.add_argument("--compare-action-free", action="store_true")
    parser.add_argument("--compare-rollout", action="store_true", help="Compare Level 1 against eight Level 0 steps.")
    args = parser.parse_args()
    if (args.batches_per_source is not None and args.batches_per_source < 1) or (args.compare_rollout and args.level != 1):
        parser.error("Use a positive batch cap and use --compare-rollout only for Level 1.")
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        parser.error("--run must be a single directory name.")
    config, _ = load_config(args.config)
    root = feature_root(config)
    data_id, action_stats = feature_identity(root)
    device = choose_device()
    run = training_root(config) / args.run
    directory = run / f"level_{args.level}"
    model, steps = load_model(directory / "latest.pt", args.level, False, data_id, action_stats, device)
    free_model, free_steps = None, None
    lower, lower_steps = None, None
    if args.compare_action_free:
        free_model, free_steps = load_model(
            run / f"level_{args.level}_action_free" / "latest.pt", args.level, True, data_id, action_stats, device,
        )
    if args.compare_rollout:
        lower, lower_steps = load_model(run / "level_0" / "latest.pt", 0, False, data_id, action_stats, device)
    dataset = WAMDataset(root, "validation", args.level, context=True,
                         state_targets=getattr(model, "state_head", None) is not None)
    report = evaluate(model, dataset, device, args.batches_per_source, free_model, lower)
    report.update(level=args.level, model_steps=steps, action_free_steps=free_steps, level0_steps=lower_steps,
                  batches_per_source=args.batches_per_source, data=data_id)
    for metric, score in report["overall"].items():
        print(f"{metric}: {score['mean']:.6f} ({score['samples']:,} validation examples)")
    suffix = "_sample" if args.batches_per_source is not None else ""
    output = directory / f"evaluation{suffix}.json"
    write_json(output, report)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
