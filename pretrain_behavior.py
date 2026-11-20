#!/usr/bin/env python3

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from behavior_model import (behavior_network_config, build_behavior_actor,
                            load_behavior_checkpoint, mapping_tokens)

RATING_LOSS_WEIGHT = 1.0


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path,
                        help="Directory exported by scripts/export_behavior_data.py")
    parser.add_argument("--feedback", required=True, choices=("implicit", "explicit"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Default: 256 implicit / 1024 explicit")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default: unseeded)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=None)
    return parser


def batch_outputs(actor, batch, explicit, device):
    kwargs = {"rating": batch["ratings"]} if explicit else {}
    output = actor(batch["items"], inp_len=batch["lengths"], **kwargs)
    row = torch.arange(len(batch["target_items"]), device=device)
    position = batch["lengths"].reshape(-1).to(device) - 1
    logits = output.logits[row, 0, position]
    predicted_ratings = output.dense_logits[row, 0, position, 0] if explicit else None
    return logits, predicted_ratings


def evaluate(actor, loader, explicit, device):
    hits, count, rating_squared_error = 0, 0, 0.0
    with torch.no_grad():
        for batch in loader:
            logits, predicted_ratings = batch_outputs(actor, batch, explicit, device)
            targets = batch["target_items"].to(device)
            top = logits.topk(10, dim=-1).indices
            hits += (top == targets[:, None]).any(dim=1).sum().item()
            count += len(targets)
            if explicit:
                rating_squared_error += F.mse_loss(
                    predicted_ratings, batch["target_ratings"].to(device), reduction="sum").item()
    return {"hr@10": hits / count, "rating_mse": rating_squared_error / count if explicit else None,
            "examples": count}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def train(args):
    explicit = args.feedback == "explicit"
    if args.batch_size is None:
        args.batch_size = 1024 if explicit else 256
    for name in ("epochs", "batch_size", "patience"):
        if getattr(args, name) < 1:
            raise ValueError("--{} must be positive".format(name.replace("_", "-")))
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive and finite")
    if args.threads is not None and args.threads < 1:
        raise ValueError("--threads must be positive")
    if (args.output_dir / "policy_best.pth").exists():
        raise ValueError("Output checkpoint already exists; choose a new --output-dir")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; pass --device cpu")
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    from behavior_data import load_behavior_data, collate_behavior
    datasets, mapping, input_metadata = load_behavior_data(args.data, explicit)
    tokens = mapping_tokens(mapping)
    if len(tokens) < 10:
        raise ValueError("HR@10 requires at least 10 vocabulary entries, including padding")
    config = behavior_network_config(len(tokens), explicit, architecture="lstm_residual_v1")
    loaders = {split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                                 collate_fn=collate_behavior, num_workers=0)
               for split, dataset in datasets.items()}
    actor = build_behavior_actor(config, device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.learning_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "feedback": args.feedback, "seed": args.seed,
        "architecture": config['architecture'],
        "input_provenance": input_metadata,
        "examples": {split: len(dataset) for split, dataset in datasets.items()},
        "selection": "maximum validation HR@10; earliest epoch wins ties",
        "loss": "next-item cross entropy + rating_loss_weight * rating MSE" if explicit else "next-item cross entropy",
        "rating_loss_weight": RATING_LOSS_WEIGHT if explicit else 0.0,
        "training_details": {"rating_lookup": "item embedding" if explicit else None,
                             "validation_includes_padding_candidate": True,
                             "initial_best_hr": 0.0},
        "command": [sys.executable] + sys.argv,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "python_version": sys.version.split()[0], "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda, "device": str(device),
    }
    write_json(args.output_dir / "item_mapping.json", mapping)
    write_json(args.output_dir / "model_config.json", config)
    write_json(args.output_dir / "input_data.json", input_metadata)
    history, best_hit, best_epoch = [], 0.0, 0
    best_epoch_index = 0
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        actor.train()
        loss_sum, examples = 0.0, 0
        for batch in loaders["train"]:
            logits, predicted_ratings = batch_outputs(actor, batch, explicit, device)
            loss = F.cross_entropy(logits, batch["target_items"].to(device))
            if explicit:
                loss = loss + RATING_LOSS_WEIGHT * F.mse_loss(predicted_ratings, batch["target_ratings"].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss; inspect the data and learning rate")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            count = len(batch["target_items"])
            loss_sum += loss.item() * count
            examples += count
        validation = evaluate(actor, loaders["validation"], explicit, device)
        record = {"epoch": epoch, "train_loss": loss_sum / examples, "validation": validation}
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation["hr@10"] > best_hit:
            best_hit, best_epoch = validation["hr@10"], epoch
            best_epoch_index = epoch - 1
            checkpoint_metadata = dict(metadata, best_epoch=best_epoch, best_validation=validation)
            torch.save({"format_version": 1, "network_config": config,
                        "item_tokens": tokens, "metadata": checkpoint_metadata,
                        "state_dict": {name: tensor.detach().cpu() for name, tensor in actor.state_dict().items()}},
                       args.output_dir / "policy_best.pth")
            torch.save({name: tensor.detach().cpu() for name, tensor in actor.state_dict().items()},
                       args.output_dir / "policy_best_state_dict.pth")
        elapsed_epochs = epoch - 1 - best_epoch_index
        if elapsed_epochs >= args.patience:
            break
    write_json(args.output_dir / "training_history.json", history)
    if not (args.output_dir / "policy_best.pth").is_file():
        metadata.update(best_epoch=None, epochs_completed=len(history),
                        elapsed_seconds=time.monotonic() - started, status="no_checkpoint_selected")
        write_json(args.output_dir / "metadata.json", metadata)
        raise ValueError("Selection requires validation HR@10 > 0; no checkpoint was selected")
    actor, selected_metadata = load_behavior_checkpoint(args.output_dir / "policy_best.pth", len(tokens), explicit,
                                                        device=device, expected_item_tokens=tokens)
    metadata.update(best_epoch=best_epoch, best_validation=selected_metadata["best_validation"],
                    test=evaluate(actor, loaders["test"], explicit, device),
                    elapsed_seconds=time.monotonic() - started, epochs_completed=len(history))
    write_json(args.output_dir / "training_history.json", history)
    write_json(args.output_dir / "metadata.json", metadata)
    print(json.dumps({"checkpoint": str(args.output_dir / "policy_best.pth"), "best_epoch": best_epoch,
                      "test": metadata["test"], "elapsed_seconds": metadata["elapsed_seconds"]}), flush=True)
    return metadata


def main():
    parser = make_parser()
    args = parser.parse_args()
    try:
        train(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
