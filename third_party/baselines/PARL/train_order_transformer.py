#!/usr/bin/env python3
import argparse
import json
import os
import random
import pickle

import torch
from torch import nn
try:
    from torchtext.vocab import build_vocab_from_iterator
except (ImportError, OSError):
    from util.simple_vocab import build_vocab_from_iterator

from util.transformer_model import TransformerModel
from util.data_process import data_process, batchify, get_batch, generate_square_subsequent_mask
from util.marl_data_adapter import ensure_parl_dataset_from_recbole


def _safe_max_int(values):
    max_val = 0
    for value in values:
        try:
            max_val = max(max_val, int(value))
        except Exception:
            continue
    return max_val


def build_sequences(train_dict):
    sequences = []
    max_len = 0
    for user_id, user_data in train_dict.items():
        items = [str(item) for item in user_data["item"]]
        if not items:
            continue
        sequences.append(items)
        max_len = max(max_len, len(items))
    return sequences, max_len


def split_sequences(sequences, val_ratio, seed):
    if val_ratio <= 0:
        return sequences, []
    rng = random.Random(seed)
    indices = list(range(len(sequences)))
    rng.shuffle(indices)
    split_idx = max(1, int(len(indices) * (1 - val_ratio)))
    train_idx = indices[:split_idx]
    val_idx = indices[split_idx:]
    train_seq = [sequences[i] for i in train_idx]
    val_seq = [sequences[i] for i in val_idx]
    return train_seq, val_seq


def train_epoch(model, train_data, ntokens, bptt, device, optimizer, criterion, clip):
    model.train()
    total_loss = 0.0
    batches = 0
    for i in range(0, train_data.size(0) - 1, bptt):
        data, targets = get_batch(train_data, bptt, i)
        src_mask = generate_square_subsequent_mask(data.size(0)).to(device)
        optimizer.zero_grad()
        output = model(data, src_mask)
        loss = criterion(output.view(-1, ntokens), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
        batches += 1
    return total_loss / max(1, batches)


def eval_epoch(model, data_source, ntokens, bptt, device, criterion):
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for i in range(0, data_source.size(0) - 1, bptt):
            data, targets = get_batch(data_source, bptt, i)
            src_mask = generate_square_subsequent_mask(data.size(0)).to(device)
            output = model(data, src_mask)
            loss = criterion(output.view(-1, ntokens), targets)
            total_loss += loss.item()
            batches += 1
    return total_loss / max(1, batches)


def main():
    parser = argparse.ArgumentParser(description="Train transformer for PARL order rearrangement.")
    parser.add_argument("--save_data_path", required=True, help="RecBole dataset .pth path.")
    parser.add_argument("--dataset", default="ecommerce", help="Dataset name (used for checkpoint naming).")
    parser.add_argument("--data_root", default="data", help="Root directory for PARL data cache.")
    parser.add_argument("--marl_implicit", action="store_true", help="Treat data as implicit feedback.")
    parser.add_argument("--seed", type=int, default=44, help="Random seed.")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs.")
    parser.add_argument("--train_batch_size", type=int, default=200, help="Batch size for training.")
    parser.add_argument("--bptt", type=int, default=50, help="Sequence length for BPTT.")
    parser.add_argument("--lr", type=float, default=2.0, help="Learning rate.")
    parser.add_argument("--emsize", type=int, default=200, help="Embedding dimension.")
    parser.add_argument("--d_hid", type=int, default=200, help="Transformer hidden dimension.")
    parser.add_argument("--nlayers", type=int, default=10, help="Number of Transformer layers.")
    parser.add_argument("--nhead", type=int, default=10, help="Number of attention heads.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout.")
    parser.add_argument("--clip", type=float, default=0.5, help="Gradient clipping.")
    parser.add_argument("--val_ratio", type=float, default=0.0, help="Validation split ratio.")
    parser.add_argument("--cuda_id", type=int, default=0, help="CUDA device id.")
    parser.add_argument(
        "--transformer_save_path",
        default=None,
        help="Path to save the transformer checkpoint (.pt or directory).",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    data_dir = os.path.join(args.data_root, args.dataset)
    os.makedirs(data_dir, exist_ok=True)
    ensure_parl_dataset_from_recbole(
        args.save_data_path, data_dir, args.dataset, implicit=args.marl_implicit
    )

    train_path = os.path.join(data_dir, f"{args.dataset}_user_dict_train_h5_1.pkl")
    with open(train_path, "rb") as f:
        train_dict = pickle.load(f)

    sequences, max_len = build_sequences(train_dict)
    if len(sequences) < 2:
        raise RuntimeError("Not enough sequences to train the transformer.")

    train_sequences, val_sequences = split_sequences(sequences, args.val_ratio, args.seed)

    vocab = build_vocab_from_iterator(train_sequences, specials=["<unk>"])
    vocab.set_default_index(vocab["<unk>"])

    train_data = data_process(vocab, raw_text_iter=train_sequences)
    device = torch.device(
        f"cuda:{args.cuda_id}" if torch.cuda.is_available() else "cpu"
    )
    train_data = batchify(train_data, args.train_batch_size, device)

    val_data = None
    if val_sequences:
        val_data = data_process(vocab, raw_text_iter=val_sequences)
        val_data = batchify(val_data, args.train_batch_size, device)

    json_save_path = os.path.join(args.data_root, "datasets")
    os.makedirs(json_save_path, exist_ok=True)
    json_path = os.path.join(json_save_path, f"{args.dataset}.json")
    if not os.path.exists(json_path):
        item_ids = set()
        ori_data_dict = {"info": {}, "train_data": {}, "val_data": {}, "test_data": {}}
        for user_id, user_data in train_dict.items():
            items = [str(item) for item in user_data["item"]]
            if not items:
                continue
            ori_data_dict["train_data"][str(user_id)] = items
            item_ids.update(items)
        ori_data_dict["info"] = {
            "max_userId": _safe_max_int(list(ori_data_dict["train_data"].keys())),
            "unique_user_number": len(ori_data_dict["train_data"]),
            "max_itemId": _safe_max_int(list(item_ids)),
            "unique_item_number": len(item_ids),
            "max_record_length": max_len,
        }
        with open(json_path, "w") as f:
            json.dump(ori_data_dict, f)

    ntokens = len(vocab)
    model = TransformerModel(
        ntokens, args.emsize, args.nhead, args.d_hid, args.nlayers, args.dropout
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1.0, gamma=0.95)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model,
            train_data,
            ntokens,
            args.bptt,
            device,
            optimizer,
            criterion,
            args.clip,
        )
        if val_data is not None:
            val_loss = eval_epoch(
                model, val_data, ntokens, args.bptt, device, criterion
            )
            loss_to_track = val_loss
        else:
            loss_to_track = train_loss
        scheduler.step()
        if loss_to_track < best_loss:
            best_loss = loss_to_track

    ckpt_name = (
        f"{args.dataset}_best_model_params_rds-{args.seed}_ems-{args.emsize}"
        f"_d-hid-{args.d_hid}_nlay-{args.nlayers}_nhead-{args.nhead}"
        f"_bptt-{args.bptt}_lr-{args.lr}_epoch-{args.epochs}.pt"
    )
    if args.transformer_save_path:
        if args.transformer_save_path.endswith(".pt"):
            ckpt_path = args.transformer_save_path
        else:
            ckpt_path = os.path.join(args.transformer_save_path, ckpt_name)
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    else:
        model_ckpt_save_path = os.path.join(args.data_root, "transformer_models")
        os.makedirs(model_ckpt_save_path, exist_ok=True)
        ckpt_path = os.path.join(model_ckpt_save_path, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved transformer checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
