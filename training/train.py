"""Train NEXUS-AI from random initialization."""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
import yaml

from model.transformer import NEXUSTransformer
from tokenizer.tokenizer import CharTokenizer
from training.dataset import get_batch, split_data


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, device):
    model.eval()
    results = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(cfg["eval_iters"]):
            x, y = get_batch(data, cfg["batch_size"], cfg["block_size"], device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_path = Path(cfg["data_path"])
    if not data_path.exists():
        raise FileNotFoundError(f"Training corpus not found: {data_path}")
    text = data_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer.train(text)
    ids = tokenizer.encode(text)
    train_data, val_data = split_data(ids)

    block_size = int(cfg["block_size"])
    if min(len(train_data), len(val_data)) <= block_size:
        raise ValueError(
            "Corpus is too small for the configured block_size. "
            "Add more text or lower block_size in the YAML config."
        )

    model = NEXUSTransformer(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=int(cfg["n_embd"]),
        n_head=int(cfg["n_head"]),
        n_layer=int(cfg["n_layer"]),
        dropout=float(cfg["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Encoded length: {len(ids)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training tokens: {len(train_data)} | Validation tokens: {len(val_data)}")

    checkpoint_dir = Path(cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(checkpoint_dir / "tokenizer.json")

    max_iters = int(cfg["max_iters"])
    for step in range(max_iters + 1):
        if step % int(cfg["eval_interval"]) == 0 or step == max_iters:
            losses = estimate_loss(model, train_data, val_data, cfg, device)
            print(
                f"step {step:5d} | train loss {losses['train']:.4f} "
                f"| val loss {losses['val']:.4f}"
            )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "vocab_size": tokenizer.vocab_size,
                        "block_size": block_size,
                        "n_embd": int(cfg["n_embd"]),
                        "n_head": int(cfg["n_head"]),
                        "n_layer": int(cfg["n_layer"]),
                        "dropout": float(cfg["dropout"]),
                    },
                    "step": step,
                },
                checkpoint_dir / "latest.pt",
            )

        if step == max_iters:
            break
        x, y = get_batch(train_data, cfg["batch_size"], block_size, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        optimizer.step()

    print(f"Training complete. Checkpoint: {checkpoint_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
