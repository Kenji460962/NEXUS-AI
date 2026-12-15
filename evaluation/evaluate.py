"""Evaluate a checkpoint on a text file using average next-token loss."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model.transformer import NEXUSTransformer
from tokenizer.tokenizer import CharTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--text", default="data/tiny_corpus.txt")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    tokenizer = CharTokenizer.load(ckpt_path.parent / "tokenizer.json")
    text = Path(args.text).read_text(encoding="utf-8")
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise SystemExit("Evaluation text must contain at least two known characters.")

    model = NEXUSTransformer(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    x = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0)
    y = torch.tensor(ids[1:], dtype=torch.long).unsqueeze(0)
    # Evaluate in chunks to respect the model context length.
    losses = []
    with torch.no_grad():
        for start in range(0, x.size(1), model.block_size):
            xb = x[:, start : start + model.block_size]
            yb = y[:, start : start + model.block_size]
            if xb.size(1):
                _, loss = model(xb, yb)
                losses.append((loss.item(), xb.numel()))
    mean_loss = sum(v * n for v, n in losses) / sum(n for _, n in losses)
    print(f"Average next-token loss: {mean_loss:.4f}")
    print(f"Perplexity: {torch.exp(torch.tensor(mean_loss)).item():.2f}")


if __name__ == "__main__":
    main()
