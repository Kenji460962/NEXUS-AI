"""Generate text from a saved NEXUS-AI checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model.transformer import NEXUSTransformer
from tokenizer.tokenizer import CharTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--prompt", default="NEXUS")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    tokenizer_path = checkpoint_path.parent / "tokenizer.json"
    tokenizer = CharTokenizer.load(tokenizer_path)
    model = NEXUSTransformer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prompt = args.prompt
    try:
        encoded = tokenizer.encode(prompt)
    except ValueError as exc:
        raise SystemExit(f"Prompt error: {exc}") from exc
    if not encoded:
        encoded = [0]
    idx = torch.tensor([encoded], dtype=torch.long)
    output = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
    )
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
