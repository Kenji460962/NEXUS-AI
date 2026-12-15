"""A simple character-level tokenizer with a stable, serializable vocabulary."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class CharTokenizer:
    def __init__(self, vocab: Iterable[str] | None = None):
        self.itos = list(vocab) if vocab is not None else []
        if len(set(self.itos)) != len(self.itos):
            raise ValueError("Vocabulary contains duplicate characters.")
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def train(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Cannot train tokenizer on empty text.")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(
                "Text contains characters outside the vocabulary: "
                + repr("".join(unknown))
                + ". Rebuild the tokenizer with the full corpus."
            )
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: Iterable[int]) -> str:
        chars = []
        for idx in ids:
            if not 0 <= int(idx) < self.vocab_size:
                raise ValueError(f"Token id out of range: {idx}")
            chars.append(self.itos[int(idx)])
        return "".join(chars)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"type": "char", "vocab": self.itos}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "char":
            raise ValueError("Unsupported tokenizer format.")
        return cls(payload["vocab"])
