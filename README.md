# NEXUS-AI

NEXUS-AI is an independently implemented, small autoregressive language model project.
It does **not** call external AI APIs or load pretrained model weights.

## Current milestone

- Character-level tokenizer (build vocabulary from the training corpus)
- Decoder-only Transformer (causal self-attention)
- Next-token prediction training
- Checkpoint save/load and text generation
- CPU-compatible; CUDA is used automatically when available

> A small model trained on a tiny corpus is a learning prototype, not a ChatGPT-level assistant.
> Reaching that level requires vastly more data, compute, evaluation, and safety work.

## Quick start

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
python -m training.train --config configs/model.yaml
python -m training.generate --checkpoint checkpoints/latest.pt --prompt "NEXUS"
```

If running in Kaggle or Colab, upload/clone this repository, install requirements if needed,
and run the same commands in a notebook cell (prefix with `!`).

## Project layout

```text
NEXUS-AI/
├── configs/model.yaml
├── data/tiny_corpus.txt
├── tokenizer/tokenizer.py
├── model/transformer.py
├── training/dataset.py
├── training/train.py
├── training/generate.py
├── evaluation/evaluate.py
├── requirements.txt
└── .gitignore
```

## Training data

`data/tiny_corpus.txt` is only a tiny smoke-test corpus. Replace it with text you have the
right to use. Keep private or licensed data out of a public repository. For larger datasets,
store the data outside Git and configure `data_path` in `configs/model.yaml`.

## Reproducibility

The training script saves:
- `checkpoints/latest.pt`
- `checkpoints/tokenizer.json`

Save checkpoints to persistent storage (for example, a Kaggle output dataset or Google Drive)
because notebook runtimes can be temporary.

## GitHub

Create a private repository named `NEXUS-AI`, then upload these files or push them with Git.
Never commit passwords, API keys, private datasets, or large checkpoints.
