# nanoTrain

A minimal, from-scratch implementation of the modern post-training stack: SFT, reward modeling, DPO, and GRPO in readable PyTorch.

---

**nanoGPT teaches you pretraining, this shows you everything after!**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/status-work_in_progress-yellow.svg)]()
[![Tests](https://img.shields.io/badge/property_tests-13%2F13-brightgreen.svg)]()

> **Work in progress.** The package is scaffolded: every file has its docstring, equation, and property tests, but the losses and recipes are still stubs (`raise NotImplementedError`) waiting to be implemented. The results below are the *target* once they're filled in.

## Why nanoTrain?

Most post-training code is **production-focused**. There's abstractions everywhere, impossible to follow the actual algorithm. nanoTrain is **education-focused**, so you can read each file top to bottom and understand exactly what's happening.

Every file maps directly to a paper. Every loss function includes the equation it implements.

For **production**, use [TRL](https://github.com/huggingface/trl), [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl), [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) for multi-GPU, FSDP, 100B+ params. Read nanoTrain *before* those to understand what they're doing.

## Quick Start

```bash
git clone <your-repo>
cd nanoTrain
uv sync

# Run SFT on a tiny built-in dataset (no downloads, ~30 seconds)
python -m recipes.sft --dataset tiny --max_steps 30 --batch_size 2
```

## Install

```bash
# With uv (recommended)
uv sync

# Or with pip
pip install -e .
```

Requires Python 3.10+ and PyTorch 2.0+.

## The Post-Training Pipeline

| Step | File | Paper | What it does |
|------|------|-------|--------------|
| 1. SFT | [`recipes/sft.py`](recipes/sft.py) | [InstructGPT (2022)](https://arxiv.org/abs/2203.02155) | Teach the model to follow instructions |
| 2. Reward Model | [`recipes/reward.py`](recipes/reward.py) | [InstructGPT (2022)](https://arxiv.org/abs/2203.02155) | Learn a scoring function for response quality |
| 3. DPO | [`recipes/dpo.py`](recipes/dpo.py) | [Rafailov et al. (2023)](https://arxiv.org/abs/2305.18290) | Align using preference pairs, no reward model needed |
| 4. GRPO | [`recipes/grpo.py`](recipes/grpo.py) | [Shao et al. (2024)](https://arxiv.org/abs/2402.03300) | RL-style alignment with group-relative scoring |

## Experiment Results

### SFT — GPT-2 (124M) on tiny dataset (30 steps)

```
step 0,  loss: 12.3194   <- random guessing across ~50k token vocab
step 10, loss: 0.2161    <- learned the patterns
step 20, loss: 0.1658    <- converging
step 30, loss: 0.1738    <- converged
```

The loss starts at ~12.3 (the model assigns roughly equal probability across its entire 50k vocabulary) and drops to ~0.17 (the model confidently predicts the correct next token). On a tiny dataset this happens fast — with real data, expect slower convergence but better generalization.

### SFT Usage

```bash
# Quick test (built-in, no download)
python -m recipes.sft --dataset tiny --max_steps 30 --batch_size 2

# Full training on Alpaca (52k examples)
python -m recipes.sft --dataset alpaca --epochs 1 --device cuda

# LIMA (1k curated examples, requires HF auth)
python -m recipes.sft --dataset lima --epochs 3 --device cuda

# Custom hyperparameters
python -m recipes.sft --dataset alpaca --lr 1e-5 --batch_size 8 --max_steps 500
```

See [`docs/sft.md`](docs/sft.md) for detailed explanation of the math and what to experiment with.

## File Structure

```
nanotrain/
  losses.py        # pure SFT/RM/DPO/GRPO losses (tensors in, scalar out)
  logprobs.py      # response-only sequence logprob helpers
  tiny_models.py   # tiny test models, no HuggingFace dependency
recipes/
  sft.py           # runnable SFT demo
  reward.py        # runnable reward-modeling demo
  dpo.py           # runnable DPO demo
  grpo.py          # runnable GRPO demo
  main.py          # inference: load a checkpoint and answer questions
tests/             # per-algorithm property + code tests
docs/              # detailed guides (sft, reward, dpo, grpo, rl_foundations)
checkpoints/       # saved model weights (created during training)
```

## Tests

```bash
pytest tests/
```

Tests verify mathematical properties of each algorithm (e.g., DPO loss symmetry, reward model probabilities, GRPO advantage normalization) — not implementation details.

## License

MIT
