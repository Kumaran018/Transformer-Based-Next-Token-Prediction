"""Matplotlib visualization helpers for loss curves, token probabilities, and attention maps."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.tokenizer import format_token_for_display


def _save_figure(fig: Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_loss_curves(
    history: dict[str, list[float]], output_path: str | Path
) -> Path:
    """Plot training/validation cross-entropy loss and perplexity across steps."""
    steps = history.get("steps", [])
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    train_ppl = history.get("train_perplexity", [])
    val_ppl = history.get("val_perplexity", [])

    fig = Figure(figsize=(11, 4.5))
    ax1, ax2 = fig.subplots(1, 2)

    ax1.plot(steps, train_loss, label="Train Loss", marker="o", markersize=3)
    ax1.plot(steps, val_loss, label="Validation Loss", marker="s", markersize=3)
    ax1.set_title("Next-Token Cross-Entropy Loss")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(steps, train_ppl, label="Train Perplexity", marker="o", markersize=3)
    ax2.plot(steps, val_ppl, label="Validation Perplexity", marker="s", markersize=3)
    ax2.set_title("Model Perplexity (exp(Loss))")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Perplexity")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_next_token_probabilities(
    prompt: str,
    candidates: Sequence[tuple[str, float]],
    output_path: str | Path,
) -> Path:
    """Plot horizontal bar chart of the top-k candidate next tokens and probabilities."""
    labels = [format_token_for_display(tok) for tok, _ in candidates][::-1]
    probs = [prob * 100.0 for _, prob in candidates][::-1]

    fig = Figure(figsize=(8, 4.5))
    ax = fig.subplots()
    bars = ax.barh(labels, probs, color="#2563eb", alpha=0.88)
    ax.set_xlabel("Predicted Probability (%)")
    ax.set_title(f"Top-{len(candidates)} Next Token Predictions\nPrompt: {prompt!r}")
    ax.set_xlim(0, max(probs) * 1.22 if probs else 100.0)
    ax.grid(axis="x", alpha=0.3)

    for bar, pct in zip(bars, probs):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.1f}%",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_attention_heatmap(
    tokens: Sequence[str],
    attention_matrix,
    layer_idx: int,
    head_idx: int,
    output_path: str | Path,
) -> Path:
    """Plot a causal self-attention weight matrix for a single layer and attention head."""
    display_tokens = [format_token_for_display(t) for t in tokens]
    fig = Figure(figsize=(7, 6))
    ax = fig.subplots()

    im = ax.imshow(attention_matrix, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(display_tokens)))
    ax.set_yticks(range(len(display_tokens)))
    ax.set_xticklabels(display_tokens, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(display_tokens, fontsize=8)
    ax.set_xlabel("Key Position (Attended-To Token)")
    ax.set_ylabel("Query Position (Current Token)")
    ax.set_title(f"Causal Self-Attention Weights (Layer {layer_idx}, Head {head_idx})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return _save_figure(fig, output_path)
