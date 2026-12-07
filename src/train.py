"""Training and evaluation pipeline for the GPT-style next-token predictor."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from src.config import PRESET_CONFIGS, ModelConfig, TrainConfig
from src.dataset import get_batch, train_val_split
from src.model import GPTLanguageModel
from src.tokenizer import BaseTokenizer, BPETokenizer, CharTokenizer
from src.visualize import plot_loss_curves


def resolve_device(device: str = "auto") -> torch.device:
    """Select CUDA if requested/available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    """Set deterministic random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, train_cfg: TrainConfig) -> float:
    """Compute learning rate with linear warmup followed by cosine decay."""
    if step < train_cfg.warmup_iters:
        return train_cfg.learning_rate * float(step + 1) / float(
            max(1, train_cfg.warmup_iters)
        )
    if step >= train_cfg.max_iters:
        return train_cfg.min_lr
    decay_steps = max(1, train_cfg.max_iters - train_cfg.warmup_iters)
    progress = float(step - train_cfg.warmup_iters) / float(decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return train_cfg.min_lr + coeff * (train_cfg.learning_rate - train_cfg.min_lr)


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate average cross-entropy loss on train and validation splits."""
    model.eval()
    results: dict[str, float] = {}
    for split_name, split_tensor in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split_tensor, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        results[split_name] = float(losses.mean().item())
    model.train()
    return results


def build_tokenizer(text: str, train_cfg: TrainConfig) -> BaseTokenizer:
    """Train either a BPE or character-level tokenizer on the input corpus."""
    if train_cfg.tokenizer_type == "bpe":
        return BPETokenizer.train(text, vocab_size=train_cfg.bpe_vocab_size)
    if train_cfg.tokenizer_type == "char":
        return CharTokenizer.train(text)
    raise ValueError(f"Unknown tokenizer_type: {train_cfg.tokenizer_type!r}")


def train_model(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    verbose: bool = True,
) -> dict:
    """Run full training, checkpoint saving, and metric/plot generation."""
    set_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)

    corpus_path = Path(train_cfg.data_path)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Training corpus not found: {corpus_path}")

    text = corpus_path.read_text(encoding="utf-8")
    tokenizer = build_tokenizer(text, train_cfg)

    model_cfg.vocab_size = tokenizer.vocab_size
    token_ids = tokenizer.encode(text)
    train_data, val_data = train_val_split(token_ids, val_fraction=train_cfg.val_split)

    # Ensure block_size never exceeds available validation sequence length
    max_safe_block = min(len(train_data) - 1, len(val_data) - 1)
    if max_safe_block <= 0:
        raise ValueError("Corpus is too small for the requested validation split.")
    if model_cfg.block_size > max_safe_block:
        model_cfg.block_size = max_safe_block

    model = GPTLanguageModel(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )

    if verbose:
        print(
            f"Device: {device} | Tokenizer: {tokenizer.tokenizer_type} "
            f"(vocab={tokenizer.vocab_size}) | Tokens: {len(token_ids)} "
            f"(train={len(train_data)}, val={len(val_data)})"
        )
        print(
            f"Model parameters: {model.count_parameters():,} | "
            f"Layers: {model_cfg.n_layer}, Heads: {model_cfg.n_head}, "
            f"Embd: {model_cfg.n_embd}, Block size: {model_cfg.block_size}"
        )

    history: dict[str, list[float]] = {
        "steps": [],
        "train_loss": [],
        "val_loss": [],
        "train_perplexity": [],
        "val_perplexity": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")
    best_state_dict = None

    for step in range(train_cfg.max_iters + 1):
        lr = get_lr(step, train_cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_iters:
            losses = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                block_size=model_cfg.block_size,
                batch_size=train_cfg.batch_size,
                eval_iters=train_cfg.eval_iters,
                device=device,
            )
            train_ppl = math.exp(min(losses["train"], 20.0))
            val_ppl = math.exp(min(losses["val"], 20.0))
            history["steps"].append(step)
            history["train_loss"].append(round(losses["train"], 4))
            history["val_loss"].append(round(losses["val"], 4))
            history["train_perplexity"].append(round(train_ppl, 2))
            history["val_perplexity"].append(round(val_ppl, 2))
            history["learning_rate"].append(round(lr, 6))

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

            if verbose:
                print(
                    f"Step {step:4d}/{train_cfg.max_iters} | "
                    f"train loss {losses['train']:.4f} (ppl {train_ppl:.2f}) | "
                    f"val loss {losses['val']:.4f} (ppl {val_ppl:.2f}) | lr {lr:.6f}"
                )

        if step == train_cfg.max_iters:
            break

        xb, yb = get_batch(
            train_data, model_cfg.block_size, train_cfg.batch_size, device
        )
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        loss.backward()
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    ckpt_dir = Path(train_cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = ckpt_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    checkpoint_path = ckpt_dir / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg.to_dict(),
            "train_config": train_cfg.to_dict(),
            "history": history,
            "best_val_loss": best_val_loss,
        },
        checkpoint_path,
    )

    metrics_path = out_dir / "metrics.json"
    metrics_payload = {
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "best_val_loss": round(best_val_loss, 4),
        "best_val_perplexity": round(math.exp(min(best_val_loss, 20.0)), 2),
        "vocab_size": tokenizer.vocab_size,
        "parameter_count": model.count_parameters(),
        "history": history,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    loss_plot_path = plot_loss_curves(history, out_dir / "loss_curve.png")

    if verbose:
        print(f"Saved checkpoint -> {checkpoint_path}")
        print(f"Saved tokenizer  -> {tokenizer_path}")
        print(f"Saved loss curve -> {loss_plot_path}")

    return {
        "checkpoint_path": str(checkpoint_path),
        "tokenizer_path": str(tokenizer_path),
        "metrics_path": str(metrics_path),
        "loss_plot_path": str(loss_plot_path),
        "best_val_loss": best_val_loss,
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a from-scratch GPT-style Transformer for next-token prediction."
    )
    parser.add_argument(
        "--preset",
        choices=list(PRESET_CONFIGS.keys()),
        default="tiny",
        help="Model/training size preset (default: tiny).",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["bpe", "char"],
        default=None,
        help="Tokenizer type to train (default: preset value, bpe).",
    )
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_model_cfg, base_train_cfg = PRESET_CONFIGS[args.preset]
    model_cfg = ModelConfig(**base_model_cfg.to_dict())
    train_cfg = TrainConfig(**base_train_cfg.to_dict())

    if args.tokenizer is not None:
        train_cfg.tokenizer_type = args.tokenizer
    if args.data_path is not None:
        train_cfg.data_path = args.data_path
    if args.max_iters is not None:
        train_cfg.max_iters = args.max_iters
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.vocab_size is not None:
        train_cfg.bpe_vocab_size = args.vocab_size
    if args.block_size is not None:
        model_cfg.block_size = args.block_size
    if args.lr is not None:
        train_cfg.learning_rate = args.lr
    if args.checkpoint_dir is not None:
        train_cfg.checkpoint_dir = args.checkpoint_dir
    if args.output_dir is not None:
        train_cfg.output_dir = args.output_dir
    if args.device is not None:
        train_cfg.device = args.device

    train_model(model_cfg, train_cfg, verbose=True)


if __name__ == "__main__":
    main()
