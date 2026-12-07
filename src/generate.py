"""Inference, next-token probability inspection, and interactive CLI generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.config import ModelConfig
from src.model import GPTLanguageModel
from src.tokenizer import BaseTokenizer, format_token_for_display, load_tokenizer
from src.train import resolve_device
from src.visualize import plot_attention_heatmap, plot_next_token_probabilities


def load_checkpoint(
    checkpoint_dir: str | Path = "checkpoints",
    device: str = "auto",
) -> tuple[GPTLanguageModel, BaseTokenizer, dict, torch.device]:
    """Load a trained GPTLanguageModel and its tokenizer from checkpoint_dir."""
    ckpt_path = Path(checkpoint_dir) / "model.pt"
    tok_path = Path(checkpoint_dir) / "tokenizer.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {ckpt_path}. Run `python -m src.train` first."
        )
    if not tok_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {tok_path}. Run `python -m src.train` first."
        )

    torch_device = resolve_device(device)
    checkpoint = torch.load(ckpt_path, map_location=torch_device, weights_only=True)
    model_cfg = ModelConfig(**checkpoint["model_config"])
    model = GPTLanguageModel(model_cfg).to(torch_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = load_tokenizer(tok_path)
    return model, tokenizer, checkpoint, torch_device


def predict_next_tokens(
    model: GPTLanguageModel,
    tokenizer: BaseTokenizer,
    prompt: str,
    device: torch.device,
    top_k: int = 8,
    temperature: float = 1.0,
) -> list[dict]:
    """Return top-k next-token candidates and probabilities for a text prompt."""
    encoded = tokenizer.encode(prompt)
    if not encoded:
        raise ValueError("Prompt must encode to at least one token.")
    idx = torch.tensor([encoded], dtype=torch.long, device=device)
    top_ids, top_probs = model.predict_next_token(
        idx, top_k=top_k, temperature=temperature
    )
    results = []
    for tok_id, prob in zip(top_ids, top_probs):
        token_str = tokenizer.token_to_str(tok_id)
        results.append(
            {
                "token_id": tok_id,
                "token": token_str,
                "display_token": format_token_for_display(token_str),
                "probability": prob,
            }
        )
    return results


def generate_text(
    model: GPTLanguageModel,
    tokenizer: BaseTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 50,
    temperature: float = 0.8,
    top_k: int | None = 20,
    top_p: float | None = 0.95,
    greedy: bool = False,
) -> dict:
    """Generate continuation tokens from a prompt and return full and new text."""
    encoded = tokenizer.encode(prompt)
    if not encoded:
        raise ValueError("Prompt must encode to at least one token.")
    idx = torch.tensor([encoded], dtype=torch.long, device=device)
    output_ids = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
    )[0].tolist()

    prompt_len = len(encoded)
    continuation_ids = output_ids[prompt_len:]
    return {
        "prompt": prompt,
        "full_text": tokenizer.decode(output_ids),
        "continuation": tokenizer.decode(continuation_ids),
        "prompt_tokens": encoded,
        "generated_tokens": continuation_ids,
    }


def save_prompt_visualizations(
    model: GPTLanguageModel,
    tokenizer: BaseTokenizer,
    prompt: str,
    device: torch.device,
    output_dir: str | Path = "outputs",
    top_k: int = 8,
    temperature: float = 1.0,
    layer_idx: int = 0,
    head_idx: int = 0,
) -> tuple[Path, Path]:
    """Generate and save next-token probability chart and attention heatmap for a prompt."""
    out_dir = Path(output_dir)
    candidates = predict_next_tokens(
        model, tokenizer, prompt, device, top_k=top_k, temperature=temperature
    )
    prob_path = plot_next_token_probabilities(
        prompt=prompt,
        candidates=[(c["token"], c["probability"]) for c in candidates],
        output_path=out_dir / "next_token_probs.png",
    )

    encoded = tokenizer.encode(prompt)[-model.config.block_size :]
    idx = torch.tensor([encoded], dtype=torch.long, device=device)
    _, attentions = model.inspect_attentions(idx)
    safe_layer = min(layer_idx, len(attentions) - 1)
    safe_head = min(head_idx, attentions[safe_layer].size(1) - 1)
    attn_matrix = attentions[safe_layer][0, safe_head].detach().cpu().numpy()
    token_labels = [tokenizer.token_to_str(tid) for tid in encoded]

    attn_path = plot_attention_heatmap(
        tokens=token_labels,
        attention_matrix=attn_matrix,
        layer_idx=safe_layer,
        head_idx=safe_head,
        output_path=out_dir / "attention_heatmap.png",
    )
    return prob_path, attn_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run next-token prediction and text generation with a trained Transformer."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="The transformer uses self-attention to",
        help="Input prompt text.",
    )
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--max-tokens", type=int, default=45)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--show-top", type=int, default=8)
    parser.add_argument("--plot", action="store_true", help="Save PNG charts to outputs/")
    parser.add_argument("--interactive", action="store_true", help="Run interactive REPL.")
    return parser.parse_args()


def _run_once(
    model: GPTLanguageModel,
    tokenizer: BaseTokenizer,
    device: torch.device,
    prompt: str,
    args: argparse.Namespace,
) -> None:
    candidates = predict_next_tokens(
        model,
        tokenizer,
        prompt,
        device,
        top_k=args.show_top,
        temperature=args.temperature,
    )
    print(f"\nPrompt: {prompt!r}")
    print(f"Top-{args.show_top} next-token candidates:")
    for rank, cand in enumerate(candidates, start=1):
        print(
            f"  {rank:2d}. {cand['display_token']!r:16s}  "
            f"prob={cand['probability'] * 100:6.2f}%  (id={cand['token_id']})"
        )

    gen = generate_text(
        model,
        tokenizer,
        prompt,
        device,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        greedy=args.greedy,
    )
    print("\nGenerated continuation:")
    print(gen["full_text"])

    if args.plot:
        prob_path, attn_path = save_prompt_visualizations(
            model,
            tokenizer,
            prompt,
            device,
            top_k=args.show_top,
            temperature=args.temperature,
        )
        print(f"\nSaved probability chart -> {prob_path}")
        print(f"Saved attention heatmap -> {attn_path}")


def main() -> None:
    args = parse_args()
    model, tokenizer, _, device = load_checkpoint(args.checkpoint_dir)

    if args.interactive:
        print("Interactive Next-Token Prediction (type 'quit' or 'exit' to stop)")
        while True:
            try:
                prompt = input("\nPrompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt or prompt.lower() in {"quit", "exit"}:
                break
            _run_once(model, tokenizer, device, prompt, args)
    else:
        _run_once(model, tokenizer, device, args.prompt, args)


if __name__ == "__main__":
    main()
