"""Unit tests for the GPTLanguageModel architecture and causal invariants."""

import torch

from src.config import ModelConfig
from src.model import GPTLanguageModel


def _tiny_model() -> GPTLanguageModel:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
    )
    model = GPTLanguageModel(cfg)
    model.eval()
    return model


def test_forward_shapes_and_loss() -> None:
    model = _tiny_model()
    x = torch.randint(0, 64, (3, 10))
    y = torch.randint(0, 64, (3, 10))
    logits, loss = model(x, y)

    assert logits.shape == (3, 10, 64)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_causal_mask_blocks_future_information() -> None:
    """Changing future tokens must NOT alter logits at earlier positions."""
    model = _tiny_model()
    x1 = torch.tensor([[1, 5, 9, 12, 20, 33, 41, 7]])
    x2 = x1.clone()
    x2[0, 5:] = torch.tensor([60, 61, 62])

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # Positions 0..4 precede index 5 and must be identical
    assert torch.allclose(logits1[:, :5, :], logits2[:, :5, :], atol=1e-5)
    # Position 5 itself was changed, so logits at >=5 should differ
    assert not torch.allclose(logits1[:, 5:, :], logits2[:, 5:, :], atol=1e-5)


def test_attention_weights_are_lower_triangular_and_normalized() -> None:
    model = _tiny_model()
    x = torch.randint(0, 64, (1, 8))
    _, attentions = model.inspect_attentions(x)

    assert len(attentions) == 2
    for attn in attentions:
        assert attn.shape == (1, 4, 8, 8)
        upper = torch.triu(attn[0, 0], diagonal=1)
        assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-6)
        row_sums = attn.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_generation_and_next_token_probabilities() -> None:
    model = _tiny_model()
    prompt = torch.randint(0, 64, (1, 20))  # longer than block_size=16 to test cropping

    top_ids, top_probs = model.predict_next_token(prompt, top_k=5, temperature=1.0)
    assert len(top_ids) == 5
    assert len(top_probs) == 5
    assert top_probs == sorted(top_probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in top_probs)

    generated = model.generate(
        prompt, max_new_tokens=6, temperature=0.8, top_k=10, top_p=0.9
    )
    assert generated.shape == (1, 26)

    greedy_out = model.generate(prompt, max_new_tokens=4, greedy=True)
    assert greedy_out.shape == (1, 24)
