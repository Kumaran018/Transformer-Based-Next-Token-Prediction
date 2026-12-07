"""Integration tests for dataset shifting, training, checkpointing, and web API."""

from pathlib import Path

from fastapi.testclient import TestClient

import src.app as web_app
from src.config import ModelConfig, TrainConfig
from src.dataset import NextTokenDataset
from src.generate import generate_text, load_checkpoint, predict_next_tokens
from src.train import train_model


def test_next_token_dataset_shift() -> None:
    ds = NextTokenDataset(list(range(20)), block_size=5)
    assert len(ds) == 15
    x, y = ds[0]
    assert x.tolist() == [0, 1, 2, 3, 4]
    assert y.tolist() == [1, 2, 3, 4, 5]


def test_end_to_end_training_inference_and_api(tmp_path: Path) -> None:
    corpus_path = tmp_path / "mini_corpus.txt"
    corpus_path.write_text(
        (
            "Transformer models predict the next token from previous context. "
            "Self-attention connects tokens across the context window. "
        )
        * 30,
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "outputs"

    model_cfg = ModelConfig(
        vocab_size=300,
        block_size=24,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    train_cfg = TrainConfig(
        data_path=str(corpus_path),
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        tokenizer_type="bpe",
        bpe_vocab_size=300,
        batch_size=8,
        max_iters=30,
        eval_interval=15,
        eval_iters=3,
        warmup_iters=5,
        learning_rate=3e-3,
        device="cpu",
    )

    result = train_model(model_cfg, train_cfg, verbose=False)
    assert Path(result["checkpoint_path"]).exists()
    assert Path(result["tokenizer_path"]).exists()
    assert Path(result["metrics_path"]).exists()
    assert Path(result["loss_plot_path"]).exists()

    # Loss should drop from initial random state
    train_losses = result["history"]["train_loss"]
    assert train_losses[-1] < train_losses[0]

    model, tokenizer, ckpt, device = load_checkpoint(ckpt_dir, device="cpu")
    preds = predict_next_tokens(
        model, tokenizer, "Transformer models predict", device, top_k=5
    )
    assert len(preds) == 5
    assert abs(sum(p["probability"] for p in preds) - 1.0) < 1.0

    gen = generate_text(
        model,
        tokenizer,
        "Transformer models",
        device,
        max_new_tokens=10,
        greedy=True,
    )
    assert len(gen["generated_tokens"]) == 10
    assert gen["full_text"].startswith("Transformer models")

    # Verify FastAPI endpoints against this temporary checkpoint
    web_app._STATE.clear()
    web_app._STATE.update(
        {
            "model": model,
            "tokenizer": tokenizer,
            "checkpoint": ckpt,
            "device": device,
        }
    )
    client = TestClient(web_app.app)
    assert client.get("/").status_code == 200
    info_res = client.get("/api/info")
    assert info_res.status_code == 200
    assert info_res.json()["parameter_count"] > 0

    pred_res = client.post(
        "/api/predict",
        json={"prompt": "Transformer models", "top_k": 5, "temperature": 1.0},
    )
    assert pred_res.status_code == 200
    assert len(pred_res.json()["candidates"]) == 5

    gen_res = client.post(
        "/api/generate",
        json={"prompt": "Transformer models", "max_new_tokens": 8},
    )
    assert gen_res.status_code == 200
    assert len(gen_res.json()["generated_tokens"]) == 8
    web_app._STATE.clear()
