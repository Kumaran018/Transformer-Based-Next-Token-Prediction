"""Configuration dataclasses for the Transformer model and training pipeline."""

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass
class ModelConfig:
    """Hyperparameters defining the decoder-only Transformer architecture."""

    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    bias: bool = False
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.block_size <= 0 or self.n_layer <= 0 or self.vocab_size <= 0:
            raise ValueError("vocab_size, block_size, and n_layer must be positive")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainConfig:
    """Hyperparameters and paths for training and evaluation."""

    data_path: str = "data/corpus.txt"
    checkpoint_dir: str = "checkpoints"
    output_dir: str = "outputs"
    tokenizer_type: Literal["bpe", "char"] = "bpe"
    bpe_vocab_size: int = 512
    val_split: float = 0.1
    batch_size: int = 32
    max_iters: int = 500
    eval_interval: int = 50
    eval_iters: int = 20
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 50
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)


PRESET_CONFIGS: dict[str, tuple[ModelConfig, TrainConfig]] = {
    "tiny": (
        ModelConfig(
            vocab_size=512,
            block_size=96,
            n_layer=4,
            n_head=4,
            n_embd=128,
            dropout=0.1,
        ),
        TrainConfig(
            bpe_vocab_size=512,
            batch_size=32,
            max_iters=450,
            eval_interval=50,
            learning_rate=1.5e-3,
        ),
    ),
    "small": (
        ModelConfig(
            vocab_size=1024,
            block_size=128,
            n_layer=6,
            n_head=6,
            n_embd=192,
            dropout=0.1,
        ),
        TrainConfig(
            bpe_vocab_size=1024,
            batch_size=32,
            max_iters=1000,
            eval_interval=100,
            learning_rate=8e-4,
        ),
    ),
}
