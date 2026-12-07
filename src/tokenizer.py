"""Character-level and Byte-Pair Encoding (BPE) tokenizers."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path

PRETOKENIZE_PATTERN = re.compile(
    r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+"
)


def format_token_for_display(token_text: str) -> str:
    """Format whitespace or control characters so tokens are readable in plots and UIs."""
    return (
        token_text.replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace(" ", "·")
    )


class BaseTokenizer(ABC):
    """Common interface for text tokenizers."""

    tokenizer_type: str = "base"

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return total number of tokens in the vocabulary."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Convert a text string into a sequence of integer token IDs."""

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        """Convert a sequence of integer token IDs back into text."""

    @abstractmethod
    def token_to_str(self, token_id: int) -> str:
        """Return a human-readable string for a single token ID."""

    @abstractmethod
    def to_dict(self) -> dict:
        """Serialize tokenizer state into a JSON-compatible dictionary."""

    def save(self, path: str | Path) -> None:
        """Save tokenizer state to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class CharTokenizer(BaseTokenizer):
    """Character-level tokenizer with an <unk> fallback token at index 0."""

    tokenizer_type = "char"
    UNK_TOKEN = "<unk>"

    def __init__(self, chars: list[str]) -> None:
        unique_chars = [c for c in chars if c != self.UNK_TOKEN]
        self.itos: list[str] = [self.UNK_TOKEN] + unique_chars
        self.stoi: dict[str, int] = {ch: idx for idx, ch in enumerate(self.itos)}

    @classmethod
    def train(cls, text: str) -> CharTokenizer:
        """Build character vocabulary from a training corpus."""
        chars = sorted(set(text))
        return cls(chars=chars)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        unk_id = self.stoi[self.UNK_TOKEN]
        return [self.stoi.get(ch, unk_id) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(
            self.itos[i] if 0 <= i < len(self.itos) else self.UNK_TOKEN for i in ids
        )

    def token_to_str(self, token_id: int) -> str:
        if 0 <= token_id < len(self.itos):
            return self.itos[token_id]
        return self.UNK_TOKEN

    def to_dict(self) -> dict:
        return {
            "tokenizer_type": self.tokenizer_type,
            "chars": self.itos[1:],
        }

    @classmethod
    def from_dict(cls, data: dict) -> CharTokenizer:
        return cls(chars=data["chars"])


class BPETokenizer(BaseTokenizer):
    """Byte-level Byte Pair Encoding (BPE) tokenizer built from scratch."""

    tokenizer_type = "bpe"

    def __init__(
        self, merges: dict[tuple[int, int], int] | None = None
    ) -> None:
        self.merges: dict[tuple[int, int], int] = merges or {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (left, right), merged_id in sorted(
            self.merges.items(), key=lambda item: item[1]
        ):
            self.vocab[merged_id] = self.vocab[left] + self.vocab[right]

    @staticmethod
    def _merge_pair(
        ids: list[int], pair: tuple[int, int], new_id: int
    ) -> list[int]:
        merged: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> BPETokenizer:
        """Learn BPE merge rules from text up to the requested vocab_size (>= 256)."""
        if vocab_size < 256:
            raise ValueError("BPE vocab_size must be at least 256 for raw bytes.")

        chunks = PRETOKENIZE_PATTERN.findall(text)
        chunk_counts: Counter[tuple[int, ...]] = Counter(
            tuple(chunk.encode("utf-8")) for chunk in chunks
        )
        word_seqs: list[tuple[list[int], int]] = [
            (list(seq), count) for seq, count in chunk_counts.items()
        ]

        merges: dict[tuple[int, int], int] = {}
        num_merges = vocab_size - 256

        for step in range(num_merges):
            pair_stats: Counter[tuple[int, int]] = Counter()
            for seq, count in word_seqs:
                for i in range(len(seq) - 1):
                    pair_stats[(seq[i], seq[i + 1])] += count

            if not pair_stats:
                break

            best_pair, best_freq = pair_stats.most_common(1)[0]
            if best_freq < 2:
                break

            new_id = 256 + step
            merges[best_pair] = new_id
            word_seqs = [
                (cls._merge_pair(seq, best_pair, new_id), count)
                for seq, count in word_seqs
            ]

        return cls(merges=merges)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank = float("inf")
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = self._merge_pair(ids, best_pair, int(best_rank))
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for chunk in PRETOKENIZE_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab.get(i, b"") for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def token_to_str(self, token_id: int) -> str:
        raw = self.vocab.get(token_id, b"")
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        serialized_merges = [
            [left, right, merged_id]
            for (left, right), merged_id in sorted(
                self.merges.items(), key=lambda item: item[1]
            )
        ]
        return {
            "tokenizer_type": self.tokenizer_type,
            "merges": serialized_merges,
        }

    @classmethod
    def from_dict(cls, data: dict) -> BPETokenizer:
        merges = {
            (int(left), int(right)): int(merged_id)
            for left, right, merged_id in data["merges"]
        }
        return cls(merges=merges)


def load_tokenizer(path: str | Path) -> BaseTokenizer:
    """Load either a CharTokenizer or BPETokenizer from a saved JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tok_type = data.get("tokenizer_type")
    if tok_type == "char":
        return CharTokenizer.from_dict(data)
    if tok_type == "bpe":
        return BPETokenizer.from_dict(data)
    raise ValueError(f"Unsupported tokenizer_type: {tok_type!r}")
