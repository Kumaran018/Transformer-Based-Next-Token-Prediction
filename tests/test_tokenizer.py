"""Unit tests for character-level and BPE tokenizers."""

from pathlib import Path

from src.tokenizer import BPETokenizer, CharTokenizer, load_tokenizer


def test_char_tokenizer_roundtrip_and_persistence(tmp_path: Path) -> None:
    corpus = "hello transformer world!"
    tok = CharTokenizer.train(corpus)

    ids = tok.encode("hello world")
    assert tok.decode(ids) == "hello world"

    # Unseen character maps cleanly to <unk>
    unk_ids = tok.encode("hello?")
    assert tok.itos[unk_ids[-1]] == CharTokenizer.UNK_TOKEN

    save_path = tmp_path / "char_tok.json"
    tok.save(save_path)
    loaded = load_tokenizer(save_path)
    assert isinstance(loaded, CharTokenizer)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode("transformer") == tok.encode("transformer")


def test_bpe_tokenizer_compression_roundtrip_and_persistence(tmp_path: Path) -> None:
    corpus = (
        "next token prediction in a transformer model. " * 25
        + "attention mechanisms predict the next token. " * 25
    )
    tok = BPETokenizer.train(corpus, vocab_size=320)
    assert tok.vocab_size <= 320
    assert tok.vocab_size > 256

    sample = "next token prediction with transformer attention!"
    ids = tok.encode(sample)
    assert len(ids) < len(sample.encode("utf-8"))
    assert tok.decode(ids) == sample

    # Unicode / unseen characters still encode and decode losslessly via byte fallback
    unicode_sample = "Transformer -> next token 🚀"
    assert tok.decode(tok.encode(unicode_sample)) == unicode_sample

    save_path = tmp_path / "bpe_tok.json"
    tok.save(save_path)
    loaded = load_tokenizer(save_path)
    assert isinstance(loaded, BPETokenizer)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(sample) == ids
