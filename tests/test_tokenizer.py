"""BPE tokenizer tests — pure Python, no torch needed."""

from pathlib import Path

from nanogpt.tokenizer import BPETokenizer

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample.txt"


def trained(vocab=512):
    tok = BPETokenizer()
    tok.train(SAMPLE.read_text(encoding="utf-8"), vocab_size=vocab)
    return tok


def test_roundtrip():
    text = SAMPLE.read_text(encoding="utf-8")
    tok = trained()
    assert tok.decode(tok.encode(text)) == text
    # Unseen text, including unicode, must roundtrip too (byte-level BPE).
    weird = "héllo 🌍 — naïve café, 12345!"
    assert tok.decode(tok.encode(weird)) == weird


def test_compresses():
    text = SAMPLE.read_text(encoding="utf-8")
    tok = trained()
    assert len(tok.encode(text)) < len(text.encode("utf-8"))


def test_save_load(tmp_path):
    tok = trained(vocab=400)
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode("The little train") == tok.encode("The little train")
