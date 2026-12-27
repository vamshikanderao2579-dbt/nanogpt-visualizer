"""
tokenizer.py — Byte Pair Encoding tokenizer, from scratch. No libraries.

WHY THIS EXISTS
---------------
A neural net cannot read text. It reads integers. A tokenizer is the
dictionary that maps text <-> integers, and its design quietly decides
a lot: how long sequences are, what the model can spell, which languages
it handles well. Frontier labs treat tokenizer + data pipeline as core IP.
This file is the whole algorithm in ~120 lines.

THE ALGORITHM (this is genuinely all of BPE)
--------------------------------------------
1. Start with the 256 possible bytes as your vocabulary.
   (Working at byte level means ANY text encodes — no unknown tokens, ever.)
2. Count every adjacent pair of tokens in your training text.
3. Merge the most frequent pair into a brand-new token. Record the merge.
4. Repeat until vocabulary reaches the size you asked for.

Encoding new text = start from bytes, replay the merges in the order
they were learned. Decoding = look up each token's bytes, join, decode UTF-8.

That is it. GPT-4's tokenizer is this, trained on more data with a
vocab of ~100k. You will train one with vocab ~512 on a tiny file.

RUN IT
------
    python -m nanogpt.tokenizer                  # trains on data/sample.txt
    python -m nanogpt.tokenizer --vocab 1000     # bigger vocab, longer tokens
"""

import argparse
import json
from collections import Counter
from pathlib import Path


class BPETokenizer:
    def __init__(self):
        # token id -> raw bytes it stands for. Ids 0..255 are single bytes.
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # merges in learned order: (id_a, id_b) -> new_id
        self.merges: dict[tuple[int, int], int] = {}

    # ------------------------------------------------------------------ train
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn merges from `text` until vocab reaches `vocab_size`."""
        assert vocab_size >= 256, "vocab must at least cover all 256 bytes"
        ids = list(text.encode("utf-8"))  # start: one token per byte

        while len(self.vocab) < vocab_size:
            # 1. count adjacent pairs
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            # 2. most frequent pair wins a merge
            pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break  # nothing repeats; merging further teaches nothing
            # 3. mint a new token id for the merged pair
            new_id = len(self.vocab)
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose:
                print(f"merge {new_id}: {self.vocab[pair[0]]!r} + "
                      f"{self.vocab[pair[1]]!r} -> {self.vocab[new_id]!r} "
                      f"(seen {freq}x)")
            # 4. rewrite the sequence with the merge applied everywhere
            ids = self._apply_merge(ids, pair, new_id)

    @staticmethod
    def _apply_merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # ----------------------------------------------------------------- encode
    def encode(self, text: str) -> list[int]:
        """Text -> token ids, by replaying merges in learned order."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            # Among pairs present, apply the one learned EARLIEST.
            # (Merge order = priority. This is the subtle part of BPE:
            #  greedy longest-match would give different tokens.)
            pairs = set(zip(ids, ids[1:]))
            candidates = [p for p in pairs if p in self.merges]
            if not candidates:
                break
            pair = min(candidates, key=lambda p: self.merges[p])
            ids = self._apply_merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Token ids -> text. Lossless: decode(encode(x)) == x, always."""
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ------------------------------------------------------------- save / load
    def save(self, path: str | Path) -> None:
        data = {"merges": [[a, b, new] for (a, b), new in self.merges.items()]}
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        tok = cls()
        for a, b, new in json.loads(Path(path).read_text())["merges"]:
            tok.merges[(a, b)] = new
            tok.vocab[new] = tok.vocab[a] + tok.vocab[b]
        return tok


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a BPE tokenizer from scratch")
    ap.add_argument("--data", default="data/sample.txt")
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--save", default="tokenizer.json")
    args = ap.parse_args()

    text = Path(args.data).read_text(encoding="utf-8")
    print(f"training text: {len(text)} chars, {len(text.encode())} bytes")

    tok = BPETokenizer()
    tok.train(text, vocab_size=args.vocab, verbose=False)
    print(f"learned {len(tok.merges)} merges, vocab size = {tok.vocab_size}")

    # Show the longest tokens learned — these are the "words" BPE discovered.
    longest = sorted(tok.vocab.values(), key=len, reverse=True)[:15]
    print("\nlongest tokens learned:")
    for t in longest:
        print(f"  {t!r}")

    # Compression: the entire point. Fewer tokens = shorter sequences =
    # cheaper training and longer effective context.
    ids = tok.encode(text)
    print(f"\ncompression: {len(text.encode())} bytes -> {len(ids)} tokens "
          f"({len(text.encode()) / len(ids):.2f} bytes/token)")

    demo = "The little train climbed the hill."
    demo_ids = tok.encode(demo)
    print(f"\ndemo: {demo!r}")
    print(f"  ids:    {demo_ids}")
    print(f"  tokens: {[tok.vocab[i] for i in demo_ids]}")
    assert tok.decode(demo_ids) == demo, "roundtrip failed!"
    print("  roundtrip OK")

    tok.save(args.save)
    print(f"\nsaved tokenizer to {args.save}")


if __name__ == "__main__":
    main()
