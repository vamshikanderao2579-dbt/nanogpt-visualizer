"""
generate.py — Sample text from a trained checkpoint.

    python -m nanogpt.generate --prompt "First Citizen:" --tokens 200 --temperature 0.8

Try temperature 0.2 (safe, repetitive) vs 1.2 (wild, incoherent).
That dial is the same one behind every chatbot's "creativity".
"""

import argparse

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoint.pt")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--prompt", default="First Citizen:\n")
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])

    start = torch.tensor([tok.encode(args.prompt)],
                         dtype=torch.long, device=device)
    out = model.generate(start, max_new_tokens=args.tokens,
                         temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
