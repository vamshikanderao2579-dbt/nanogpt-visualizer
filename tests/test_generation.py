"""Generation tests: sampling extends the sequence, respects top-k."""

import torch

from nanogpt.model import GPT, GPTConfig


def test_generate_extends_sequence():
    model = GPT(GPTConfig(vocab_size=512, block_size=32, n_layer=2,
                          n_head=2, n_embd=64))
    x = torch.randint(0, 512, (2, 4))
    out = model.generate(x, max_new_tokens=5)
    assert out.shape == (2, 9)
    assert torch.equal(out[:, :4], x)  # prompt preserved


def test_generate_top_k_1_is_deterministic():
    model = GPT(GPTConfig(vocab_size=512, block_size=32, n_layer=2,
                          n_head=2, n_embd=64))
    x = torch.randint(0, 512, (1, 4))
    a = model.generate(x, max_new_tokens=8, top_k=1)
    b = model.generate(x, max_new_tokens=8, top_k=1)
    assert torch.equal(a, b)
