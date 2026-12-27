"""Model architecture tests: shapes, causality, gradient flow."""

import torch

from nanogpt.model import GPT, GPTConfig


def tiny():
    return GPT(GPTConfig(vocab_size=512, block_size=32, n_layer=2,
                         n_head=2, n_embd=64))


def test_forward_shapes_and_loss():
    model = tiny()
    x = torch.randint(0, 512, (2, 32))
    y = torch.randint(0, 512, (2, 32))
    logits, loss = model(x, y)
    assert logits.shape == (2, 32, 512)
    assert loss.item() > 0


def test_gradients_flow():
    model = tiny()
    x = torch.randint(0, 512, (2, 32))
    _, loss = model(x, x)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_causal_mask_no_future_leak():
    """Changing a future token must not change earlier predictions."""
    torch.manual_seed(0)
    model = tiny().eval()
    x = torch.randint(0, 512, (1, 16))
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % 512
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    assert torch.allclose(a[0, :-1], b[0, :-1], atol=1e-5)
