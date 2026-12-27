"""Training-loop smoke tests: batches, LR schedule, loss goes down."""

import torch

from nanogpt.data import get_batch, train_val_split
from nanogpt.evaluate import estimate_loss
from nanogpt.model import GPT, GPTConfig
from nanogpt.train import lr_at


def test_get_batch_shapes_and_shift():
    data = torch.arange(1000)
    x, y = get_batch(data, batch_size=4, block_size=16)
    assert x.shape == y.shape == (4, 16)
    assert torch.equal(y[:, :-1], x[:, 1:])  # y is x shifted by one


def test_train_val_split():
    train, val = train_val_split(torch.arange(1000), block_size=32)
    assert len(train) == 900 and len(val) == 100


def test_lr_schedule_warmup_and_decay():
    assert lr_at(0, warmup=10, total=100, max_lr=1e-3, min_lr=1e-4) < 1e-3
    assert abs(lr_at(10, 10, 100, 1e-3, 1e-4) - 1e-3) < 1e-6
    assert lr_at(99, 10, 100, 1e-3, 1e-4) < 2e-4


def test_loss_decreases_over_steps():
    torch.manual_seed(0)
    # Learnable pattern (random tokens would be unlearnable by design).
    data = torch.arange(64).repeat(80)
    model = GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=2,
                          n_head=2, n_embd=64))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = estimate_loss(model, data, 8, 32, eval_iters=5)
    for _ in range(30):
        x, y = get_batch(data, 8, 32)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    last = estimate_loss(model, data, 8, 32, eval_iters=5)
    assert last < first
