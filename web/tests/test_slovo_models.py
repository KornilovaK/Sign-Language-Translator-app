import torch
from torch.nn.functional import adaptive_avg_pool1d

from architectures.slovo_models import TCN, STGCN, temporal_pool
from architectures.stgcn import adjacency


def test_pool():
    x = torch.randn(5, 129, 8)
    lengths = torch.tensor([1, 5, 8, 37, 129])
    expected = torch.stack([
        adaptive_avg_pool1d(row[:n].T, 8).T for row, n in zip(x, lengths)
    ])
    torch.testing.assert_close(temporal_pool(x, lengths), expected)


def test_padding():
    for cls in (TCN, STGCN):
        check_padding(cls(999).eval())


def check_padding(model):
    x = torch.randn(2, 73, 225)
    x[..., 220:] = 1
    x[0, 31:] = 100
    with torch.no_grad():
        alone = model(x[:1, :31], torch.tensor([31]))
        padded = model(x, torch.tensor([31, 73]))
    torch.testing.assert_close(alone, padded[:1], atol=1e-5, rtol=1e-4)


def test_graph_masks():
    a = adjacency()
    assert torch.equal(a, a.T) and a[0, 1] and a[21, 22] and not a[20, 21]
    model = STGCN(12).eval()
    x = torch.randn(2, 33, 225)
    x[..., 220:] = 0
    x[0, :, 224] = 1
    lengths = torch.tensor([33, 20])
    y = model(x, lengths)
    assert y.isfinite().all()
    x[..., :210] = 100
    torch.testing.assert_close(model(x, lengths), y)
    y.sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    test_pool()
    test_graph_masks()
    test_padding()
    print("Pooling and padding OK")
