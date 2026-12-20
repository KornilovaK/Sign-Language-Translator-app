import torch
from torch.nn.functional import adaptive_avg_pool1d

from slovo_models import TCN, temporal_pool


def test_pool():
    x = torch.randn(5, 129, 8)
    lengths = torch.tensor([1, 5, 8, 37, 129])
    expected = torch.stack([
        adaptive_avg_pool1d(row[:n].T, 8).T for row, n in zip(x, lengths)
    ])
    torch.testing.assert_close(temporal_pool(x, lengths), expected)


def test_padding():
    model = TCN(999).eval()
    x = torch.randn(2, 73, 225)
    x[0, 31:] = 100
    with torch.no_grad():
        alone = model(x[:1, :31], torch.tensor([31]))
        padded = model(x, torch.tensor([31, 73]))
    torch.testing.assert_close(alone, padded[:1], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    test_pool()
    test_padding()
    print("Pooling and padding OK")
