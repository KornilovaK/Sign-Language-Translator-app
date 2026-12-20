"""Run with python -m tests.test_signer_sampling from web."""
import torch
from torch.utils.data import Subset
from training.train_slovo import signer_sampler


class Fixture:
    rows = [{'signer': s} for s in 'aaab']

    def __len__(self):
        return 3 * len(self.rows)


def test_sampling():
    ds = Fixture()
    assert signer_sampler(ds, 0, 7) is None
    for alpha in (0.25, 0.5, 1):
        sampler = signer_sampler(ds, alpha, 7)
        assert len(sampler) == len(ds) and sampler.replacement
        weights = sampler.weights.reshape(3, 4)
        assert torch.equal(weights[0], weights[2])
        ratio = weights[:, :3].sum() / weights[:, 3].sum()
        assert abs(float(ratio) - 3 ** (1 - alpha)) < 1e-10
        first = list(sampler)
        assert first == list(signer_sampler(ds, alpha, 7))
        assert first != list(sampler)
    subset = Subset(ds, [7, 1, 11])
    assert signer_sampler(subset, 1, 0).weights.tolist() == [0.5, 1., 0.5]


if __name__ == '__main__':
    test_sampling()
    print('Signer sampling OK')
