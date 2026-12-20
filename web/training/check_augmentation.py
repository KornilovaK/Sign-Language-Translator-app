"""Verify paired augmentation on train without reading validation or test clips."""
import torch
from training.slovo_runtime import Sequences


def main():
    fixed = Sequences("train", aug=True)
    fresh = Sequences("train", aug=True, dynamic=True)
    n = len(fixed.rows)
    assert len(fixed) == len(fresh) == 3*n
    for i in range(len(fixed)):
        assert torch.equal(fixed[i][0], fresh[i][0]), i
    print("Identical first-epoch inputs:", len(fixed), flush=True)
    fresh.set_epoch(1)
    fixed.set_epoch(1)
    changed = 0
    for i in range(len(fixed)):
        a = fixed[i][0]
        b = fresh[i][0]
        if i < n:
            assert torch.equal(a, b)
        else:
            changed += int(not torch.equal(a, b))
        if i % 101 == 0:
            assert torch.equal(b, fresh[i][0])
            fixed.set_epoch(0)
            assert torch.equal(a, fixed[i][0])
            fixed.set_epoch(1)
    assert changed > 0
    print("Changed in epoch two:", changed, "of", 2*n, "extra positions")


if __name__ == "__main__":
    main()
