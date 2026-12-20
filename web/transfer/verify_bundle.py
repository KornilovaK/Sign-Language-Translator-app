"""Check the exported files, then exercise CUDA if requested."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
checks = json.loads((root / "checksums.json").read_bytes())
for name, expected in checks.items():
    with (root / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {name}")
print("Files OK:", len(checks))
if "--files-only" not in sys.argv:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and CUDA PyTorch installation.")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    from architectures.slovo_models import MODELS
    for name, model_type in MODELS.items():
        model = model_type(999).cuda()
        model(torch.randn(2, 32, 225, device="cuda"), torch.tensor([32, 22], device="cuda")).sum().backward()
        torch.cuda.synchronize()
        print(name, "CUDA forward/backward OK")
