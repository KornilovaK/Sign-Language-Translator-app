"""Export only the training runtime and frozen prepared arrays."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
target = Path(sys.argv[1]).resolve()
relative = Path("data/slovo-full-study/prepared")
source = root / relative
config = json.loads((source / "config.json").read_bytes())
target.mkdir(parents=True, exist_ok=False)
(target / relative).mkdir(parents=True)
for name in ("train_slovo.py", "evaluate_slovo.py", "benchmark_slovo.py",
             "slovo_models.py", "slovo_runtime.py", "slovo_data.py", "train_full_slovo.py",
             "full_slovo_features.py", "verify_bundle.py", "RTX5070.md"):
    shutil.copy2(root / name, target / name)
for name in [*config["hashes"], "config.json"]:
    if Path(name).name != name:
        raise ValueError(name)
    shutil.copy2(source / name, target / relative / name)
checks = {}
for path in sorted(target.rglob("*")):
    if path.is_file():
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if path.parent == target / relative and digest != config["hashes"].get(path.name, digest):
            raise ValueError(path)
        checks[path.relative_to(target).as_posix()] = digest
(target / "checksums.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
print(target, len(checks), "files")
