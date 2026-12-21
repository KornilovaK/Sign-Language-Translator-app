"""Export only the training runtime and frozen prepared arrays."""
import hashlib
import json
import shutil
import sys
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = Path(sys.argv[1]).resolve()
relative = Path("data/slovo-full-study/prepared")
version = os.environ.get('SLOVO_SPLIT','v1')
if version not in ('v1','v2'):
    raise ValueError(version)
source = root / relative if version=='v1' else root / relative.parent / 'balanced-v2/prepared'
config = json.loads((source / "config.json").read_bytes())
target.mkdir(parents=True, exist_ok=False)
(target / relative).mkdir(parents=True)
for folder, modules in {
    "architectures": ["cnn", "slovo_models", "stgcn", "temporal_pool"],
    "training": ["variants", "train_slovo", "evaluate_slovo", "benchmark_slovo", "slovo_runtime"],
    "preprocessing": ["slovo_data", "full_slovo_features", "train_aspects"],
    "transfer": ["verify_bundle"],
}.items():
    (target / folder).mkdir()
    for name in ["README.md", "__init__.py", *(m + ".py" for m in modules)]:
        shutil.copy2(root / folder / name, target / folder / name)
shutil.copy2(root / "docs/RTX5070.md", target / "RTX5070.md")
shutil.copy2(root.parent / "LICENSE", target / "LICENSE")
shutil.copy2(root / "data/README.md", target / "data/README.md")
for name in [*config["hashes"], "config.json"]:
    if Path(name).name != name:
        raise ValueError(name)
    shutil.copy2(source / name, target / relative / name)
(target/'DATASET.txt').write_text(version+'\n',encoding='utf8')
shutil.copy2(source / 'train_aspects.json', target / relative / 'train_aspects.json')
if version=='v2':
    shutil.copy2(root / 'run_overnight.py', target / 'run_overnight.py')
    shutil.copy2(root / 'run_b.py', target / 'run_b.py')
    shutil.copy2(root / 'docs/REGULARIZATION_B.md', target / 'REGULARIZATION_B.md')
    shutil.copy2(root / 'docs/OVERNIGHT.md', target / 'OVERNIGHT.md')
    shutil.copy2(root / 'docs/VARIANTS.md', target / 'VARIANTS.md')
    guide=target/'RTX5070.md'
    guide.write_text('# Выборка v2 · не смешивать с v1\n\nНочной запуск описан в OVERNIGHT.md. В этом комплекте v2 уже установлена в стандартный каталог prepared. Не задавай SLOVO_SPLIT. Обучай с нуля, сравнивай только запуски v2.\n\n'+guide.read_text(encoding='utf8').replace('tcn01','tcn_v2').replace('stgcn01','stgcn_v2').replace('cnn01','cnn_v2'),encoding='utf8')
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
