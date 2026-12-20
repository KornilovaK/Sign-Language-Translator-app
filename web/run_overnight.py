"""Sequential v2 training. Run from the exported Slovo-RTX5070-v2 directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/slovo-full-study"
# A 2x2 comparison per architecture, then the remaining sampler controls.
JOBS = [
    (model, 0.5, f"{model}_v2_a05{suffix}", flags)
    for model in ("tcn", "stgcn")
    for suffix, flags in (("", ()), ("_dynamic", ("--dynamic",)),
                          ("_geometry", ("--geometry",)),
                          ("_both", ("--dynamic", "--geometry")))
] + [
    (model, 0.5, f"{model}_v2_a05_relations", ("--dynamic", "--geometry", "--relations"))
    for model in ("tcn", "stgcn")
] + [(model, 0, f"{model}_v2_a0", ()) for model in ("tcn", "stgcn", "cnn")]
JOBS.append(("cnn", 0.5, "cnn_v2_a05", ()))


def lock_queue(handle):
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def queue(runs, smoke, digest):
    from training.variants import AUGMENTATION
    aspect_digest = hashlib.sha256((DATA / "prepared/train_aspects.json").read_bytes()).hexdigest()
    device = "cpu" if smoke else "cuda"
    summary = {}
    failed = []
    for i, (model, alpha, name, flags) in enumerate(JOBS, 1):
        settings = dict(augmentation=AUGMENTATION, aspect_digest=aspect_digest, model=model, alpha=alpha, device=device, seed=20261220,
                        batch=32, lr=0.001, epochs=40, smoke=smoke, no_aug=False,
                        dynamic="--dynamic" in flags, geometry="--geometry" in flags,
                        relations="--relations" in flags)
        attempt = 1
        path = runs / name
        while path.exists():
            marker = path / "completed.json"
            if marker.is_file() and all((path / f).is_file() for f in
                                        ("best.pt", "last.pt", "best_val.json", "settings.json")):
                record = json.loads(marker.read_bytes())
                args = json.loads((path / "settings.json").read_bytes())
                if record["digest"] == digest and all(args.get(k, False if k in ("dynamic", "geometry", "relations") else None) == v for k,v in settings.items()):
                    print("Already complete:", path.name, flush=True)
                    summary[name] = dict(status="done", directory=path.name, **record)
                    break
            attempt += 1
            path = runs / f"{name}_retry{attempt}"
        else:
            cmd = [sys.executable, "-u", "-m", "training.train_slovo", "--run", str(path),
                   "--model", model, "--alpha", str(alpha), "--device", device,
                   "--batch", "32", "--lr", "0.001", "--epochs", "40", "--seed", "20261220"]
            cmd.extend(flags)
            if smoke:
                cmd.append("--smoke")
            print(f"[{i}/{len(JOBS)}] {path.name}", flush=True)
            entry = dict(status="running", directory=path.name)
            summary[name] = entry
            save(runs / "queue.json", summary)
            start = time.monotonic()
            with (runs / (path.name + ".log")).open("a", encoding="utf-8") as stream:
                with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                      text=True, encoding="utf-8", errors="replace") as child:
                    try:
                        for line in child.stdout:
                            stream.write(line)
                            stream.flush()
                            print(line, end="", flush=True)
                        code = child.wait()
                    except KeyboardInterrupt:
                        child.terminate()
                        raise
            entry["seconds"] = round(time.monotonic()-start,1)
            if code or not (path / "completed.json").is_file():
                failed.append(path.name)
                entry.update(status="failed", exit_code=code)
                print("Failed, continuing:", path.name, flush=True)
            else:
                entry.update(status="done", **json.loads((path / "completed.json").read_bytes()))
        save(runs / "queue.json", summary)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))
    print(f"All {len(JOBS)} complete:", runs / "queue.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Short CPU checks in smoke_runs only")
    parser.add_argument("--list", action="store_true", help="Preview jobs without training")
    args = parser.parse_args()
    if args.list:
        for i, (_, alpha, name, flags) in enumerate(JOBS, 1):
            print(i, name, "--alpha", alpha, *flags)
        return
    smoke = args.smoke
    if not (ROOT / "DATASET.txt").exists() or (ROOT / "DATASET.txt").read_text().strip() != "v2":
        raise SystemExit("Use the exported Slovo-RTX5070-v2 folder.")
    os.environ.pop("SLOVO_SPLIT", None)
    cmd = [sys.executable, "-m", "transfer.verify_bundle"]
    subprocess.run(cmd + (["--files-only"] if smoke else []), cwd=ROOT, check=True)
    digest = hashlib.sha256((DATA / "prepared/config.json").read_bytes()).hexdigest()
    runs = DATA / ("smoke_runs" if smoke else "runs")
    runs.mkdir(exist_ok=True)
    with (runs / ".queue.lock").open("a+b") as handle:
        try:
            lock_queue(handle)
        except OSError:
            raise SystemExit("Cannot lock queue. Is another queue running?")
        queue(runs, smoke, digest)


if __name__ == "__main__":
    main()
