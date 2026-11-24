"""Record the software and hardware environment of a run.

Writes results/environment.json: the Python version, platform, PyTorch/CUDA build, GPU, and the
exact installed package versions, so a rerun on other hardware can be compared against the
environment that produced the reported results.

Usage:  python scripts/print_env.py
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pip_freeze() -> list[str]:
    out = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(line.strip() for line in out.stdout.splitlines() if line.strip())


def _torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"available": False}

    info = {
        "available": True,
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    }
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_capability"] = list(torch.cuda.get_device_capability(0))
        props = torch.cuda.get_device_properties(0)
        info["device_total_memory_gb"] = round(props.total_memory / 1024**3, 2)
    return info


def collect() -> dict:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "torch": _torch_info(),
        "packages": _pip_freeze(),
    }


def main() -> None:
    env = collect()
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "environment.json"
    out_path.write_text(json.dumps(env, indent=2), encoding="utf-8")

    print(f"python   : {env['python'].splitlines()[0]}")
    print(f"platform : {env['platform']}")
    t = env["torch"]
    if t["available"]:
        print(f"torch    : {t['version']} (cuda={t['cuda_version']}, available={t['cuda_available']})")
        if t["cuda_available"]:
            print(f"gpu      : {t['device_name']} "
                  f"({t['device_total_memory_gb']} GB, sm_{''.join(map(str, t['device_capability']))})")
    else:
        print("torch    : NOT INSTALLED")
    print(f"packages : {len(env['packages'])} pinned -> {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
