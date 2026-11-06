"""Build/load a separate PAVA extension; preserve all legacy files/binaries.

Only solve_binary_scalar differs from the checked-in legacy C++ source.
Both algorithms can use this exact same backend in isolated experiments.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
LEGACY = ROOT / "src/util/PAVA.cpp"
MODIFIED = ROOT / "diagnostic_extensions/PAVA_safeguarded_scalar.cpp"
MODULE_NAME = "pava_safeguarded_pilot"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity():
    def split(text):
        start = text.index("double solve_binary_scalar(")
        end = text.index("\ninline double solve_scalar(", start)
        return text[:start], text[start:end], text[end:]
    before, after = split(LEGACY.read_text()), split(MODIFIED.read_text())
    if before[0] != after[0] or before[2] != after[2]:
        raise RuntimeError("isolated extension changes code outside the BCE scalar routine")
    if before[1] == after[1]:
        raise RuntimeError("scalar routine was not changed")
    return dict(legacy_source_sha256=digest(LEGACY), modified_source_sha256=digest(MODIFIED),
                legacy_binaries={str(p): digest(p) for p in sorted((ROOT / "src/util").glob("PAVA.*.so"))},
                only_bce_scalar_changed=True)


def load_backend(manifest_path):
    import torch  # load libc10 and libtorch before loading an extension
    manifest = json.loads(Path(manifest_path).read_text())
    package_root = Path(manifest_path).resolve().parent.parent
    legacy_binaries = {}
    for name, sha in manifest["legacy_binaries"].items():
        path = Path(name)
        if not path.is_absolute():
            path = package_root / path
        legacy_binaries[str(path)] = sha
    library_path = Path(manifest["library_path"])
    if not library_path.is_absolute():
        library_path = package_root / library_path
    manifest = dict(manifest, legacy_binaries=legacy_binaries,
                    library_path=str(library_path.resolve()))
    identity = source_identity()
    if any(manifest[k] != value for k, value in identity.items()):
        raise RuntimeError("PAVA source/legacy binary fingerprints changed")
    if manifest["torch_version"] != torch.__version__ or digest(manifest["library_path"]) != manifest["library_sha256"]:
        raise RuntimeError("isolated binary/runtime mismatch")
    spec = importlib.util.spec_from_file_location(manifest["module_name"], manifest["library_path"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, manifest


def build_backend(directory, verbose=True):
    directory = Path(directory).resolve()
    legacy_dir = LEGACY.parent
    if directory == legacy_dir or legacy_dir in directory.parents:
        raise ValueError("never build over legacy source/extension files")
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "safeguarded_build.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    manifest_path = directory / "backend_manifest.json"
    if manifest_path.exists():
        return load_backend(manifest_path)
    identity = source_identity()
    import torch
    from torch.utils.cpp_extension import load
    os.environ.setdefault("MAX_JOBS", "2")
    module = load(name=MODULE_NAME, sources=[str(MODIFIED)], build_directory=str(directory),
                  extra_cflags=["-O3"], with_cuda=False, verbose=verbose)
    if identity != source_identity():
        raise RuntimeError("legacy files changed while building")
    manifest = dict(identity, module_name=MODULE_NAME, library_path=str(Path(module.__file__).resolve()),
                    library_sha256=digest(module.__file__), torch_version=torch.__version__,
                    cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI), cflags=["-O3"], with_cuda=False,
                    compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0])
    from run_synthetic_design_pilot import write_json
    write_json(manifest_path, manifest)
    return module, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    _, manifest = build_backend(args.build_dir)
    print("BACKEND_READY", args.build_dir / "backend_manifest.json", manifest["library_sha256"], flush=True)


if __name__ == "__main__":
    main()
