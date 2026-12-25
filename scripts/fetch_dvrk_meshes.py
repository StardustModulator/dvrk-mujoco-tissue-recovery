#!/usr/bin/env python3
"""Restore the vendored Classic PSM visuals from the pinned JHU tree."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dvrk_tissue_recovery.assets import ASSET_DIR

COMMIT = "85543781b1420c6e2618087c6cec9ac50ae75e49"
BASE = f"https://raw.githubusercontent.com/jhu-dvrk/dvrk_model/{COMMIT}"
LFS_BASE = f"https://media.githubusercontent.com/media/jhu-dvrk/dvrk_model/{COMMIT}"
HOUSING_STL = "cc7858e52ed73e19c4bd3db5fa525946f96181c7eeebb2fa424e43e5394ed675"


def verify(data, digest, name):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", type=Path, help="Use a local dvrk_model tree offline")
    group.add_argument("--check", action="store_true", help="Check installed files offline")
    args = parser.parse_args()
    manifest = json.loads((ASSET_DIR / "meshes.json").read_text())
    output = ASSET_DIR / "meshes"
    pending = {}
    for src, expected in manifest.items():
        dest = output / Path(src).name
        convert = dest.suffix == ".dae"
        if convert:
            dest = dest.with_suffix(".stl")
        if args.check:
            verify(dest.read_bytes(), HOUSING_STL if convert else expected, dest)
            continue
        if args.source:
            data = (args.source / src).read_bytes()
        else:
            # The pinned tree tracks STL and OBJ through Git LFS. The raw
            # endpoint serves pointer files for them instead of mesh bytes.
            base = LFS_BASE if Path(src).suffix in (".stl", ".obj") else BASE
            with urlopen(f"{base}/{src}", timeout=60) as response:
                data = response.read()
        verify(data, expected, src)
        if convert:
            import trimesh

            mesh = trimesh.load(io.BytesIO(data), file_type="dae", force="mesh")
            data = mesh.export(file_type="stl")
            verify(data, HOUSING_STL, dest)
        pending[dest] = data
    # Verify every source and the conversion before replacing any local mesh.
    if pending:
        output.mkdir(exist_ok=True)
        for path, data in pending.items():
            path.write_bytes(data)
    print(f"Verified {len(manifest)} Classic PSM asset files ({COMMIT[:12]})")


if __name__ == "__main__":
    main()
