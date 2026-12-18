"""Reconstruct the exact real-model arrays in the published frontier bundle."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / "paper/logs/night18/captures"


def unpack(bundle: Path, output: Path):
    manifest = json.loads((bundle / "manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    for name in manifest["standalone"]:
        shutil.copyfile(bundle / name, output / name)

    for entry in manifest["prefix_deltas"]:
        with np.load(output / entry["base"], allow_pickle=False) as base, \
                np.load(bundle / entry["delta"], allow_pickle=False) as delta:
            arrays = {key: delta[key] for key in delta.files if key != "keys_tail"}
            arrays["keys"] = np.concatenate((base["keys"][:entry["prefix_rows"]], delta["keys_tail"]))
            np.savez_compressed(output / entry["name"], **arrays)

    for entry in manifest["query_subsets"]:
        rows = entry["query_rows"]
        with np.load(output / entry["base"], allow_pickle=False) as base:
            arrays = {key: base[key] if key == "keys" else base[key][rows] for key in base.files}
            np.savez_compressed(output / entry["name"], **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for standalone .npz inputs")
    parser.add_argument("--bundle", type=Path, default=DEFAULT)
    args = parser.parse_args()
    unpack(args.bundle, args.output)
