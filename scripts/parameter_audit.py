"""Count model weights separately from quantization metadata in the source index."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, help="Also audit converted weight file sizes")
    args = ap.parse_args()
    path = ROOT / "deepinfer_mac/convert/tensor_index.json"
    index = json.loads(path.read_text())
    weights, metadata = Counter(), Counter()
    for name, tensor in index.items():
        if name.startswith("mtp."):
            component = "draft"
        elif name.startswith(("vision.", "aligner.", "image_")):
            component = "vision_and_aligner"
        elif ".engram.embed." in name:
            component = "engram_tables"
        elif ".ffn.experts." in name:
            component = "routed_experts"
        else:
            component = "other_text_weights"
        count = math.prod(tensor["shape"])
        if name.endswith(".scale"):
            assert tensor["dtype"] == "F8_E8M0" and name[:-6] + ".weight" in index, name
            metadata[component] += count
        else:
            # The source stores two E2M1 weights in each int8 container.
            if tensor["dtype"] == "I8":
                assert ".ffn.experts." in name and name.endswith(".weight"), name
                count *= 2
            weights[component] += count
    text = sum(weights[k] for k in ("routed_experts", "engram_tables", "other_text_weights"))
    result = {
        "source_index_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "weight_elements": dict(weights),
        "quantization_scale_elements": dict(metadata),
        "text_weight_elements": text,
        "text_plus_engram_scale_elements": text + metadata["engram_tables"],
        "all_release_weight_elements": sum(weights.values()),
        "convention": "Unpacked weight elements; exclude .scale quantization metadata. "
                      "Text count excludes optional DSpark draft and vision/aligner weights. "
                      "Learned hc_attn_scale and hc_ffn_scale parameters remain included.",
    }
    if args.checkpoint is not None:
        if not (args.checkpoint / "layout.json").is_file():
            raise ValueError("Converted checkpoint must contain layout.json")
        files = {str(p.relative_to(args.checkpoint)): p.stat().st_size
                 for p in sorted(args.checkpoint.rglob("*"))
                 if p.is_file() and p.suffix in (".bin", ".bf16", ".safetensors")}
        result["converted_weight_file_bytes"] = files
        result["converted_weight_bytes"] = sum(files.values())
    out = ROOT / "paper/logs/parameter_audit.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
