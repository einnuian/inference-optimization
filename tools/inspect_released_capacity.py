"""Count BF16 tensor elements and compare sparse byte samples from the five pinned releases."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


METHODS = ("eagle3", "peagle", "dflash-author", "dflash-deepspec", "dspark")
VOCAB_MATRICES = {"lm_head.weight", "embed_tokens.weight"}


def tensors(path):
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        if not 0 < length < 32 * 1024 ** 2:
            raise ValueError("Invalid safetensors header length")
        header = handle.read(length)
        entries = json.loads(header)
        entries.pop("__metadata__", None)
        result = {}
        for name, entry in entries.items():
            start, stop = entry["data_offsets"]
            count = math.prod(entry["shape"])
            if (entry["dtype"] != "BF16" or stop - start != 2 * count or start < 0
                    or 8 + length + stop > path.stat().st_size):
                raise ValueError(f"Unexpected tensor registration for {name}")
            size = stop - start
            width = min(size, 64)
            digest = hashlib.sha256()
            for off in sorted({0, (size - width) // 2, size - width}):
                handle.seek(8 + length + start + off)
                part = handle.read(width)
                if len(part) != width:
                    raise ValueError(f"Truncated tensor {name}")
                digest.update(part)
            result[name] = {"shape": entry["shape"], "elements": count, "sample_sha256": digest.hexdigest()}
    return hashlib.sha256(header).hexdigest(), result


def audit(root):
    methods = {}
    for key in METHODS:
        path = root / "released-checkpoints" / (key + ".json")
        raw = path.read_bytes()
        receipt = json.loads(raw)
        snapshot = Path(receipt["path"])
        if receipt["status"] != "verified" or receipt["key"] != key or snapshot.name != receipt["revision"]:
            raise ValueError("The acquisition receipt differs from the registered model")
        fn = "model.safetensors"
        if {n for n in receipt["sha256"] if n.endswith(".safetensors")} != {fn}:
            raise ValueError("The registered snapshot requires one verified weight file")
        header, entries = tensors(snapshot / fn)
        config_bytes = (snapshot / "config.json").read_bytes()
        if hashlib.sha256(config_bytes).hexdigest() != receipt["sha256"]["config.json"]:
            raise ValueError("The checkpoint configuration differs from its verified acquisition receipt")
        config = json.loads(config_bytes)
        total = sum(v["elements"] for v in entries.values())
        vocab = sum(v["elements"] for n,v in entries.items() if n in VOCAB_MATRICES)
        methods[key] = {"model": receipt["id"], "revision": receipt["revision"],
                        "receipt_sha256": hashlib.sha256(raw).hexdigest(),
                        "catalog_sha256":receipt["catalog_sha256"],
                        "registered_weights_sha256": receipt["sha256"][fn], "header_sha256": header,
                        "stored_elements": total, "plain_vocabulary_elements":vocab,
                        "remaining_elements":total - vocab,"config":config,"tensors":entries}
    lhs = methods["dflash-author"]["tensors"]
    rhs = {n:x for n,x in methods["dflash-deepspec"]["tensors"].items() if n not in VOCAB_MATRICES}
    common = set(lhs) & set(rhs)
    return {"dtype": "BF16", "sample_rule": "SHA-256 over up to 64 bytes at the start, middle and end of each tensor",
            "methods": methods, "dflash_core_comparison": {
                "author_only": sorted(set(lhs)-set(rhs)),"deepspec_only": sorted(set(rhs)-set(lhs)),
                "common_tensor_names": len(common),
                "different_shapes": sorted(n for n in common if lhs[n]["shape"] != rhs[n]["shape"]),
                "different_samples": sorted(n for n in common if lhs[n]["sample_sha256"] != rhs[n]["sample_sha256"])}}


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
