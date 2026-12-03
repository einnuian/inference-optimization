"""Read physical allocation or optimizer evidence in the qualified training environment."""
import argparse
import json
import os
from pathlib import Path


def allocation():
    import torch
    from .released_development import device_uuid
    name = torch.cuda.get_device_name(0) if torch.cuda.device_count() == 1 else ""
    if "H100" not in name or not torch.cuda.is_bf16_supported() or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("The training unit requires one allocated BF16-capable H100")
    return dict(name=name, uuid=device_uuid(), visible_devices=1, bytes=torch.cuda.get_device_properties(0).total_memory,
                torch=str(torch.__version__), cuda=torch.version.cuda, bf16=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("allocation")
    checkpoint = actions.add_parser("checkpoint")
    checkpoint.add_argument("method")
    checkpoint.add_argument("path", type=Path)
    args = p.parse_args()
    from .qualify_h100 import check_state
    result = allocation() if args.action == "allocation" else check_state(args.path, args.method)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
