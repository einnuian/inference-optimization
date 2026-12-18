"""Stage one split of the original checked Qwen captures for sequential reading."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import tempfile
import zipfile

from ..candidate_retention import sha_file
from .recovery_source import SHARDS, roster


def item(i):
    return f"part-{i%SHARDS:02}/{i:04}.pt"


def checked(raw,record):
    if sha256(raw).hexdigest()!=record[0]["sha"]:
        raise ValueError("Different Qwen state file")
    return raw


def build(states,refs,path):
    """Create a private cache. Refuse to replace any previous file."""
    def source(i):
        return checked((states/item(i)).read_bytes(),refs[i])
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_STORED) as bundle, \
            ThreadPoolExecutor(max_workers=3) as readers:
        order = sorted(refs)
        for start in range(0,len(order),24):
            part = order[start:start+24]
            for i,raw in zip(part,readers.map(source,part),strict=True):
                bundle.writestr(item(i),raw)
            if start%96==0:
                print("PACKED",start+len(part),flush=True)


def stage(path,refs,out):
    """Materialize only the requested split in the allocation's private directory."""
    out.mkdir(mode=0o700,exist_ok=False)
    with zipfile.ZipFile(path) as bundle:
        if bundle.namelist()!=[item(i) for i in sorted(refs)]:
            raise ValueError("Different or additional examples")
        for i in sorted(refs):
            info = bundle.getinfo(item(i))
            if info.compress_type!=zipfile.ZIP_STORED or not 1<=info.file_size<=8*1024**2:
                raise ValueError("Unexpected Qwen state encoding")
            dest = out/item(i)
            dest.parent.mkdir(mode=0o700,exist_ok=True)
            dest.write_bytes(checked(bundle.read(info),refs[i]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("states",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("scratch",type=Path)
    args = p.parse_args()
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for split in ("train","validation"):
        refs,_ = roster(args.states,split)
        path = args.out/(split+".zip")
        build(args.states,refs,path)
        with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
            stage(path,refs,Path(tmp)/split)
        print("VERIFIED",split,len(refs),path.stat().st_size,sha_file(path),flush=True)


if __name__=="__main__":
    main()
