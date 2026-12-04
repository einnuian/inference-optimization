"""Verify the stopping audit for every new and inherited export before lexical screening."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import audit_generation, screen_generated
else:
    import audit_generation
    import screen_generated


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--generation", type=Path, action="append", required=True)
    parser.add_argument("--previous", type=Path)
    args, _ = parser.parse_known_args()
    directories = {path.resolve() for path in args.generation}
    if args.previous:
        prior = json.loads((args.previous / "manifest.json").read_bytes())
        directories.update(Path(item["directory"]).resolve() for item in prior["generation_exports"])
    for directory in sorted(directories):
        print(audit_generation.publish(directory, args.snapshot), flush=True)
    screen_generated.main()


if __name__ == "__main__":
    main()
