#!/usr/bin/env python3
"""Create a runtime-loadable RLW file without changing rlWeights.ts."""
import argparse
import tempfile
from pathlib import Path
from export_makecode import export, fixture, load

def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--demo", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--enable-drive", action="store_true",
                   help="Allow local arming only for independently validated trained policies")
    args = p.parse_args()
    if args.demo and args.enable_drive:
        p.error("Synthetic demo cannot drive")
    if args.out.suffix.lower() != ".rlw":
        p.error("Output must end in .rlw")
    if args.out.exists():
        p.error("Output already exists; choose a new filename")
    with tempfile.TemporaryDirectory() as tmp:
        export(fixture() if args.demo else load(args.checkpoint),
               Path(tmp) / "rlWeights.ts",
               "motor-disabled fixture" if args.demo else args.checkpoint.name,
               args.enable_drive, runtime_out=args.out)
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes)")
if __name__ == "__main__":
    main()
