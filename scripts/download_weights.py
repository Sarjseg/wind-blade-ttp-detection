"""Download the trained classifier and segmenter from the GitHub release.

Usage::

    python scripts/download_weights.py                 # latest default release
    python scripts/download_weights.py --tag v1.1.0
"""

import argparse
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "Sarjseg/wind-blade-ttp-detection"
TAG = "v1.1.0"
FILES = ("Classification_model.pth", "Segmentation_model.pth")
DEST = Path(os.environ.get("TFM_ROOT", Path(__file__).resolve().parents[1])) / "models"


def _progress(block, block_size, total):
    if total > 0:
        done = min(block * block_size, total)
        sys.stdout.write(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=REPO, help="GitHub repository (owner/name)")
    parser.add_argument("--tag", default=TAG, help="release tag")
    parser.add_argument("--dest", type=Path, default=DEST, help="output folder")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = args.dest / name
        if target.exists() and not args.force:
            print(f"{name}: already present, skipping")
            continue
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{name}"
        print(f"{name}: downloading {url}")
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp, reporthook=_progress)
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            sys.exit(f"\n{name}: download failed ({exc.code} {exc.reason}). Check --repo/--tag.")
        tmp.replace(target)
        print()
    print(f"Weights available in {args.dest}")


if __name__ == "__main__":
    main()
