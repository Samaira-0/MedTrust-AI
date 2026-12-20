"""Download ONLY the train + val images of the frozen cohort from the public S3 bucket.

Same unsigned public source as scripts/download_selected_images.py
(s3.us-east-2.amazonaws.com/nih-chest-x-rays/images_224x224/), but test-split
files are never requested, so no test image exists locally at all.
"""

import argparse
import json
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/nih_effusion_vs_nofinding_v1.csv"
BASE_URL = "https://s3.us-east-2.amazonaws.com/nih-chest-x-rays/images_224x224/"


def fetch(name, out):
    target = out / name
    if target.is_file() and target.stat().st_size > 0:
        return "skipped", name
    part = target.with_name(name + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE_URL + quote(name, safe=""), timeout=60) as response, \
                    part.open("wb") as stream:
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, stream)
            if part.stat().st_size == 0 or (expected and part.stat().st_size != int(expected)):
                raise OSError("incomplete download")
            part.replace(target)
            return "downloaded", name
        except Exception as error:  # retry, then report
            part.unlink(missing_ok=True)
            last = error
    return f"failed: {last}", name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)
    manifest = pd.read_csv(MANIFEST)
    names = manifest.loc[manifest["split"].isin(["train", "val"]), "Image Index"].tolist()
    assert len(names) == 12384 + 3078
    args.output.mkdir(parents=True, exist_ok=True)
    counts, failed = {}, []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (status, name) in enumerate(pool.map(lambda n: fetch(n, args.output), names), 1):
            key = status.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
            if key == "failed":
                failed.append((name, status))
            if i % 2000 == 0:
                print(f"{i:,}/{len(names):,}", counts, flush=True)
    print(json.dumps({"requested": len(names), **counts, "test_images_requested": 0}))
    if failed:
        print("Failed:", failed[:10])
        sys.exit(1)


if __name__ == "__main__":
    main()
