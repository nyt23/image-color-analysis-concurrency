"""
Download Creative-Commons-friendly placeholder images into ./photos/

Uses Lorem Picsum (https://picsum.photos/) — random photos from unsplash-type pool.
Assignment asks for ~50+ varied images; this script grabs 52 so you have a buffer.

Run once before the analysis:
    python download_photos.py
"""

from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path

import certifi

# How many images to fetch (assignment: at least 50)
NUM_IMAGES = 52
# Output folder (same folder for all photos, as required)
OUT_DIR = Path(__file__).resolve().parent / "photos"
# Max dimension used when requesting from Picsum (keeps downloads reasonable)
SIZE = 600


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # macOS / some Python installs miss system CA bundle; certifi fixes HTTPS verify failures.
    ctx = ssl.create_default_context(cafile=certifi.where())

    for i in range(NUM_IMAGES):
        # Unique seed per index => stable, different "motives" each time you re-download
        url = f"https://picsum.photos/seed/concurrency-assignment-{i}/{SIZE}/{SIZE}.jpg"
        dest = OUT_DIR / f"img_{i:03d}.jpg"
        if dest.exists():
            print(f"skip (exists): {dest.name}")
            continue
        print(f"downloading {i + 1}/{NUM_IMAGES} -> {dest.name}")
        req = urllib.request.Request(url, headers={"User-Agent": "assignment-download/1.0"})
        with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
            dest.write_bytes(resp.read())

    print(f"Done. Images in: {OUT_DIR}")


if __name__ == "__main__":
    main()
