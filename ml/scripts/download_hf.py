"""Stage 2a (alternative): download WLASL clips from the Hugging Face mirror.

The original WLASL links (YouTube etc.) are ~40% dead. Voxel51 hosts ~11,900
surviving clips on Hugging Face (https://huggingface.co/datasets/Voxel51/WLASL),
already trimmed to the sign. Each file is named by its WLASL video_id, so we
look up the official train/val/test split in WLASL_v0.3.json and append the
clips to the same manifest the extractor reads. Clips already in the manifest
(e.g. from download.py) are skipped, so both sources can be mixed.

License: WLASL is for academic / computational use only, no commercial use
(C-UDA). See the dataset card.

Usage:
  python download_hf.py --num-glosses 100      # WLASL-100 (official subset)
  python download_hf.py --num-glosses 2000     # everything (~5.5 GB)
  python download_hf.py --glosses book drink help
"""

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from download import ensure_metadata, META, MANIFEST, ROOT

REPO = "https://huggingface.co/datasets/Voxel51/WLASL/resolve/main"
HF_DIR = ROOT / "data" / "hf_wlasl"
SAMPLES = HF_DIR / "samples.json"
VIDEOS = ROOT / "data" / "videos"


def _rate_limit_wait(err):
    """Seconds to wait after HTTP 429. Hugging Face allows ~3,000 anonymous file
    requests per 5 minutes and says when the window resets ("...;t=<seconds>")."""
    hdr = err.headers.get("RateLimit", "") if err.headers else ""
    m = re.search(r"t=(\d+)", hdr)
    if m:
        return int(m.group(1)) + 2
    retry = err.headers.get("Retry-After") if err.headers else None
    return int(retry) + 2 if retry and retry.isdigit() else 30


def fetch(url, dest, tries=3, max_waits=20):
    tmp = dest.with_suffix(dest.suffix + ".part")
    failures = waits = 0
    while failures < tries:
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            tmp.rename(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 429 and waits < max_waits:      # rate limited: wait, don't give up
                waits += 1
                time.sleep(_rate_limit_wait(e))
                continue
            failures += 1
        except Exception:
            failures += 1
    tmp.unlink(missing_ok=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-glosses", type=int, default=100,
                    help="first N words in WLASL order (= the official WLASL-N subset)")
    ap.add_argument("--glosses", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    ensure_metadata()
    HF_DIR.mkdir(parents=True, exist_ok=True)
    if not SAMPLES.exists():
        print("Downloading Hugging Face sample index ...")
        if not fetch(f"{REPO}/samples.json", SAMPLES):
            raise SystemExit("Could not download samples.json from Hugging Face.")

    wlasl = json.loads(META.read_text())
    order = [g["gloss"] for g in wlasl]
    split_of = {str(i["video_id"]): i.get("split", "train") for g in wlasl for i in g["instances"]}
    if args.glosses:
        wanted = [g for g in order if g in set(args.glosses)]
    else:
        wanted = order[: args.num_glosses]
    wanted_set = set(wanted)

    samples = json.loads(SAMPLES.read_text())["samples"]
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []
    have = {(m["gloss"], m["video_id"]) for m in manifest}

    jobs = []
    for s in samples:
        gloss = s["gloss"]["label"]
        if gloss not in wanted_set:
            continue
        vid = Path(s["filepath"]).stem
        if (gloss, vid) in have:
            continue
        dest = VIDEOS / gloss / f"{vid}.mp4"
        entry = {
            "gloss": gloss, "video_id": vid, "path": str(dest.relative_to(ROOT)),
            "frame_start": 1, "frame_end": -1,          # HF clips are pre-trimmed
            "fps": s.get("metadata", {}).get("frame_rate", 25) or 25,
            "split": split_of.get(vid, "train"), "source": "hf",
        }
        jobs.append((f"{REPO}/{s['filepath']}", dest, entry))

    print(f"{len(wanted)} words selected; {len(jobs)} new clips to download "
          f"({len(manifest)} already in manifest)")
    ok = fail = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {}
        for url, dest, entry in jobs:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                futures[pool.submit(lambda: True)] = entry
            else:
                futures[pool.submit(fetch, url, dest)] = entry
        for n, fut in enumerate(as_completed(futures), 1):
            entry = futures[fut]
            if fut.result():
                manifest.append(entry)
                ok += 1
            else:
                fail += 1
            if n % 200 == 0 or n == len(futures):
                MANIFEST.write_text(json.dumps(manifest, indent=2))   # save as we go
                print(f"  {n}/{len(futures)}  ({ok} ok, {fail} failed)")

    MANIFEST.write_text(json.dumps(manifest, indent=2))
    words = {m["gloss"] for m in manifest}
    print(f"\nDone. {ok} new clips, {fail} failed. "
          f"Manifest: {len(manifest)} clips across {len(words)} words.")


if __name__ == "__main__":
    main()
