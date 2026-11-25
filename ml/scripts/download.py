"""Stage 2a: download a subset of WLASL clips.

WLASL is a public, pre-labeled dataset: a metadata file maps each ASL word
("gloss") to a list of video instances (a URL + the frame span that contains
the sign + a train/val/test split). We select a subset of glosses, download
their clips with yt-dlp, and write a manifest the extractor reads next.

Usage:
  python download.py --num-glosses 10 --max-per-gloss 12
  python download.py --glosses hello book computer --max-per-gloss 15

Dead links are expected (the dataset is from 2020); we skip and keep going.
"""

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
META = DATA / "WLASL_v0.3.json"
VIDEOS = DATA / "videos"
MANIFEST = DATA / "manifest.json"
META_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"


def ensure_metadata():
    if META.exists():
        return
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"Downloading WLASL metadata -> {META}")
    try:
        urllib.request.urlretrieve(META_URL, META)
    except Exception as e:
        sys.exit(
            f"Could not fetch WLASL metadata automatically ({e}).\n"
            f"Please download {META_URL} and save it to {META}, then re-run."
        )


def pick_glosses(data, num, names):
    if names:
        chosen = [g for g in data if g["gloss"] in set(names)]
        missing = set(names) - {g["gloss"] for g in chosen}
        if missing:
            print(f"Warning: not in dataset: {sorted(missing)}")
    else:
        chosen = sorted(data, key=lambda g: len(g["instances"]), reverse=True)[:num]
    return chosen


def download_instance(url, out_base):
    """Download one clip. out_base is a path without extension. Returns the file or None."""
    out_tmpl = str(out_base) + ".%(ext)s"
    cmd = [
        sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "--no-playlist",
        "-f", "mp4/best", "--remux-video", "mp4",
        "-o", out_tmpl, url,
    ]
    try:
        subprocess.run(cmd, check=True, timeout=180,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    hit = out_base.with_suffix(".mp4")
    if hit.exists():
        return hit
    # fall back to whatever extension landed
    for f in out_base.parent.glob(out_base.name + ".*"):
        return f
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-glosses", type=int, default=10)
    ap.add_argument("--glosses", nargs="*", default=None)
    ap.add_argument("--max-per-gloss", type=int, default=12)
    args = ap.parse_args()

    ensure_metadata()
    data = json.loads(META.read_text())
    chosen = pick_glosses(data, args.num_glosses, args.glosses)
    print(f"Selected {len(chosen)} glosses: {[g['gloss'] for g in chosen]}")

    # Resume support: keep anything already in the manifest.
    manifest = []
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
    have = {(m["gloss"], m["video_id"]) for m in manifest}

    ok, fail = 0, 0
    for g in chosen:
        gloss = g["gloss"]
        out_dir = VIDEOS / gloss
        out_dir.mkdir(parents=True, exist_ok=True)
        for inst in g["instances"][: args.max_per_gloss]:
            vid = str(inst["video_id"])
            if (gloss, vid) in have:
                continue
            path = download_instance(inst["url"], out_dir / vid)
            if path is None:
                fail += 1
                continue
            manifest.append({
                "gloss": gloss,
                "video_id": vid,
                "path": str(path.relative_to(ROOT)),
                "frame_start": inst.get("frame_start", 1),
                "frame_end": inst.get("frame_end", -1),
                "fps": inst.get("fps", 25),
                "split": inst.get("split", "train"),
            })
            ok += 1
            print(f"  [{ok} ok / {fail} fail] {gloss}/{vid}")
            MANIFEST.write_text(json.dumps(manifest, indent=2))  # save incrementally

    MANIFEST.write_text(json.dumps(manifest, indent=2))
    glosses_with_data = sorted({m["gloss"] for m in manifest})
    print(f"\nDone. {ok} new clips downloaded, {fail} failed.")
    print(f"Manifest now has {len(manifest)} clips across {len(glosses_with_data)} glosses.")


if __name__ == "__main__":
    main()
