# WLASL-2000 word model (release, stretch goal)

Same model type, input contract and usage as `../wlasl100/README.md`, trained on
all 1,992 WLASL words available on Hugging Face (12,153 clips, a median of 6 per
word). Load it with `ASL_MODEL_DIR=ml/release/wlasl2000`.

Test split: **top-1 24.3%, top-5 54.1%** (random: 0.05%); 598 of 1,204 scored
words have top-5 >= 80%. This is in line with the original WLASL paper's
pose-based baseline (about 23% top-1). More clips per word (e.g. ASL Citizen,
license permitting) is the main way to raise it. Not yet measured live.
