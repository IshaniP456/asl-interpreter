# WLASL-300 word model, v2 (release)

Same model type and input contract as `../wlasl100/README.md` (v2: shape +
movement), with a 300-word vocabulary. Load it with
`ASL_MODEL_DIR=ml/release/wlasl300`.

Test split: **top-1 56.3%, top-5 78.6%** (v1 was 50.7% / 76.5%; random: 0.3%).
193 of 271 scored words have top-5 >= 80% (see `report.md`). Settings:
`--features v2 --top-n 300 --epochs 150 --hidden 256 --mirror-p 0.5 --dropout 0.4`.
