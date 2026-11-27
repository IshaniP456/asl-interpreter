# WLASL-300 word model (release)

Same model type, input contract and usage as `../wlasl100/README.md`; only the
vocabulary is bigger. Load it with `ASL_MODEL_DIR=ml/release/wlasl300` or
`load_model("ml/release/wlasl300")`.

Test split: **top-1 50.7%, top-5 76.5%** (random: 0.3%); 188 of 271 scored words
have top-5 >= 80% (see `report.md`). Settings: `--top-n 300 --epochs 150
--hidden 256 --mirror-p 0.5 --dropout 0.4`. Not yet measured live.
