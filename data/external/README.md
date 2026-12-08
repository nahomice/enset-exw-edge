# data/external/

Public datasets (for example banana BBTD/XW drone images or generic plant-disease sets) used for pretraining checks or
sanity tests. One sub-folder per dataset, each with a `SOURCE.txt` containing: name, URL, licence, download date, and
what it is used for. Contents are git-ignored; only this README is committed.

## Landscape / backdrop negatives (Gen-5)

Real outdoor background photos fix the remaining false alarms on distant pale yellow-green hillside pasture and
background tree lines, which procedural hills cannot reproduce. Drop files into this tree:

```
landscapes/
  Soil types/            # present: 1,378 close-up soils (Kaggle, CC0) -> HEALTHY
  Real backdrops/        # TRAIN NEGATIVES: public/CC real outdoor photos
    Pasture/             # pale yellow-green hillside pasture, dry-grass fields
    Hills/               # distant highland ridges / hazy horizon bands
    Forest/              # background tree lines / forest canopy
    Sky/                 # sky, cloud, overcast horizon
  Wide farm test/        # HELD-OUT EVAL ONLY: whole wide-view healthy Enset farms
```

Rules:
- Supported: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`; short side at least ~200 px.
- `Real backdrops/` is split 70/15/15 **by file** (immediate parent folder = category); test tiles are never trained
  on. Record name, URL, licence, and download date in `SOURCE.txt`.
- `Wide farm test/` is eval-only and never trained on; it reports `real_farm_exw_fpr_pct` and the top-band bias.
- Never put the same (or a near-duplicate) photo in both trees, or in `Real backdrops/` test and train.
- Target: >= 50 images per backdrop category and >= 10 distinct healthy-farm wide views.
- If `Real backdrops/` is empty, Gen-5 warns and falls back to the procedural sky/hills/grass distractors.

Run Gen-5 and the band check:

```
python scripts/train_soil_landscape.py --out results/backdrop_hardened_models
python scripts/sample1_band_diagnostics.py
```
