# Learned urban-change detector: results

Status: trained and evaluated once on the 9 test cities. On the test cities the model
scores F1 0.45 against 0.12 for the ΔNDBI baseline (pooled, valid pixels only).

## Data provenance

- **Dataset:** OSCD (Daudt et al., IGARSS 2018), 24 city pairs, official split by label
  archive: 14 train, 10 test. Downloaded with TorchGeo's URLs and checksums; all three MD5s
  match. The train-labels host moved from `partage.mines-telecom.fr` (certificate no longer
  valid) to `partage.imt.fr`, which serves the same file.
- **Approach A (L2A re-fetch) is viable.** All 24 cities are georeferenced (`imgs_1/*.tif`,
  EPSG:4326) and have `dates.txt`. The change maps (`cm/cm.png`) share the `imgs_1` 10 m-band
  grid exactly, so they can be warped onto our UTM grid. Planetary Computer has L2A for the
  exact acquisition day in every 2015 case checked.
- **Bands:** B02, B03, B04, B08, B11, B12 as L2A reflectance (BOA offset handled per scene),
  on the UTM grid of each city's centroid, 10 m, loaded with the app's own loader.

### Cities used

`make ml-data` built 21 of 24 cities: **12 train, 9 test**. Each uses the exact OSCD
acquisition day except where noted in the `.npz` metadata.

| Dropped | Split | Reason |
|---|---|---|
| beihai | train | after: no L2A scene ≤ 20 % invalid within ±3 days |
| bordeaux | train | after: no L2A scene ≤ 20 % invalid within ±3 days |
| rio | test | after: no L2A scene ≤ 20 % invalid within ±3 days |

**Alignment check.** The share of change pixels after warping matches OSCD's own labels
closely (Dubai 9.94 % vs 9.92 %, Paris 0.28 % vs 0.29 %, Cupertino 2.36 % vs 2.37 %), and
label outlines sit on new buildings in the L2A imagery (checked visually for Abu Dhabi and
Águas Claras).

**Cloud-mask losses.** Pixels flagged invalid by SCL in either date are excluded from
training and from every metric, exactly as the app excludes them from its change maps.
Sen2Cor's older (02.xx) processing flags some bright buildings as cloud, so this removes
**5.6 % of all change pixels** overall: up to 12–17 % in Abu Dhabi, Pisa, Cupertino, Norcia
and Paris. All scores below are therefore on valid pixels only.

## Training

`make train` (`gc_ml/train.py`), about 4 minutes on an Apple-silicon GPU (MPS).

- **Model:** FC-Siam-diff, 5 levels (16-256 channels), 1.9 M parameters. The encoder is shared
  by both dates; the decoder sees |enc(before) − enc(after)|, so swapping dates gives the
  same output. Any H × W works (no tiling needed for OSCD-sized cities).
- **Data:** the 12 train cities minus 2 held out for validation (Hong Kong, Rennes), so 10
  for training. Random 128 × 128 patches (about twice the training area per epoch), flips and
  90° rotations, per-band normalisation from the training pixels, NaN → band mean.
- **Loss:** BCE with a positive-class weight, plus soft Dice, both only over valid labelled
  pixels. AdamW, lr 1e-3 with cosine decay, batch 16, 40 epochs, seed 42.
- **Selection (validation only):** the checkpoint and threshold with the best F1 on the two
  validation cities, threshold searched over 0.05-0.95.
- **Two runs, one change.** With the class weight at the full negatives/positives ratio
  (46.6), validation peaked at F1 0.471 (epoch 9), but from epoch 10 its best threshold sat
  at the top of the grid (0.95): the model over-predicted change. With √ratio (6.8),
  validation peaked at 0.473 (epoch 2, threshold 0.60), inside the grid. The second run is
  the shipped one (`urban.json` records it). Only validation numbers were used to choose.
- **Caveat:** validation F1 swings by ±0.05 between epochs and both runs reach their best
  early, so with 10 small training cities the model is data-limited and checkpoint choice
  on 2 cities is noisy. More epochs didn't help: training loss kept falling while
  validation F1 drifted down.
- **Export:** ONNX (opset 17) with normalisation and the NaN fill inside the graph; inputs
  `before`/`after` in reflectance, output `prob`. onnxruntime matches PyTorch to 3e-6 on a
  whole validation city, clouds included.

## Test results

<!-- results:start -->
Test cities: 9 (brasilia, chongqing, dubai, lasvegas, milano, montpellier, norcia, saclay_w, valencia). Scored on pixels valid on both dates; pooled over all test pixels.

| Method | Threshold (chosen on) | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| FC-Siam-diff (ONNX) | p ≥ 0.60 (validation) | 0.351 | 0.621 | 0.448 | 0.289 |
| ΔNDBI baseline | Δ ≥ 0.10 (train) | 0.088 | 0.166 | 0.115 | 0.061 |

| City | Change share | F1 model | F1 ΔNDBI |
|---|---|---|---|
| brasilia | 2.6% | 0.407 | 0.029 |
| chongqing | 6.7% | 0.350 | 0.248 |
| dubai | 9.9% | 0.538 | 0.152 |
| lasvegas | 7.7% | 0.650 | 0.250 |
| milano | 0.9% | 0.343 | 0.030 |
| montpellier | 6.8% | 0.736 | 0.134 |
| norcia | 1.2% | 0.300 | 0.020 |
| saclay_w | 1.1% | 0.158 | 0.011 |
| valencia | 0.4% | 0.014 | 0.010 |

Examples (`ml/artifacts/examples/`, git-ignored): best model F1 = montpellier, median model F1 = chongqing, worst model F1 = valencia.
<!-- results:end -->


### Reading

- **The model is clearly better than the index baseline,** on every test city and roughly
  4× in pooled F1. ΔNDBI mostly fires on noise: bright roofs, bare fields and road edges all
  shift NDBI between dates, so its tuned threshold gets neither precision nor recall.
- **Where it works:** large, compact construction on previously open ground. Montpellier
  (F1 0.74: a new rail/motorway corridor and housing blocks), Las Vegas (0.65), Dubai (0.54).
- **Where it fails:**
  - **Agricultural change reads as urban change.** In Valencia (0.4 % labelled change) it
    marks large areas of fields whose crops changed between dates, so precision collapses
    (F1 0.01). Expect the same on peri-urban farmland in the app.
  - **Missed construction.** In Chongqing it finds the outlines of most new sites but under-
    segments them, so recall is low (F1 0.35). Saclay-W and Norcia (F1 0.16 and 0.30) have
    small, scattered changes that 10 m pixels barely resolve.
- **Recall over precision.** Pooled recall 0.62, precision 0.35: in the app, expect real new
  construction to be flagged along with false alarms that are mostly fields.
- **Not comparable to the OSCD paper.** Daudt et al. trained on all 13 L1C bands with
  OSCD's original pixels, scored all pixels and had all 14 training cities. This is 6 L2A
  bands on a re-fetched grid, minus cloud-flagged pixels, with 10 training cities. The
  numbers here describe what the app will actually run.
- **Test cities were scored once,** after the model and both thresholds were fixed.
  (`make eval` was run a second time only to fix a figure caption; the numbers were
  identical.)
