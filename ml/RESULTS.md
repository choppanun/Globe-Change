# Learned urban-change detector: results

Status: data prepared (21 of 24 cities); training and evaluation pending.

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
