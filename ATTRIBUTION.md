# Licences and attribution

## What is licensed how

| Part of the repository | Licence |
|---|---|
| The code under `benchmarks/` and `scripts/`, the reading list (`README.md`), the other documents, `benchmarks/RESULTS.md`, and the figures and result files in `benchmarks/results/` | [CC BY-NC 4.0](LICENSE): free to use, change, and share for non-commercial purposes with credit; a commercial use needs permission. The rows below are the exceptions |
| `benchmarks/results/eo/arrays/berlin_three_osm.npz` | [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/), because it is derived from OpenStreetMap (see below) |
| `benchmarks/results/eo/arrays/berlin_soft_voting_maps.npz` | [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) for its OpenStreetMap-derived land-use reference |
| `references.bib` | Bibliographic metadata from arXiv, Crossref, and DataCite; facts about publications, offered without restriction |

The datasets themselves are not stored in the repository. `benchmarks/data/` is
ignored by git and is filled by the download scripts or by hand, as
[`benchmarks/README.md`](benchmarks/README.md) describes. Each dataset keeps the
terms of its source.

## Data shown in the figures and result files

Figures and saved arrays in `benchmarks/results/` are drawn or derived from the
following data. If you reuse them, keep these credits.

### Sentinel-2 image of Berlin

The true-colour scene behind every Berlin figure (`benchmarks/results/eo/visuals/berlin_*.jpg`)
is a 2048 × 2048 window of Sentinel-2 L2A item `S2C_33UUU_20260626_0_L2A`,
read from the public Sentinel-2 cloud-optimized GeoTIFF archive on AWS.

> Contains modified Copernicus Sentinel data 2026.

The `multispectral_transfer_*` comparisons use additional Sentinel-2 L2A
windows with acquisition dates and item IDs recorded in `multispectral_transfer.json`.
The same Copernicus attribution applies. [Element 84 Earth Search](https://earth-search.aws.element84.com/v1)

### ESA WorldCover

The land-cover reference for the Berlin scene, and the arrays `reference`,
`tree_fraction`, and `built_fraction` in `benchmarks/results/eo/arrays/*.npz`, are
derived from ESA WorldCover 2021 v200 (tile N51E012), which is licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The multispectral transfer comparisons also use WorldCover 2021 v200, with
their reference tiles recorded in `multispectral_transfer.json`.

> © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data
> (2021) processed by ESA WorldCover consortium.

Zanaga, D., et al. (2022). *ESA WorldCover 10 m 2021 v200.*
[doi:10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221)

### OpenStreetMap land use

The land-use polygons in `berlin_land_use.jpg`, and the reference used to score
the industrial, residential, or rest maps (`berlin_three_maps.jpg`,
`eurosat_three_summary.png`, `berlin_voting_three.jpg`, `berlin_voting.png`,
and `eurosat_three_osm.json`), come from OpenStreetMap, downloaded through the
Overpass API on 22 November 2026.

> © OpenStreetMap contributors. Data available under the
> [Open Database License](https://www.openstreetmap.org/copyright).

`benchmarks/results/eo/arrays/berlin_three_osm.npz` holds, for every 64 × 64 pixel
patch of the scene, the share covered by industrial, commercial or retail land
use and by residential land use. It is a database derived from OpenStreetMap
and is therefore offered under the Open Database License 1.0, whatever licence
covers the rest of the repository. The raw polygons are not stored here;
`benchmarks/eo/get_data.py osm` downloads them again.
The three-class reference in `berlin_soft_voting_maps.npz` and its comparison
figure derive from the same OpenStreetMap data.

### EuroSAT

Models of the EuroSAT track are trained on the EuroSAT RGB dataset, which is
built from Sentinel-2 imagery. No EuroSAT image is stored or shown here.

Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel
dataset and deep learning benchmark for land use and land cover classification.
*IEEE Journal of Selected Topics in Applied Earth Observations and Remote
Sensing*, 12(7). [doi:10.1109/JSTARS.2019.2918242](https://doi.org/10.1109/JSTARS.2019.2918242)

### Hyperspectral scenes

The hyperspectral figures show false-colour renderings, label maps, and
predictions for public scenes. The cubes are downloaded separately. The copies
used are those of the
[Hyperspectral Remote Sensing Scenes](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)
collection of the Computational Intelligence Group, University of the Basque
Country.

- **Indian Pines.** AVIRIS sensor (NASA/JPL), 12 June 1992. Baumgardner, M. F.,
  Biehl, L. L., & Landgrebe, D. A. (2015). *220 Band AVIRIS Hyperspectral Image
  Data Set: June 12, 1992 Indian Pine Test Site 3.* Purdue University Research
  Repository. [doi:10.4231/R7RX991C](https://doi.org/10.4231/R7RX991C)
- **Pavia University.** ROSIS sensor; scene provided by Prof. Paolo Gamba,
  Telecommunications and Remote Sensing Laboratory, University of Pavia.
- **Salinas.** AVIRIS sensor (NASA/JPL); the copy used is the
  [Zenodo archive](https://doi.org/10.5281/zenodo.15771735), which credits NASA
  as the original source.
- **Kennedy Space Center.** NASA AVIRIS, March 1996, with vegetation labels
  prepared from land-cover reference data. [NASA description](https://ntrs.nasa.gov/api/citations/20190001630/downloads/20190001630.pdf) ·
  [Renji and Jose archive used for the benchmark](https://doi.org/10.5281/zenodo.22828439)
- **Copies used for the study with ten training draws.** The capacity,
  generalization, and advantage study (`*_advantage.json` and the
  `advantage_*.png` figures) was run on copies of the same three scenes from
  [Zenodo record 23227293](https://doi.org/10.5281/zenodo.23227293), which is
  licensed CC BY 4.0.
- **Indian Pines, standard training and test sets.** `IndianPine.mat` from the
  code released with Hong, D., et al. (2022). SpectralFormer: Rethinking
  hyperspectral image classification with transformers. *IEEE Transactions on
  Geoscience and Remote Sensing*, 60.
  [doi:10.1109/TGRS.2021.3130716](https://doi.org/10.1109/TGRS.2021.3130716)

## Models and published numbers

- The EuroSAT track uses the ResNet-18 weights distributed with
  [torchvision](https://github.com/pytorch/vision) (trained on ImageNet).
- The multispectral comparison uses Xiong et al.’s frozen DOFA ViT-Base
  backbone. The code revision, weight revision, and checkpoint digest are
  recorded with the results. [DOFA](https://arxiv.org/abs/2403.15356)
- Published accuracies quoted for comparison are from Roy et al., *HybridSN*
  ([arXiv:1902.06701](https://arxiv.org/abs/1902.06701)) and from Hong et al.,
  *SpectralFormer* ([arXiv:2107.02988](https://arxiv.org/abs/2107.02988)).
  `benchmarks/RESULTS.md` says where each number was read.
- The cubic closure of the two-scale Lorenz-96 model and the two parameters of
  its red noise, quoted for comparison in
  `benchmarks/results/climate/json/parameterization_lorenz96_published.json` and
  drawn in the figure of the same name, are from Arnold, H. M., Moroz, I. M.,
  and Palmer, T. N. (2013). Stochastic parametrizations and model uncertainty
  in the Lorenz '96 system. *Philosophical Transactions of the Royal Society
  A*, 371, 20110479.
  [doi:10.1098/rsta.2011.0479](https://doi.org/10.1098/rsta.2011.0479).
  They were read from the authors' preprint (Figure 2 and Table 2).
- Method implementations cite their sources in the scripts and in
  [`benchmarks/README.md`](benchmarks/README.md). The DOFA benchmark fetches
  the authors' implementation into the local data cache under its upstream
  licence. [DOFA source](https://github.com/zhu-xlab/DOFA)
