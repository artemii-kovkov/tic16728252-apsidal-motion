# Apsidal motion in the eclipsing binary TIC 16728252

Code and measurements for the research note
**"Apsidal Motion in the Eccentric Eclipsing Binary TIC 16728252 from TESS and Gaia Photometry"**
(A. Kovkov; text in `paper/`).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25212285.svg)](https://doi.org/10.5281/zenodo.25212285)

Archived version: Kovkov, A. (2026), *Apsidal motion in the eccentric eclipsing binary TIC 16728252: code and measurements*, v1.0.0, Zenodo, [doi:10.5281/zenodo.25212285](https://doi.org/10.5281/zenodo.25212285). Author ORCID: [0009-0008-0584-1470](https://orcid.org/0009-0008-0584-1470).

The analysis code was developed with the assistance of an AI model (Claude, Anthropic) under the author's direction. The author checked every step.

## Main result

| Quantity | Value |
|---|---|
| Orbital period | 4.852403 d |
| Eccentricity e | 0.19 ± 0.02 |
| d(e cos ω)/dt | +0.0050 ± 0.0002 yr⁻¹ (all model variants) |
| dω/dt | 1.8 ± 0.2 (stat) ± 0.4 (sys) deg yr⁻¹ |
| Apsidal period U | ≈ 200 yr (160–270 yr, 1σ) |
| Gaia DR3 check (2016.2) | e cos ω = −0.130 (+0.006/−0.013), consistent with the TESS trend |

## Reproducing the analysis

Requirements: Python 3.12, with `pip install -r requirements.txt`. The data are downloaded automatically from MAST (TESS) and the ESA Gaia archive.

### TIC 16728252 analysis
Run the scripts in this order:

| Script | Purpose |
|---|---|
| `08_eclipse_timing.py` | Eclipse times and O−C |
| `09_fold_view.py` | Folded light curves, sector by sector |
| `10_orbit_shape.py` | Quick e, ω estimate from eclipse phase and widths |
| `ebmodel.py` | Eclipse model. Self-test: `python ebmodel.py` compares against the exact disk-overlap area |
| `11_fit_model.py` | Joint physical fit with jackknife errors → `tic16728252_fit.csv` |
| `13_robustness.py` | Seven model variants → `tic16728252_robustness.csv` |
| `14_gaia_check.py` | Independent check with Gaia DR3 epoch photometry |
| `15_theory.py` | Expected classical and GR apsidal rate |
| `16_on_target.py` | Contamination, centroid and nearby-star check |
| `17_model_crosscheck.py` | Cross-check of `ebmodel.py` against batman, and integration convergence (needs `pip install batman-package setuptools`) |
| `12_paper_figure.py` | Figure 1 |

### Discovery pipeline (how the star was found)
| Script | Purpose |
|---|---|
| `01_test_pi_men.py` | Method check on the known planet π Men c |
| `02_download_features.py` | Download TESS Sector 14 light curves and compute features. Needs `sector14_lc.sh` from MAST: https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_14_lc.sh |
| `03_find_anomalies.py` | Isolation Forest anomaly ranking |
| `04_classify_dips.py` | Dip-event periodicity classifier |
| `05_gallery.py` | Candidate galleries |
| `06_catalog_check.py` | SIMBAD, VSX and TESS-EB cross-match |
| `07_zoom.py` | Background and centroid vetting |

## Data products
| File | Content |
|---|---|
| `tic16728252_timing.csv` | Mid-eclipse times |
| `tic16728252_fit.csv` | Per-sector e cos ω, e sin ω, e and ω |
| `tic16728252_robustness.csv` | Results of the model variants |
| `gaia_epoch_16728252.csv` | Gaia DR3 epoch photometry |

## Licence
MIT (see `LICENSE`).
