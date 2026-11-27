# Spatiotemporal Soil-Transmitted Helminth Validation Methods (Code-Only Release)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Methodological reference code supporting the manuscript submitted to ***Science in One Health***:

> **Spatiotemporal evolution, residual hotspots, and environmental-modeling limits of soil-transmitted helminth infections in Jiangxi Province, China (1989–2025): implications for One Health surveillance**  
> Zhe Chen†, Qiang Liu†, Wei-ming Lan, Ting-ting Qiu, Sheng Ding, Jun Ge\* (`†` Equal contribution; `\*` Corresponding author)  
> *Jiangxi Provincial Institute of Parasitic Diseases, Nanchang 330046, China*

---

## 1. Data Privacy & Governance Notice

- **Zero real survey data are included in this repository.** Individual-level parasitological records and original township surveillance files contain protected participant health information and are restricted under institutional data-governance and ethics policies (original 2025 field survey approval: National Institute of Parasitic Diseases Ethics Committee No. `2025-003`; retrospective four-wave secondary-analysis waiver: Medical Ethics Committee of the Jiangxi Provincial Institute of Parasitic Diseases No. `2025-014`).
- **De-identified aggregate outputs** (spatial autocorrelation metrics, cluster overlap summaries, OLS coefficients, and conditional validation tables) are provided in the manuscript's **Supplementary Material**.
- **This repository releases method-only computational code** paired with a synthetic random data generator (`--demo`) so reviewers and researchers can inspect and verify every transformation, kernel weighting routine, and leakage-free validation loop without accessing restricted surveillance records.

---

## 2. Methodological Scope & Manuscript Mapping

| Module / Function | Manuscript Section | Core Implementation |
| --- | --- | --- |
| `arcsine_sqrt_transform()`, `inverse_arcsine_sqrt_pct()` | Sections 2.3 & 2.5 | Arcsine square-root response transformation and `[0, π/2]` domain-clipped back-transformation to percentage points (pp) |
| `fit_ols_ridge()`, `predict_ols()` | Sections 2.3 & 2.5 | Global baseline regression with categorical survey-year fixed effects (grouped CV) or continuous decade term (LOYO) |
| `gtwr_weights()`, `gtwr_aicc()`, `select_gtwr_bandwidth()`, `predict_gtwr()` | Sections 2.3 & 2.6 | Gaussian spatiotemporal kernel weighting and training-only joint spatial–temporal bandwidth search minimizing AICc |
| `run_demo()` (PAC-grouped loop) | Section 2.5 | Leakage-free 5-fold township (PAC)-grouped cross-validation with training-only feature z-standardization and time-only baseline |
| `run_demo()` (LOYO loop) | Section 2.5 | Wave-isolated leave-one-year-out (LOYO) validation separating temporal extrapolation from spatial interpolation |

---

## 3. Software Environment (Section 2.6)

The full study pipeline was executed in:
- **GIS preprocessing:** QGIS 4.2.1 (EPSG:4326 and UTM Zone 50N EPSG:32650)
- **R 4.6.1 (autocorrelation, scan statistics, SAR/SEM):** `sf` 1.1-2, `spdep` 1.4-2, `rsatscan` 1.0.10 (with SaTScan 10.3.3), `rflexscan` 1.2.0, `igraph` 2.3.3, `spatialreg` 1.3-6, `lmtest` 0.9-40, `sandwich` 3.1-3
- **Python 3.12.14 (GWR, GTWR, structured validation):** `mgwr` 2.2.1, `libpysal` 4.15.0, `esda` 2.10.0, `statsmodels` 0.14.6, `scikit-learn` 1.9.0, `numpy`

---

## 4. Quick Verification (Synthetic Toy Data Only)

The demonstration script requires only `numpy` (Python ≥ 3.8) and generates synthetic multi-wave records entirely in memory:

```bash
pip install -r requirements.txt
python methods_core_pipeline.py --demo
```

Example output compares `Time-only`, `OLS`, and `GTWR` on percentage-point RMSE and predictive $R^2$ under both PAC-grouped 5-fold validation and wave-isolated LOYO validation.

---

## 5. Repository Structure

```text
.
├── .gitignore                  # Strict blocklist preventing accidental data/GIS uploads
├── CITATION.cff                # Machine-readable GitHub citation metadata
├── DATA_PRIVACY_CHECKLIST.md   # Pre-publication privacy verification checklist
├── LICENSE                     # MIT License
├── README.md                   # Documentation and manuscript mapping
├── methods_core_pipeline.py    # Method-only Python implementation + synthetic --demo
└── requirements.txt            # Python package specifications
```

---

## 6. Citation & License

If you adapt this validation workflow, please cite the accompanying manuscript upon publication or use GitHub's **"Cite this repository"** button (generated from `CITATION.cff`). Code is released under the [MIT License](LICENSE).
