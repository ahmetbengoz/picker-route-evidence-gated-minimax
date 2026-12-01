# Evidence-gated robust picker-route improvement with WMS-derived data

Reproducibility repository for the independent research manuscript:

**When Is Picker-Route Improvement Reliable? An Evidence-Gated Minimax Study Using WMS-Derived Warehouse Data**

## What the repository contains

This research studies when a change to a modeled warehouse picker route remains beneficial under a defined set of 27 alternative coordinate-distance assumptions. It is not a study of actual measured picker travel times, labor-cost savings or field-validated warehouse walking paths.

The operational workload originated from a footwear-manufacturing warehouse WMS dataset published on Mendeley Data (DOI: [10.17632/pf2w725pw3.1](https://doi.org/10.17632/pf2w725pw3.1)). This public dataset has been anonymized/transformed by its source authors. The four input CSVs redistributed in `source/` are **unaltered original files**; see `SOURCE_LICENSE_ATTRIBUTION.txt` for attribution and CC BY 4.0 licensing details. This repository does **not** claim ownership of the source data.

## Files

- `source/Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company/`: four source CSVs needed for reproducing the computation
- `reproduce_robust_routes.py`: source checks, cohort definitions, nearest-neighbor and 2-opt routes
- `robust_ensemble.py`: the 27-model minimax decision procedure and gate
- `exact_small.py`: exact Held–Karp benchmark for a selected subset of 250 small waves
- `plot_figures.py`: generates all four plots from outputs
- `requirements.txt`: runtime dependencies
- `outputs/`: full machine-readable decision outputs and audit reports
- `figures/`: plots reproduced from the outputs

## Run (from repository root)

```bash
python -m pip install -r requirements.txt
python reproduce_robust_routes.py
python robust_ensemble.py
python exact_small.py
python plot_figures.py
```

Run the scripts **in this order**. They write numeric results to `outputs/` and figures to `figures/`. They may take significant CPU time, particularly the 27-model minimax analysis.

## Deterministic results to check

- Strict evidence cohort: **5,327** picking waves
- Nominal coordinate-distance reduction, NN to NN+2-opt: **7.2970%**
- Ungated minimax nominal reduction: **4.2988%**
- Minimax with ≥1% worst-case gate: **1,849 waves (34.71%)** and **3.9835%** nominal reduction
- Nominal NN+2-opt route worsens under at least one of the tested scenarios for **1,662 waves**
- Exact DP comparison: NN+2-opt equals optimum for **234 of 250** sampled small-wave cases

**These values are model calculations**. The sensitivity grid is a chosen stress-test set, not a probability model or estimate of real cost savings. Use the complete reports and code for interpretation.

## Anonymized journal review

The public repository, GitHub releases and Zenodo records reveal the software creator. For a double-blind submission, supply the anonymous `GJES_Replication_2026.zip` separately to the journal, rather than citing this author-identified repository in the anonymous manuscript.

## Version-specific archive DOI

The complete, independently verified source/data/outputs release is **v1.0.1**:

- GitHub release: https://github.com/ahmetbengoz/picker-route-evidence-gated-minimax/releases/tag/v1.0.1
- Zenodo version-specific DOI: **https://doi.org/10.5281/zenodo.24723897**
- Source of original operational data (separate authors and license): https://doi.org/10.17632/pf2w725pw3.1

The earlier tag `v.1.0.0` was created before the full research files were deposited and must **not** be cited as the reproducible research release. The v1.0.1 tag and Zenodo deposit retain the archived content; this README update only adds the resolved DOI to the moving `main` branch.

**Double-blind submission:** this public repository and its Zenodo record reveal the researcher's identity. The anonymous manuscript and reviewer supplement deliberately omit their URLs; the editorial cover letter can privately provide them.


## Licensing

The original data are licensed by their source authors under **CC BY 4.0**, with attribution in `SOURCE_LICENSE_ATTRIBUTION.txt`. The analytical scripts can be released under MIT (see `LICENSE`), while retaining the source data's separate CC BY obligations.

## Continuous integration

The GitHub Actions workflow `verify-reproduction.yml` checks the original input SHA-256 hashes, basic output invariants and Python syntax on push. The optional `full_reproduction` workflow-dispatch input reruns the CPU-intensive experiment. It does not interpret modeled distances as measured walking time.
