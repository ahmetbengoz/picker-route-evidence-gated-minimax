# Certified picker route improvement

Computational supplement for **Certifying Picker Route Improvements under Data and Distance Model Uncertainty**.

This repository contains the verified v2.0.0 computational study. The journal receives a separate anonymous reviewer package. All four original source CSVs needed to run it are included, unchanged. No download is necessary. Dataset DOI: https://doi.org/10.17632/pf2w725pw3.1 (CC BY 4.0; original authorship and attribution in SOURCE_LICENSE_ATTRIBUTION.txt).

## Reproduce from a fresh extraction

    python -m pip install -r requirements.txt
    python analysis.py
    python exact_validation.py
    python plot_figures.py
    python verify.py

Run in that order. The scripts locate input files relative to their own location and create outputs/ and figures/. A normal run takes under a minute on the verification machine; runtime varies. Shipped output files are reference results and are replaced when rerun.

## Expected results

- 9,707 generated source picking waves; 5,251 primary waves.
- 38,846 order rows use an explicitly declared size-code harmonization. It is an analytical assumption, not a confirmed source correction. Raw and harmonized line audits are both provided.
- Nominal 2-opt: 7.3556073115% aggregate nominal reduction, 1,303 reversals within the continuous alpha interval.
- Two-start baseline-relative minimax: 2,239 waves accepted at 1%, 5.3874812125% aggregate nominal reduction, no reversal for the three anchors and alpha in [0.5, 2].
- Exact nominal DP: 250 stratified instances; nominal 2-opt matches 230 optima.
- Exhaustive robust enumeration: 100 stratified instances with up to 8 horizontal stops; two-start local search matches the exact robust objective in 97.

The baseline is a constructed deterministic NN route. Costs are horizontal weighted Manhattan coordinate proxies. They do not establish physical aisle feasibility, measured walking time, field savings or financial returns. Shelf height is not treated as travel between floors. All percentages are relative to the stated reference.

## Files

- analysis.py: source reconciliation, explicit size mapping, reachable shelf eligibility, XY coalescing, conventional and minimax routes, continuous interval endpoint certificate, handling headroom, date bootstrap and sensitivity tables.
- exact_validation.py: independently reconstructs all saved primary tours from source; exact nominal DP and exhaustive robust benchmarks.
- plot_figures.py: three main and two supplementary figures, in PNG and vector PDF.
- verify.py: source hashes and numeric invariants.
- outputs/wave_audit.csv: every order-side wave including those absent from generated picking records.
- outputs/raw_line_audit.csv and harmonized_line_audit.csv: item-size-level quantity comparisons; no silent size imputation.
- outputs/route_decisions.csv: every evaluated fully mapped multi-stop wave, with primary-cohort flags and costs.
- outputs/primary_tours.jsonl: actual visit sequences, XY points, reference and candidate endpoint costs for all primary waves.
- outputs/exact_nominal.csv and exact_robust.csv: exact benchmark instances and gaps.
- outputs/summary.json and data_audit.json: manuscript results and input checksums.

The minimax objective compares each candidate with a fixed NN baseline under the same model. It is not classical regret relative to a scenario-optimal route. Six endpoint checks certify the continuous interval because each fixed tour cost is affine in alpha. The full proof and the nontravel budget derivation are given in the manuscript and supplementary methods.

## Reuse

Analytical scripts are available under the MIT license in LICENSE. Original source data remain CC BY 4.0. For double-anonymous review, use the separate anonymized supplement supplied with the manuscript. This public repository identifies the software author.

## Version and citation

Current software version: **2.0.0**.

- Version-specific archive DOI: **https://doi.org/10.5281/zenodo.24724800**
- Current release: https://github.com/ahmetbengoz/picker-route-evidence-gated-minimax/releases/tag/v2.0.0
- Earlier archive DOI 10.5281/zenodo.24723897 reproduces the previous 27-scenario model, **not** the present 5,251-wave study. It remains a historical version and must not be cited as the archive for the current results.
- Source data DOI remains 10.17632/pf2w725pw3.1.

Large reference CSV and JSONL outputs are stored as lossless gzip files. The readers support both compressed and uncompressed files. Running analysis.py regenerates ordinary CSV/JSONL outputs. Timing metadata are machine dependent.

See CITATION.cff for authorship and citation metadata. The assigned version-specific DOI reproduces the v2.0.0 results.
