# Picker route transfer from shelf coordinates to registered aisles

Extract the entire archive and run from this directory using Python 3.12:

    python -m pip install -r requirements.txt
    python run.py

The pipeline regenerates all numerical outputs and both figures from the four unchanged source CSVs, the SVG and the level-one CAD label extract. It checks all serialized permutations against picking records and independently recalculates shortest-path costs. The optional reconstruction below rebuilds the CAD extract from the original drawing. No network request is made by the analysis.

## Inputs and optional CAD verification

The original source is Mendeley Data v1, DOI 10.17632/pf2w725pw3.1 (CC BY 4.0). See SOURCE_HASHES.json and SOURCE_LICENSE_ATTRIBUTION.txt. Use the SVG file paths for geometry. Display pixels have different horizontal and vertical scales. The additional upper manual-shelf drawing is supplied for comparison. Coordinates measured in the archived CSVs require calibration before interpretation in metres.

The original drawing is AutoCAD 2018 format. With GNU LibreDWG 0.13.4 and ezdxf installed, run:

    dwg2dxf -o layout.dxf "routing_layout/Full layout.dwg"
    python cad_extract.py layout.dxf

The script checks inch insertion units, filters the upper-left level-one model-space plan and extracts rack codes from the dimension layer. The main analysis uses the supplied extract and has no CAD conversion dependency.

## Reading the outputs

- layout_waves.csv contains the two endpoint costs for each geometry and candidate, nominal lengths, and the minimum fractional improvement per geometry (pg, planar; gg, graph; jg, both; ag, projected points without aisle restrictions). p05 and p20 use the planar metric. g05 and g20 use the graph. The reference is the nominal graph nearest-neighbor order for that wave.
- layout_tours.jsonl preserves first-appearance shelf points, projected service points and the five permutations. Distinct shelf stops may share a service point. Source-first travel is an exploratory cost for first occurrences and does not measure observed walking.
- layout_summary.json stores portfolio totals, transfer counts, cluster intervals, exact benchmark checks and cohort sensitivity. layout_verification.json records direct Dijkstra repricing and the piecewise alternative registration.
- layout_access.csv and layout_edges.csv reconstruct the routing graph. cad_level1_labels.csv contains labelled CAD text insertion points. registration.json records the unit conversion and alternate-grid-line prediction errors.
- wave_audit.csv plus raw_line_audit.csv and harmonized_line_audit.csv document all data exclusions. Negative gains indicate losses. Thresholds use a numerical tolerance of 1e-10.
- layout_exact_joint.csv and layout_exact_nominal.csv give each small-instance exact comparison.

Nominal graph costs are CAD-estimated metres. The interval multiplier reflects directional cost stress. Walking times, observed warehouse practice and labour savings are outside the experiment.

This repository snapshot includes the four operational tables, the level-one SVG, the CAD label extract and reference summaries. Obtain the original DWG, source notebook and additional layout from the Mendeley DOI above when independently reconstructing the label extract. The anonymous journal supplement includes those original files.
