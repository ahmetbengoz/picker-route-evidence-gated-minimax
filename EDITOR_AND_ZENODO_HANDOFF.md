# Editor-only DOI and Zenodo handoff

## Before publishing the release

1. Ensure every file in this repository ZIP has been uploaded to GitHub, including all FOUR source CSVs, all original Python scripts, outputs, figures, CITATION.cff, and the attribution file.
2. Verify GitHub Actions workflow `Verify source hashes and archived computations` passes on the exact commit.
3. In Zenodo > Settings > GitHub, click Sync now and set this exact repository to ON before publishing a GitHub release.
4. Make a GitHub release `v1.0.0` targeting the verified main commit, with notes from RELEASE_NOTES_TEMPLATE.md. Do not mark as a pre-release.
5. Open the Zenodo release, check the archived repository contents and creator metadata, and copy its ACTUAL version-specific DOI. Do not guess it.
6. Provide the DOI to the co-authoring assistant to update the EDITOR-ONLY cover letter and title-page metadata, and README if desired.

## Double-blind manuscript policy

GitHub and Zenodo URLs visibly identify the author. Do not add them in the anonymous manuscript or its anonymized supplementary ZIP. The complete anonymized replication ZIP is sent separately and does not rely on author-attributed archives. The editor-only cover letter can supply the authentic DOI after publication.

## Original data ownership and licensing

The four source CSVs originate from Rodrigo Furlan de Assis' open dataset, DOI 10.17632/pf2w725pw3.1, under CC BY 4.0. They are NOT licensed by this repository's MIT software license. See SOURCE_LICENSE_ATTRIBUTION.txt.
