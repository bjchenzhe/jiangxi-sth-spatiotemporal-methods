# Pre-Upload Data Privacy Checklist (GitHub / Zenodo / OSF)

Before pushing this folder to any public repository, verify every item below:

- [ ] Only `.py`, `.R`, `README.md`, `LICENSE`, and `.gitignore` files are staged (`git status`).
- [ ] **Zero** `.csv`, `.xlsx`, `.rds`, `.RData`, `.shp`, `.gpkg`, or `.tif` files exist inside the repository directory.
- [ ] Hardcoded file paths pointing to your local machine (e.g., `<LOCAL_HOME>\...`) are removed or parameterized via CLI arguments.
- [ ] Real township names, administrative codes (PACs), exact survey counts, or confidential report titles do **not** appear in code comments or unit tests.
- [ ] `python methods_core_pipeline.py --demo` passes cleanly using only synthetic random numbers generated in memory.
- [ ] Once pushed, copy the public repository URL (and Zenodo DOI, if archived) into `Data and code availability` of `01_Manuscript_Main_SOH.docx`.
