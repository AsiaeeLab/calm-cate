This directory vendors and adapts code from **HTCE-learners**:

- Repository: `ioanabica/HTCE-learners`
- Commit: `65e0773dee0c712d0b87d5d77478462230d57f79`
- License: MIT (see `code/src/third_party/htce/LICENSE`)

Changes from upstream are limited to:
- Adjusted imports to be namespace-safe under `src.third_party.htce`.
- Centralized torch device selection via `MOSAIC_DEVICE` (PID→GPU mapping).

