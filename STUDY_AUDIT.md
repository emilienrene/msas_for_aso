# DAE11 manuscript code review

Paper entry points (run from the repository root):

- Optimization: `bash studies/optimization/run_drela_dae11_one_point.sh`
- Seed figures: `SEED_STUDY_NAME=dae11 SEED_STUDY_CASE=constrained PLOT=25 python3 studies/optimization/plot_seed_matrix_summary.py`
- CFD matrix: `CFD_GEOMETRIES=/path/to/geometries CFD_ONLY=1 python3 studies/optimization/plot_seed_matrix_summary.py`
- Landscape: `python3 studies/objective_landscape/parsec_surface_evolution.py --plot-only /path/to/folder-containing-snapshots-csv`

The CFD scanner consumes external results; this is not a CFD solver. Supply the DAE11 reference geometry and rAIFoil installation for airfoil evaluation. The landscape has an explicit bounds-file override; ordinary PARSEC runs use constrained bounds.

## Archived scripts

Run archived scripts from the repository root. The inverse fits, older Cd and lift utilities, point studies, geometry collector and obsolete optimizer-side B-spline copy live under `archive/`. The active B-spline implementation is `parameterizations/bspline.py`.

Keep `run_plot.py` for live monitoring. Optional workflows still call `archive/run_cd2.py` (multipoint), `archive/run_check_gen0_feasibility.py` (zero-pool fallback), and `archive/studies/plot_matrix_5x5.py` (single-run plotting).
