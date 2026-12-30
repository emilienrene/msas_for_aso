# DAE11 manuscript code review

Paper entry points (run from the repository root):

- Optimization: `bash studies/optimization/run_drela_dae11_one_point.sh`
- Seed figures: `SEED_STUDY_NAME=dae11 SEED_STUDY_CASE=constrained PLOT=25 python3 studies/optimization/plot_seed_matrix_summary.py`
- CFD matrix: `CFD_GEOMETRIES=/path/to/geometries CFD_ONLY=1 python3 studies/optimization/plot_seed_matrix_summary.py`
- Landscape: `python3 studies/objective_landscape/parsec_surface_evolution.py --plot-only /path/to/folder-containing-snapshots-csv`

The CFD scanner consumes external results; this is not a CFD solver. Supply the DAE11 reference geometry and rAIFoil installation for airfoil evaluation. The landscape has an explicit bounds-file override; ordinary PARSEC runs use constrained bounds.

## Pending deletion decisions

**A. Superseded plots:** studies/plot_matrix_5x5.py, studies/plot_pareto_tradeoff_summary.py, studies/plot_point_studies.sh, studies/plot_sweep.py, run_plot.py. Remove caller hooks in the one-point launcher, optimizer and diagnostic runner before deleting.

**B. Other experiments:** studies/run_cd_vs_mach_best_profiles.sh, studies/run_chen_fidkowski_5_seeds.sh, studies/run_chen_fidkowski_low_speed.sh, studies/run_point_studies.sh, studies/point_studies_latest.txt, run_inverse_naca0012.py, run_inverse_rae2822.py, run_cd_points.py, run_clmax.py. Also optimizers/bspline.py (obsolete duplicate; keep parameterizations/bspline.py). Check multipoint dependencies before pruning.

**C. Optional development utilities:** studies/calibrate_geometry_bounds.py, studies/drela_development.sh, run_optimizer_diagnostic.sh.

## Keep and reconcile

Keep run_check_gen0_feasibility.py: the optimizer still uses LHS resampling, not the requested 5,000-candidate pool. Recover the production selector before claiming equivalent initialization. Keep run_cd2.py for multipoint support, run_inverse_dae11.py for fitting, parameterizations/rae2822.py for reference imports, and input_questions.txt for the matrix runner.
