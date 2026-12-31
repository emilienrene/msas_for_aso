## 1. Check rAIFoil on PATH and set up Python from the repository root in Bash

rAIFoil is the surrogate model employed in this work, and can be found here: https://github.com/SimonPaquetteG/rAIFoil  
It is assumed to be compiled and its executable available on the system `PATH`.

```


## 2. Run the constrained optimization study

FFD–PSO and FFD–DE for seed `862409` were omitted due to time constraints (223 of 225 runs).

```bash
export CASE_STUDY_CASES=constrained
export CASE_NUM_GEN=500
export CASE_POP_SIZE=100
export GEN0_CANDIDATE_POOL_SIZE=5000
export DRELA_DAE11_ACTIVE_CONSTRAINTS=te_angle,t90,t33,cm
export DRELA_DAE11_T33_SCALE=0.0008
export DRELA_DAE11_T90_SCALE=0.0008
export DRELA_DAE11_TE_ANGLE_SCALE=2.0
export DRELA_DAE11_CM_SCALE=0.02
export CL_TARGET_TOLERANCE=0.02
export CM_SELECTION_TOLERANCE=0.02
export OPTIMIZER_PLOT=0
unset CASE_RESULTS_ROOT CASE_RUN_TAG CASE_MATRIX_METHODS CASE_MATRIX_OPTIMIZERS PARSEC_STUDY_BOUNDS_FILE

for seed in 958258 862409 584731 697365 293794 103409 500888 820848 513188; do
    cases=()
    for method in parsec cst bspline hickshenne ffd; do
        for msa in ga pso de cmaes abc; do
            case "$seed:$method:$msa" in
                862409:ffd:pso|862409:ffd:de) continue ;;
            esac
            cases+=("$method:$msa")
        done
    done
    STUDY_SEED="$seed" CASE_MATRIX_CASES="${cases[*]}" \
        bash studies/optimization/run_drela_dae11_one_point.sh || break
done
```

## 3. Plot the optimization results

```bash
PLOT=25 python3 studies/optimization/plot_seed_matrix_summary.py
```

## 4. Generate the objective landscape

Place the original factor-5 `bounds.csv` and `surface_settings.json` in `studies/parsec_evolution_inputs/`.

```bash
python3 studies/objective_landscape/run_parsec_trajectory.py \
    --surfaces studies/parsec_evolution_inputs \
    --seed 1 --generations 250 --constrained-pool 20000
```

Replace `TIMESTAMP` with the timestamp of the trajectory directory printed above.

```bash
python3 studies/objective_landscape/parsec_surface_evolution.py \
    --inputs studies/parsec_trajectory_TIMESTAMP \
    --grid-size 125
```

## 5. Plot the CFD verification matrix

Set `CFD_GEOMETRIES` to the directory containing the completed CFD results.

```bash
CFD_GEOMETRIES=/absolute/path/to/geometries CFD_ONLY=1 \
    python3 studies/optimization/plot_seed_matrix_summary.py
```
