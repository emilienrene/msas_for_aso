#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASE_STUDY_CASES=constrained CASE_NUM_GEN=500 CASE_POP_SIZE=100
export GEN0_CANDIDATE_POOL_SIZE=5000 CASE_ALLOW_EXISTING_RESULTS=0
export DRELA_DAE11_ACTIVE_CONSTRAINTS=te_angle,t90,t33,cm
export DRELA_DAE11_T33_SCALE=0.0008 DRELA_DAE11_T90_SCALE=0.0008
export DRELA_DAE11_TE_ANGLE_SCALE=2.0 DRELA_DAE11_CM_SCALE=0.02
export CL_TARGET_TOLERANCE=0.02 CM_SELECTION_TOLERANCE=0.02
unset CASE_RESULTS_ROOT CASE_RUN_TAG CASE_MATRIX_METHODS CASE_MATRIX_OPTIMIZERS PARSEC_STUDY_BOUNDS_FILE
for seed in 958258 862409 584731 697365 293794 103409 500888 820848 513188; do
    cases=()
    for method in parsec cst bspline hickshenne ffd; do
        for msa in ga pso de cmaes abc; do
            # Match the archived CFD cohort, not a complete 225-run factorial.
            case "$seed:$method:$msa" in
                862409:ffd:pso|862409:ffd:de) continue ;;
            esac
            cases+=("$method:$msa")
        done
    done
    STUDY_SEED="$seed" CASE_MATRIX_CASES="${cases[*]}" bash studies/optimization/run_drela_dae11_one_point.sh
done
