# DAE11 airfoil optimization

Run the commands below in Bash from a clean checkout of main. The optimization
and objective landscape are separate experiments with different bounds and
initialization. The unconstrained branch is not required.

## Environment

Use Python 3.10 or 3.11 and a working rAIFoil build with moment predictions,
its trained model and runtime libraries. Use the same model and backend for
comparisons. Seeds alone cannot ensure identical predictions across builds.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install 'numpy<2' pandas scipy matplotlib
export RAIFOIL_BACKEND=cpu
export RAIFOIL_CPU_BIN=/absolute/path/to/rAIFoil
test -x "$RAIFOIL_CPU_BIN"
```

Replace the executable path. For GPU instead, put the executable named
`rAIFoil` on PATH and export `RAIFOIL_BACKEND=gpu`. Use a fresh shell without
study overrides. The reference is DAE11.dat; keep dae11_inverse/selected_methods.csv
unchanged. Do not run multiple studies concurrently in the same checkout.

## Constrained matrix

```bash
bash studies/optimization/run_paper.sh
PLOT=25 python3 studies/optimization/plot_seed_matrix_summary.py
```

Seeds: **958258, 862409, 584731, 697365, 293794, 103409, 500888, 820848, 513188**.
The archived constrained geometry collection contains 223 cases. For 862409
only, FFD with PSO and DE are absent. The launcher deliberately omits these
two cases rather than treating them as zero improvement.

Each run samples 5,000 LHS candidates, selects feasible candidates first,
then fills remaining places by lowest valid drag. Population: 100; updates: 500.
Mach 0.2, Reynolds number 500,000. The launcher uses the recorded run-log
tolerances: CL 1.25 +/- 0.02, CM 0.053639 +/- 0.02, thickness at 33% and
90% chord 0.128 and 0.014 respectively +/- 0.0008, TE angle 6.25 +/- 2 degrees.
These settings still need validation against the original production environment.

Keep both optimization_* and studies/dae11_seed_* until plotting is complete.
The launcher refuses existing results. The plotter reads all matching seeds
and writes studies/dae11_constrained_seed_summary/. Check that no extra seeds
are present.

## Objective landscape

Required input bundle: studies/parsec_evolution_inputs/ containing
**surface_settings.json**, **bounds.csv** and **history.csv** from the
original constrained PARSEC/CMA-ES trajectory. These files are not yet bundled.
Do not substitute a matrix run or unconstrained history.

To evaluate the landscape from the archived trajectory:

```bash
python3 studies/objective_landscape/parsec_surface_evolution.py --inputs studies/parsec_evolution_inputs --grid-size 125
```

The command uses the historic best at iterations 0, 3, 8, 16, 28, 45, 70,
100, 155 and 231. Each panel varies one pair of parameters with the remaining
parameters fixed at that iteration's historic best. The manuscript panel uses
X_UP and Z_UP. The grid size above is the script default; verify it against
the original snapshot settings before comparing figure values.

To regenerate the trajectory instead of using the archived history, run:

```bash
python3 studies/objective_landscape/run_parsec_trajectory.py --surfaces studies/parsec_evolution_inputs --seed 1 --generations 250 --constrained-pool 20000
```

Use the printed trajectory directory as --inputs in the landscape command.
This uses the factor-5 landscape bounds and the trajectory runner's default seed,
not the nine matrix seeds. The original seed needs confirmation.

To redraw without new predictions, pass the output directory containing snapshots.csv:

```bash
python3 studies/objective_landscape/parsec_surface_evolution.py --plot-only studies/parsec_surface_evolution_TIMESTAMP
```

## CFD verification

rAIFoil cannot generate independent CFD results. To plot existing SU2 results
in the archived geometry layout, provide their root:

```bash
CFD_GEOMETRIES=/absolute/path/to/geometries CFD_ONLY=1 python3 studies/optimization/plot_seed_matrix_summary.py
```
