"""Fill generation 0 from an evaluated pool, prioritizing feasible airfoils."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from core.fitness import (
    _cost,
    _dae11_constraint_epsilon,
    _dae11_constraint_mode,
    _dae11_constraints_enabled,
    _rank_rows,
)


def select_initial_population(
    ranked: pd.DataFrame, pop_size: int, n_points: int
) -> pd.DataFrame:
    if "dae11_constraint_feasible" in ranked:
        feasible = ranked["dae11_constraint_feasible"].fillna(False).astype(bool)
    else:
        feasible = ranked["evaluation_valid"].fillna(False).astype(bool)
        if _dae11_constraints_enabled():
            tolerance = (
                _dae11_constraint_epsilon(1)
                if _dae11_constraint_mode() == "hierarchical"
                else float(os.environ.get("DRELA_DAE11_FEASIBILITY_TOL", "1.0"))
            )
            violation = pd.to_numeric(
                ranked["dae11_constraint_violation"], errors="coerce"
            )
            feasible &= np.isfinite(violation) & (violation <= tolerance)

    valid = ranked["evaluation_valid"].fillna(False).astype(bool)
    candidates = ranked.loc[valid].copy()
    candidates["_pure_cd"] = _cost(candidates, n_points)
    candidates = candidates.loc[
        np.isfinite(candidates["_pure_cd"]) & (candidates["_pure_cd"] > 0)
    ]
    candidates["_feasible_priority"] = (~feasible.loc[candidates.index]).astype(int)
    candidates = candidates.sort_values(
        ["_feasible_priority", "_pure_cd", "Airfoil_idx"], kind="mergesort"
    )
    feasible_count = int((candidates["_feasible_priority"] == 0).sum())
    print(
        f"Generation-0 pool: {feasible_count} feasible and "
        f"{len(candidates) - feasible_count} other valid airfoils of {len(ranked)}; "
        f"selecting {pop_size}.",
        flush=True,
    )
    if len(candidates) < pop_size:
        raise RuntimeError(
            f"Only {len(candidates)} valid-Cd airfoils in the candidate pool; "
            f"cannot initialize a population of {pop_size}. "
            "The pool and evaluation files remain available for inspection."
        )
    return candidates.head(pop_size)


def main() -> None:
    pool_dir = Path(sys.argv[1])
    design_space = Path(sys.argv[2])
    pop_size = int(sys.argv[3])
    eval_dirs = [Path(path) for path in sys.argv[4:]]
    if pop_size < 1 or not eval_dirs:
        raise ValueError("Expected positive population size and evaluation directories.")

    population = pd.read_csv(pool_dir / "population.csv")
    primary_csv = eval_dirs[0] / "DD_80_combined.csv"
    n_points = int(os.environ.get("N_CD_POINTS", "1"))
    ranked = _rank_rows(
        pd.read_csv(primary_csv),
        [1.0] * n_points,
        float(os.environ["AOA_MIN"]),
        float(os.environ["AOA_MAX"]),
        str(pool_dir),
        current_gen=1,
    )
    selected = select_initial_population(ranked, pop_size, n_points)
    selected_ids = selected["Airfoil_idx"].astype(int).tolist()
    id_map = {old_id: new_id for new_id, old_id in enumerate(selected_ids, 1)}

    population = population.set_index("Airfoil_idx")
    if not population.index.is_unique:
        raise RuntimeError("Candidate population has duplicate Airfoil_idx values.")
    if not set(selected_ids).issubset(population.index):
        raise RuntimeError("An evaluated airfoil is missing from the candidate population.")
    for old_id in selected_ids:
        if not (pool_dir / f"airfoil_{old_id}.dat").is_file():
            raise RuntimeError(f"Missing candidate geometry: airfoil_{old_id}.dat")

    tables = []
    for eval_dir in eval_dirs:
        for name in ("DD_80_combined.csv", "DD_80_sweep.csv"):
            path = eval_dir / name
            if path.is_file():
                table = pd.read_csv(path)
                if "Airfoil_idx" not in table:
                    raise RuntimeError(f"Missing Airfoil_idx column in {path}")
                tables.append((path, table))

    design_space.mkdir(parents=True, exist_ok=True)
    final_population = population.loc[selected_ids].reset_index()
    final_population["Airfoil_idx"] = range(1, pop_size + 1)
    final_population["particle_id"] = range(1, pop_size + 1)
    for old_id, new_id in id_map.items():
        shutil.copyfile(
            pool_dir / f"airfoil_{old_id}.dat",
            design_space / f"airfoil_{new_id}.dat",
        )
    final_population.to_csv(design_space / "population.csv", index=False)

    for path, table in tables:
        reduced = table.loc[table["Airfoil_idx"].isin(selected_ids)].copy()
        reduced["Airfoil_idx"] = reduced["Airfoil_idx"].map(id_map).astype(int)
        reduced.to_csv(path, index=False)

    print(
        f"Generation-0 population selected: {int((selected['_feasible_priority'] == 0).sum())} "
        f"feasible, {int((selected['_feasible_priority'] == 1).sum())} other valid; "
        f"first selected Cd objective {_cost(selected.head(1), n_points).iloc[0]:.10g}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
