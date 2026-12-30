"""Seed histories and operating points for the constrained DAE11 study."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
STUDY_DIR = Path(__file__).resolve().parents[1]
STUDY_NAME = "dae11"
STUDY_CASE = "constrained"
STUDY_GLOB = os.getenv("SEED_STUDY_GLOB", "dae11_seed_*")
STUDY_REGEX = os.getenv("SEED_STUDY_REGEX", "")
IS_DAE11 = True
METRIC = "reduction"
OUTPUT_DIR = Path(os.getenv("SEED_SUMMARY_DIR", STUDY_DIR / "dae11_constrained_seed_summary"))
METHODS = ("parsec", "cst", "bspline", "hickshenne", "ffd")
OPTIMIZERS = ("ga", "pso", "de", "cmaes", "abc")
DAE11_BASELINE_CD = float(os.environ.get("DAE11_BASELINE_CD", "0.050505"))
BASELINES = {
    1: float(os.environ.get(
        "INITIAL_DRAG_SUM_1POINT", str(DAE11_BASELINE_CD) if IS_DAE11 else "0.103416"
    )),
    2: float(os.environ.get("INITIAL_DRAG_SUM_2POINT", "0.14673")),
    4: float(os.environ.get("INITIAL_DRAG_SUM_4POINT", "0.346914")),
}
PENALTY_THRESHOLD = float(os.environ.get("PLOT_PENALTY_THRESHOLD", "99"))
CAUCHY_DRAG_COUNT = 0.00005  # Half a drag count.
ALLOW_LEGACY_DAE11_FITNESS = (
    os.environ.get("SEED_ALLOW_LEGACY_DAE11_FITNESS", "0").lower()
    in {"1", "true", "yes", "on"}
)

CONV_XMIN = max(1.0, float(os.environ.get("PLOT_CONV_XMIN", "1")))
CONV_XMAX = float(os.environ.get("PLOT_CONV_XMAX", "500"))
AIRFOIL_EVAL_POINTS = int(os.environ.get(
    "PLOT_AOA_N_POINTS", os.environ.get("CASE_AOA_N_POINTS", "30")
))


@dataclass
class Run:
    seed: int
    status: str
    path: Path | None
    curve: pd.DataFrame
    opt_dir: Path | None = None


def discover_seeds() -> list[tuple[int, Path]]:
    if STUDY_REGEX:
        pattern = re.compile(STUDY_REGEX)
    elif STUDY_NAME:
        pattern = re.compile(rf"^{re.escape(STUDY_NAME)}_seed_(\d+)$")
    else:
        suffix = r"(?:$|_)" if os.environ.get("SEED_ALLOW_SUFFIX") == "1" else r"$"
        pattern = re.compile(rf"^point_studies_full_study_seed_(\d+){suffix}")
    seeds = []
    for directory in STUDY_DIR.glob(STUDY_GLOB):
        match = pattern.match(directory.name)
        if directory.is_dir() and match:
            seeds.append((int(match.group(1)), directory))
    return sorted(seeds)


def matrix_dir(seed_dir: Path, n_points: int) -> Path:
    return seed_dir / STUDY_CASE if STUDY_CASE else seed_dir / f"matrix_5x5_{n_points}point"


def convergence_path(row: pd.Series, matrix: Path) -> Path | None:
    copied = matrix / "convergence"
    raw = row.get("convergence_csv", "")
    candidates = []
    if pd.notna(raw) and str(raw).strip():
        path = Path(str(raw).strip())
        candidates.extend((path, copied / path.name))
    candidates.append(copied / f"{row['method']}__{row['optimizer']}.csv")
    return next((path for path in candidates if path.is_file()), None)


def optimization_dir(row: pd.Series, copied_convergence: Path) -> Path | None:
    def matches(path: Path) -> bool:
        source = path / "convergence.csv"
        return (
            source.is_file()
            and source.read_bytes() == copied_convergence.read_bytes()
        )

    raw = row.get("opt_dir", "")
    if pd.notna(raw) and str(raw).strip():
        path = Path(str(raw).strip())
        if not path.is_absolute():
            path = STUDY_DIR.parent / path
        if matches(path):
            return path
    run_index = pd.to_numeric(row.get("run_index", np.nan), errors="coerce")
    if np.isfinite(run_index):
        path = STUDY_DIR.parent / f"optimization_{int(run_index)}"
        if matches(path):
            return path
    return None


def load_curve(path: Path) -> pd.DataFrame:
    columns = ["generation", "best_fitness"]
    try:
        history = pd.read_csv(path)
    except Exception as exc:
        print(f"Unreadable convergence {path}: {exc}")
        return pd.DataFrame(columns=columns)
    if history.empty or history.shape[1] < 2:
        return pd.DataFrame(columns=columns)

    if IS_DAE11:
        if "feasible" not in history:
            raise SystemExit(f"DAE11 convergence lacks feasible column: {path}")
        feasible = history["feasible"].astype(str).str.strip().str.lower().isin(
            {"1", "true", "yes", "y"}
        )
        history = history.loc[feasible].copy()
        if "cd" in history:
            value_column = "cd"
        elif "best_historic_objective" in history:
            value_column = "best_historic_objective"
        elif "best_objective" in history:
            value_column = "best_objective"
        elif ALLOW_LEGACY_DAE11_FITNESS and "best_fitness" in history:
            value_column = "best_fitness"
            print(f"WARNING: legacy best_fitness may include penalties: {path}")
        else:
            raise SystemExit(
                f"DAE11 convergence lacks raw Cd: {path}\n"
                "Set SEED_ALLOW_LEGACY_DAE11_FITNESS=1 only if that is acceptable."
            )
    else:
        value_column = (
            "cd" if "cd" in history else
            "best_fitness" if "best_fitness" in history else history.columns[1]
        )

    generation_column = "generation" if "generation" in history else history.columns[0]
    curve = history[[generation_column, value_column]].copy()
    curve.columns = columns
    for column in columns:
        curve[column] = pd.to_numeric(curve[column], errors="coerce")
    curve = curve.dropna().sort_values("generation", kind="mergesort")
    curve = curve[
        (curve["best_fitness"] > 0)
        & (curve["best_fitness"] < PENALTY_THRESHOLD)
    ].copy()
    curve["raw_cd"] = curve["best_fitness"]
    curve["best_fitness"] = curve["best_fitness"].cummin()
    return curve


def collect_runs(
    seeds: list[tuple[int, Path]], points: tuple[int, ...]
) -> dict[tuple[int, str, str], list[Run]]:
    runs = {
        (n, method, optimizer): []
        for n in points for method in METHODS for optimizer in OPTIMIZERS
    }
    for n in points:
        for seed, seed_dir in seeds:
            matrix = matrix_dir(seed_dir, n)
            index_path = matrix / "study_index.csv"
            if not index_path.is_file():
                print(f"Missing index for seed {seed}: {index_path}")
                continue
            try:
                index = pd.read_csv(index_path)
                for column in ("method", "optimizer", "status"):
                    index[column] = index[column].astype(str).str.strip().str.lower()
            except Exception as exc:
                print(f"Unreadable index for seed {seed}: {index_path}: {exc}")
                continue

            for method in METHODS:
                for optimizer in OPTIMIZERS:
                    rows = index[
                        (index["method"] == method)
                        & (index["optimizer"] == optimizer)
                        & (index["status"] == "ok")
                    ]
                    if rows.empty:
                        run = Run(seed, "missing_completed_run", None, pd.DataFrame())
                    else:
                        if "run_index" in rows:
                            rows = rows.assign(
                                _number=pd.to_numeric(rows["run_index"], errors="coerce")
                            ).sort_values("_number", kind="mergesort")
                        path = convergence_path(rows.iloc[-1], matrix)
                        if path is None:
                            run = Run(seed, "missing_convergence_csv", None, pd.DataFrame())
                        else:
                            curve = load_curve(path)
                            run = Run(
                                seed, "ok" if not curve.empty else "empty_convergence",
                                path, curve, optimization_dir(rows.iloc[-1], path),
                            )
                    runs[(n, method, optimizer)].append(run)
    return runs


def sample_stats(values: list[float]) -> tuple[float, float, float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return np.nan, np.nan, np.nan, np.nan
    return (
        float(finite.mean()),
        float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        float(finite.min()),
        float(finite.max()),
    )


def build_matrix_summary(
    runs: dict[tuple[int, str, str], list[Run]], points: tuple[int, ...]
) -> pd.DataFrame:
    rows = []
    for n in points:
        baseline = BASELINES[n]
        for method in METHODS:
            for optimizer in OPTIMIZERS:
                objectives = []
                seeds = []
                for run in runs[(n, method, optimizer)]:
                    if run.status == "ok":
                        value = float(run.curve["best_fitness"].min())
                    elif IS_DAE11 and run.status == "empty_convergence":
                        value = baseline
                    else:
                        continue
                    if IS_DAE11:
                        value = min(value, baseline)
                    objectives.append(value)
                    seeds.append(run.seed)
                reductions = [
                    max(0.0, 100.0 * (baseline - value) / baseline)
                    for value in objectives
                ] if baseline > 0 else []
                obj_mean, obj_std, obj_min, obj_max = sample_stats(objectives)
                red_mean, red_std, red_min, red_max = sample_stats(reductions)
                rows.append({
                    "n_points": n, "method": method, "optimizer": optimizer,
                    "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds)),
                    "drag_reduction_baseline": baseline if METRIC == "reduction" else np.nan,
                    "mean_final_objective": obj_mean,
                    "std_final_objective": obj_std,
                    "min_final_objective": obj_min,
                    "max_final_objective": obj_max,
                    "mean_drag_reduction_percent": red_mean,
                    "std_drag_reduction_percent": red_std,
                    "min_drag_reduction_percent": red_min,
                    "max_drag_reduction_percent": red_max,
                })
    return pd.DataFrame(rows)


def build_convergence_summary(
    runs: dict[tuple[int, str, str], list[Run]]
) -> pd.DataFrame:
    rows = []
    for (n, method, optimizer), case in runs.items():
        valid = [run for run in case if run.status == "ok"]
        generations = sorted({
            int(round(generation))
            for run in valid for generation in run.curve["generation"]
        })
        if not generations:
            continue
        aligned = pd.DataFrame(index=generations)
        for run in valid:
            curve = run.curve.copy()
            curve["generation"] = curve["generation"].round().astype(int)
            series = curve.groupby("generation")["best_fitness"].last()
            aligned[str(run.seed)] = series.reindex(generations).ffill()
        for generation, values in aligned.iterrows():
            finite = values.dropna().astype(float).to_list()
            if not finite:
                continue
            mean, std, minimum, maximum = sample_stats(finite)
            rows.append({
                "n_points": n, "method": method, "optimizer": optimizer,
                "generation": generation, "mean_best_fitness": mean,
                "std_best_fitness": std, "min_best_fitness": minimum,
                "max_best_fitness": maximum,
            })
    return pd.DataFrame(rows, columns=[
        "n_points", "method", "optimizer", "generation",
        "mean_best_fitness", "std_best_fitness",
        "min_best_fitness", "max_best_fitness",
    ])


def build_cauchy_summary(runs, curves: pd.DataFrame) -> pd.DataFrame:
    """First plotted iteration within half a drag count of the mean curve's endpoint."""
    rows = []
    for (n, method, optimizer), case in runs.items():
        curve = curves.loc[
            curves["n_points"].eq(n) & curves["method"].eq(method)
            & curves["optimizer"].eq(optimizer)
            & curves["generation"].between(CONV_XMIN, CONV_XMAX)
            & np.isfinite(curves["mean_best_fitness"])
        ].sort_values("generation")
        final = iteration = cost = np.nan
        if not curve.empty:
            values = curve["mean_best_fitness"]
            final = float(values.iloc[-1])
            hit = curve.loc[(values - final).abs() <= CAUCHY_DRAG_COUNT + 1e-15].iloc[0]
            iteration = int(hit["generation"])
            cost = float(hit["mean_best_fitness"])
        rows.append({
            "n_points": n, "method": method, "optimizer": optimizer,
            "n_seed_dirs": len(case), "n_completed_runs": sum(r.status == "ok" for r in case),
            "iterations_to_converge": iteration, "mean_final_best": final,
            "mean_cost_at_convergence": cost, "cauchy_epsilon": CAUCHY_DRAG_COUNT,
        })
    return pd.DataFrame(rows)


def load_airfoil(path: Path) -> tuple[np.ndarray, np.ndarray]:
    coordinates = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        fields = re.split(r"[\s,]+", line.strip())
        if len(fields) < 2:
            continue
        try:
            x, z = float(fields[0]), float(fields[1])
        except ValueError:
            continue
        if np.isfinite(x) and np.isfinite(z):
            coordinates.append((x, z))
    if len(coordinates) < 3:
        raise ValueError(f"Expected two-column airfoil coordinates: {path}")
    coordinates = np.asarray(coordinates, dtype=float)
    return coordinates[:, 0], coordinates[:, 1]


def final_airfoil(opt_dir: Path) -> Path | None:
    pointer = opt_dir / "best_airfoil.dat"
    if not pointer.is_file():
        return None
    lines = [line.strip() for line in pointer.read_text(errors="replace").splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return None
    path = Path(lines[-1])
    candidates = [path, opt_dir / path, opt_dir / path.parent.name / path.name]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def airfoil_at_generation(opt_dir: Path, generation: int) -> Path | None:
    directory = (
        opt_dir / "Design_space" if generation == 1
        else opt_dir / f"generation_{generation - 1}"
    )
    final = final_airfoil(opt_dir)
    if final is not None and final.parent.resolve() == directory.resolve():
        return final
    candidates = list(directory.glob("airfoil_*.dat"))
    return candidates[0] if len(candidates) == 1 else None


def best_airfoil_for_case(case: list[Run]) -> dict | None:
    candidates = []
    for run in case:
        if run.status != "ok" or run.opt_dir is None:
            continue
        history = run.curve.sort_values(
            ["raw_cd", "generation"], kind="mergesort"
        )
        for _, row in history.iterrows():
            generation = int(round(float(row["generation"])))
            path = airfoil_at_generation(run.opt_dir, generation)
            if path is None:
                continue
            try:
                x, z = load_airfoil(path)
            except (OSError, ValueError) as exc:
                print(f"Skipping unreadable airfoil {path}: {exc}")
                continue
            candidates.append({
                "seed": run.seed, "generation": generation,
                "cd": float(row["raw_cd"]), "path": path, "x": x, "z": z,
                "case_dir": run.path.parent.parent,
            })
            break
    return min(
        candidates, key=lambda candidate: (
            candidate["cd"], candidate["seed"], candidate["generation"]
        ),
    ) if candidates else None


def airfoil_eval_settings(pick: dict) -> dict:
    input_path = pick["case_dir"] / "input_questions_1point.txt"
    if not input_path.is_file():
        raise SystemExit(f"Missing study operating conditions: {input_path}")
    values = [line.strip() for line in input_path.read_text().splitlines()]
    if len(values) < 6 or values[2] != "1":
        raise SystemExit(f"Expected one-point study input: {input_path}")
    if AIRFOIL_EVAL_POINTS < 2:
        raise SystemExit("PLOT_AOA_N_POINTS must be at least 2")
    settings = {
        "aoa_min": float(values[0]), "aoa_max": float(values[1]),
        "mach": float(values[3]), "reynolds": float(values[4]),
        "cl_target": float(values[5]), "n_points": AIRFOIL_EVAL_POINTS,
    }
    if settings["aoa_max"] <= settings["aoa_min"]:
        raise SystemExit(f"Invalid AoA sweep in {input_path}")
    if STUDY_CASE == "constrained":
        settings["cl_tolerance"] = float(os.environ.get(
            "PLOT_CL_TOLERANCE", os.environ.get("CL_TARGET_TOLERANCE", "0.02")
        ))
        settings["cm_target"] = float(os.environ.get(
            "PLOT_CM_TARGET", os.environ.get("CM_SELECTION_TARGET", "0.053639")
        ))
        settings["cm_tolerance"] = float(os.environ.get(
            "PLOT_CM_TOLERANCE", os.environ.get("CM_SELECTION_TOLERANCE", "0.02")
        ))
    else:
        settings["cl_tolerance"] = 0.0
        settings["cm_target"] = None
        settings["cm_tolerance"] = None
    return settings


def raifoil_executable() -> Path:
    backend = os.environ.get("RAIFOIL_BACKEND", "cpu").lower()
    if backend == "cpu":
        binary = os.environ.get("RAIFOIL_CPU_BIN", str(Path.home() / "rAIFoil_CPU_bin"))
    elif backend == "gpu":
        binary = os.environ.get("RAIFOIL_GPU_BIN", "rAIFoil")
    else:
        raise SystemExit("RAIFOIL_BACKEND must be cpu or gpu")
    resolved = shutil.which(binary)
    if resolved is None:
        raise SystemExit(f"rAIFoil executable not found: {binary}")
    return Path(resolved).resolve()


class MomentTargetMiss(RuntimeError):
    """A valid lift operating point failed the plotting CM check."""


def evaluate_airfoil_cd(
    source: Path, settings: dict, binary: Path, fixed_aoa: float | None = None
) -> dict:
    binary_stat = binary.stat()
    key = hashlib.sha256(json.dumps({
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "settings": settings, "fixed_aoa": fixed_aoa,
        "binary": str(binary), "binary_size": binary_stat.st_size,
        "binary_mtime_ns": binary_stat.st_mtime_ns,
        "evaluation_sha256": hashlib.sha256(
            (STUDY_DIR.parent / "core" / "evaluation.py").read_bytes()
        ).hexdigest(),
    }, sort_keys=True).encode()).hexdigest()
    cache_dir = OUTPUT_DIR / "airfoil_cd_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{key}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text())

    with tempfile.TemporaryDirectory(prefix="airfoil_eval_", dir=cache_dir) as tmp:
        work = Path(tmp)
        geometry_dir = work / "geometry"
        evaluation_dir = work / "evaluation"
        geometry_dir.mkdir()
        evaluation_dir.mkdir()
        shutil.copyfile(source, geometry_dir / "airfoil_1.dat")
        aoa_min = settings["aoa_min"] if fixed_aoa is None else fixed_aoa
        aoa_max = settings["aoa_max"] if fixed_aoa is None else fixed_aoa
        aoa_step = (
            (aoa_max - aoa_min) / (settings["n_points"] - 1)
            if fixed_aoa is None else 1.0
        )
        input_path = work / "input.txt"
        input_path.write_text(
            f"GEOMETRY_FOLDER = {geometry_dir}\n"
            f"AOA_MIN = {aoa_min:.17g}\n"
            f"AOA_MAX = {aoa_max:.17g}\n"
            f"AOA_STEP = {aoa_step:.17g}\n"
            f"MACH_MIN = {settings['mach']:.17g}\n"
            f"MACH_MAX = {settings['mach']:.17g}\n"
            f"MACH_STEP = {settings['mach']:.17g}\n"
            f"REYNOLDS_MIN = {settings['reynolds']:.17g}\n"
            f"REYNOLDS_MAX = {settings['reynolds']:.17g}\n"
            f"REYNOLDS_STEP = {settings['reynolds']:.17g}\n"
            "CI_LEVEL = 0.95\n"
            "OUTPUT_FILE = DD_80\n"
            f"OUTPUT_FOLDER = {evaluation_dir}\n"
            "OUTPUT_FORMAT = csv\n"
        )
        result = subprocess.run(
            [str(binary), "-i", str(input_path)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"rAIFoil failed for {source}:\n{result.stdout}\n{result.stderr}"
            )
        if fixed_aoa is None:
            env = os.environ.copy()
            env["CL_TARGET_TOLERANCE"] = str(settings["cl_tolerance"])
            env["CM_SELECTION_TARGET"] = (
                "" if settings["cm_target"] is None else str(settings["cm_target"])
            )
            env["CM_SELECTION_TOLERANCE"] = (
                "" if settings["cm_tolerance"] is None else str(settings["cm_tolerance"])
            )
            subprocess.run(
                [sys.executable, str(STUDY_DIR.parent / "run_concat.py"),
                 str(evaluation_dir), str(settings["cl_target"])],
                check=True, env=env, capture_output=True, text=True,
            )
            frame = pd.read_csv(evaluation_dir / "DD_80_combined.csv")
            if len(frame) != 1 or str(frame.iloc[0]["CL_target_reached"]).lower() != "true":
                raise RuntimeError(f"CL target not reached for {source}")
            if settings["cm_target"] is not None and str(
                frame.iloc[0]["CM_target_reached"]
            ).lower() != "true":
                target, tol = settings["cm_target"], settings["cm_tolerance"]
                measured = float(frame.iloc[0]["CMZ"])
                raise MomentTargetMiss(
                    f"CM={measured:.9f}, allowed [{target-tol:.9f}, {target+tol:.9f}], "
                    f"CL={frame.iloc[0]['CL']}, AoA={frame.iloc[0]['AOA']} for {source}"
                )
        else:
            frame = pd.read_csv(evaluation_dir / "DD_80_airfoil_1.csv")
            if len(frame) != 1:
                raise RuntimeError(f"Expected one baseline operating point at AoA={fixed_aoa}")
        row = frame.iloc[0]
        result = {
            "aoa": float(row["AOA"]),
            "cl": float(row["CL"]),
            "cd": float(row["CD"]),
        }
        if not all(np.isfinite(value) for value in result.values()) or result["cd"] <= 0:
            raise RuntimeError(f"Invalid rAIFoil result for {source}: {result}")
        if fixed_aoa is not None and not np.isclose(
            result["aoa"], fixed_aoa, rtol=0.0, atol=1e-5
        ):
            raise RuntimeError(f"Baseline AoA differs from requested {fixed_aoa}: {result}")
        cache_path.write_text(json.dumps(result, indent=2) + "\n")
        return result
