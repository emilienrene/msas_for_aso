"""Read SU2 results and aggregate verified DAE11 reductions."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics

BASELINE_CD = 0.02387

METHODS = ('parsec', 'cst', 'bspline', 'hickshenne', 'ffd')
OPTIMIZERS = ('ga', 'pso', 'de', 'cmaes', 'abc')
LABELS = {'parsec': 'PARSEC', 'cst': 'CST', 'bspline': 'B-Splines',
          'hickshenne': 'Hicks-Henne', 'ffd': 'FFD', 'ga': 'GA', 'pso': 'PSO',
          'de': 'DE', 'cmaes': 'CMA-ES', 'abc': 'ABC'}


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def within(value, target, tolerance):
    # Inclusive boundary; allow only floating-point roundoff at the cutoff.
    return value is not None and abs(value-target) <= tolerance + 1e-12


def load(path):
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('Expected a JSON object')
    return data


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scan(root, cases, args, baseline):
    records = []
    for case in cases:
        for geometry in sorted((root/case).glob('*_*/seed_*/*.dat')):
            pair = geometry.parent.parent.name
            method, separator, optimizer = pair.rpartition('_')
            if not separator or method not in METHODS or optimizer not in OPTIMIZERS:
                continue
            seed = geometry.parent.name.removeprefix('seed_')
            path = geometry.with_name(geometry.stem + '_su2_results.json')
            row = dict(case=case, method=method, optimizer=optimizer, seed=seed,
                       geometry=str(geometry), result_json=str(path), status='',
                       CD=None, CL=None, aoa_deg=None, target_CL=args.target_cl,
                       abs_CL_error=None, CL_within_tolerance=False,
                       solver_converged=None, original_accepted=None,
                       included=False, reduction_percent=None, exclusion_reason='')
            try:
                if not path.exists():
                    raise ValueError('missing_result_json')
                data = load(path)
                if data.get('geometry') not in (None, geometry.name):
                    raise ValueError('result_geometry_mismatch')
                row['status'] = data.get('status', '')
                row['original_accepted'] = data.get('accepted')
                row['solver_converged'] = (data.get('acceptance_checks') or {}).get('solver_reported_convergence')
                row['CD'], row['CL'] = number(data.get('CD')), number(data.get('CL'))
                row['aoa_deg'] = number(data.get('aoa_deg'))
                if row['CL'] is not None:
                    row['abs_CL_error'] = abs(row['CL']-args.target_cl)
                    row['CL_within_tolerance'] = within(row['CL'], args.target_cl, args.cl_tolerance)
                reasons = []
                if row['status'] not in ('completed', 'needs_review'):
                    reasons.append('not_finished_successfully:' + str(row['status']))
                if row['CD'] is None or row['CD'] <= 0:
                    reasons.append('missing_invalid_or_nonpositive_CD')
                if row['CL'] is None:
                    reasons.append('missing_or_invalid_CL')
                elif not row['CL_within_tolerance']:
                    reasons.append('CL_outside_tolerance')
                if args.require_converged and row['solver_converged'] is not True:
                    reasons.append('solver_convergence_not_confirmed')
                row['exclusion_reason'] = ';'.join(reasons)
                row['included'] = not reasons
                if row['included']:
                    row['reduction_percent'] = 100*(baseline-row['CD'])/baseline
            except (OSError, ValueError, TypeError) as exc:
                row['exclusion_reason'] = str(exc)
            records.append(row)
    # Prevent duplicated files within one method/optimizer/seed from biasing means.
    keys = Counter((r['case'], r['method'], r['optimizer'], r['seed']) for r in records)
    duplicates = [key for key, count in keys.items() if count > 1]
    if duplicates:
        raise ValueError(f'Duplicate geometry groups: {duplicates}')
    return records


def summarize(records, case):
    cells = []
    for method in METHODS:
        for optimizer in OPTIMIZERS:
            rows = [r for r in records if (r['case'],r['method'],r['optimizer']) == (case,method,optimizer)]
            valid = [r for r in rows if r['included']]
            values = [r['reduction_percent'] for r in valid]
            cells.append(dict(case=case, method=method, optimizer=optimizer,
                n_geometries=len(rows), n_included=len(valid), n_excluded=len(rows)-len(valid),
                n_CL_outside_tolerance=sum(r['CL'] is not None and not r['CL_within_tolerance'] for r in rows),
                n_included_without_confirmed_convergence=sum(r['solver_converged'] is not True for r in valid),
                mean_CD=statistics.mean(r['CD'] for r in valid) if valid else None,
                mean_CL=statistics.mean(r['CL'] for r in valid) if valid else None,
                mean_reduction_percent=statistics.mean(values) if values else None,
                std_reduction_percent=statistics.stdev(values) if len(values)>1 else (0.0 if values else None)))
    return cells
