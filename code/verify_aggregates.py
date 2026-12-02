#!/usr/bin/env python3
"""Validate code inventory and regenerate all archived numerical tables.

Uses Python's standard library only. Does not read event data or model assets,
execute inference, refit models, search thresholds, or run new bootstraps.
The included hashes establish package consistency, not release authorization.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
sys.dont_write_bytecode = True


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_code(code):
    mp = code / 'candidate_manifest.json'
    manifest = load(mp)
    files = manifest['code_files']
    expected = set(files) | {'candidate_manifest.json', 'evaluate.py'}
    require({p.name for p in code.iterdir()} == expected,
            'Unexpected/missing code entry. Extract the archive into a clean directory.')
    for name, pin in files.items():
        require(Path(name).name == name and not any(x in name for x in ('/', '\\', ':')),
                'Unsafe inventory entry')
        path = code / name
        require(path.is_file() and not path.is_symlink() and digest(path) == pin,
                'Code fingerprint mismatch: ' + name)
    # evaluate.py embeds the manifest hash; including its hash in that manifest
    # would make the two circular. Check the relationship, and use the separately
    # delivered archive SHA-256 to authenticate the exact distributed bytes.
    adapter = code / 'evaluate.py'
    require(adapter.is_file() and not adapter.is_symlink(), 'Missing evaluator')
    pin = re.search(r"^MANIFEST_PIN='([0-9a-f]{64})'$", adapter.read_text(encoding='utf-8'), re.M)
    require(pin is not None and pin.group(1) == digest(mp), 'Evaluator manifest pin mismatch')
    require(len(manifest['bundle_files']) == 26 and len(manifest['processed_data_files']) == 10,
            'External asset inventory mismatch')
    return {'code_entries': len(expected), 'manifest_listed_code_files': len(files),
            'manifest_sha256': digest(mp), 'evaluator_sha256': digest(adapter),
            'external_model_data_hashes_not_verified': True}


def write_tables(out, tables):
    out.mkdir()
    for name, (header, rows) in tables.items():
        require(all(len(row) == len(header) for row in rows), 'CSV row width mismatch: ' + name)
        with (out / (name + '.csv')).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    return {k: len(v[1]) for k, v in tables.items()}


def rejection_check(function, broken, description):
    try:
        function(broken)
    except (ValueError, KeyError, TypeError):
        return
    raise ValueError('Corrupt aggregate was not rejected: ' + description)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir', required=True, type=Path)
    args = p.parse_args()
    code = Path(__file__).resolve().parent
    out = args.out_dir.resolve()
    require(not out.exists() and not out.is_relative_to(code), 'Output must be new and outside code')
    inventory = verify_code(code)
    import development_tables as dev
    import retrospective_tables as ret
    import cohort_tables as coh
    require(all(Path(m.__file__).resolve().parent == code for m in (dev, ret, coh)), 'Unexpected module origin')
    d = load(code / 'development_aggregates.json')
    r = load(code / 'retrospective_aggregates.json')
    a = load(code / 'alarm_aggregates.json')
    c = load(code / 'cohort_aggregates.json')
    dt, rt, at, ct = dev.reconstruct(d), ret.tables(r), ret.alarm_tables(r, a), coh.reconstruct(c)
    # Same frozen final thresholds across the legacy cohort, P5 and TEST sources.
    for arm in ret.ORDER:
        require(d['p5'][arm]['threshold'] == r['models'][arm]['thresholds'][0], 'Primary threshold mismatch')
        require(c['thresholds'][arm] == r['models'][arm]['thresholds'], 'Cohort threshold mismatch')
    # Negative controls for aggregate conservation, completeness and consistency.
    bad = copy.deepcopy(d); bad['localization']['primary_soft_full']['DL']['tp'] += 1
    rejection_check(dev.reconstruct, bad, 'localization count')
    bad = copy.deepcopy(d); del bad['seed_runs']['catboost_observed19_hard']['44']
    rejection_check(dev.reconstruct, bad, 'missing seed')
    bad = copy.deepcopy(d); bad['runtime']['timings']['primary_soft_full']['1']['median_pass_ms_per_query'] *= 2
    rejection_check(dev.reconstruct, bad, 'runtime arithmetic')
    bad = copy.deepcopy(d); bad['target_subsystem']['primary_soft_full']['SLS']['horizons']['5']['true_positives'] += 1
    rejection_check(dev.reconstruct, bad, 'target group count')
    bad = copy.deepcopy(d); bad['localization_bootstrap']['contrasts']['primary_soft_full_minus_full_hard']['DL']['delta'] += .1
    rejection_check(dev.reconstruct, bad, 'paired contrast')
    bad = copy.deepcopy(a); bad['models']['primary_soft_full']['primary_strict_first_alarm']['clean_case_first_alarms'] += 1
    rejection_check(lambda x: ret.alarm_tables(r, x), bad, 'alarm count')
    bad = copy.deepcopy(r); bad['models']['primary_soft_full']['calibration']['ECE_equal_width_10'] += .1
    rejection_check(ret.tables, bad, 'calibration')
    out.mkdir(parents=True, exist_ok=False)
    row_counts = {'development': write_tables(out / 'development', dt),
                  'retrospective': write_tables(out / 'retrospective', {k:(ret.HEADERS[k], v) for k,v in rt.items()} | {k:(ret.ALARM_HEADERS[k], v) for k,v in at.items()}),
                  'cohorts': write_tables(out / 'cohorts', ct)}
    report = {'status':'NINE_MODEL_ARCHIVED_AGGREGATE_REPRODUCTION_PASS', **inventory,
              'table_row_counts':row_counts, 'negative_controls_passed':7,
              'new_training':False, 'new_inference':False, 'new_bootstrap':False,
              'TEST_event_data_read':False, 'independent_evaluation':False,
              'release_authorization_claimed':False}
    (out / 'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(report['status'])


if __name__ == '__main__':
    main()
