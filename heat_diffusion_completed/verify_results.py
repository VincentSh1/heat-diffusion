#!/usr/bin/env python3
"""Check coverage and CPU/GPU result agreement after all three scaling jobs."""
import csv
import math
import sys
from pathlib import Path

paths = [Path(p) for p in sys.argv[1:]]
if not paths:
    paths = sorted(Path('.').glob('heat-results-*.csv'))
if not paths:
    sys.exit('No scaling CSV files found.')
records = {}
for path in paths:
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['Storage'] != 'ParallelDisk':
                continue
            mode = 'cpu' if r['Mode'] == 'serial' else r['Mode']
            key = (r['Study'], int(r['Ranks']), mode)
            if key in records:
                sys.exit(f'Duplicate result {key}; select one completed run per configuration.')
            records[key] = r
errors = []
for study in ('strong', 'weak'):
    for ranks in (1,2,4,8,16):
        rows = 8192 if study == 'strong' else 1024*ranks
        pair = []
        for mode in ('cpu','gpu'):
            key = (study, ranks, mode)
            r = records.get(key)
            if r is None:
                errors.append(f'Missing {key}')
                continue
            pair.append(r)
            if r['Result'] != 'SUCCESS' or (int(r['Rows']),int(r['Cols']),int(r['Steps'])) != (rows,4096,100):
                errors.append(f'Failed or mismatched configuration: {key}')
            if int(r['Nodes']) != (1 if ranks<=4 else ranks//4):
                errors.append(f'Unexpected node count: {key}')
            for field in ('LoopSeconds','WriteSeconds','ReadSeconds'):
                if not math.isfinite(float(r[field])) or float(r[field])<=0:
                    errors.append(f'Invalid {field}: {key}')
        if len(pair)==2:
            for field in ('Sum','L2Squared','WeightedSum'):
                if not math.isclose(float(pair[0][field]),float(pair[1][field]),rel_tol=1e-6,abs_tol=1e-5):
                    errors.append(f'CPU/GPU mismatch {study} {ranks} {field}')
# Strong scaling should also preserve the final grid across rank counts.
base = records.get(('strong',1,'cpu'))
if base:
    for (study,ranks,mode),r in records.items():
        if study=='strong':
            for field in ('Sum','L2Squared','WeightedSum'):
                if not math.isclose(float(base[field]),float(r[field]),rel_tol=1e-6,abs_tol=1e-5):
                    errors.append(f'Strong scaling mismatch {ranks} {mode} {field}')
print(f'Found {len(records)} scaling records; expected 20.')
if errors:
    print('\n'.join(errors)); sys.exit(1)
print('PASS: expected configurations, SUCCESS statuses, and numerical diagnostics agree.')
