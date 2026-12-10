#!/usr/bin/env python3
"""Collect the numbers that the manuscript quotes from the script outputs into output/numbers.json.
Keys are  <source>.<audit label>.<quantity>.  Parsed sources: the 'key: value' blocks of algorithm1_table_output.txt,
algorithm1_table_cms_output.txt and real_partition_audit_output.txt (one block per '== ' header), plus the worst type I error
of strata_sensitivity_output.txt.  Run from the repository root:  python tools/collect_numbers.py"""
import json, re
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / 'output'
def summary(line):
    """quantities that only the one-line summary carries: delta_M, kappa, power at the margin"""
    out = {}
    m = re.search(r'delta_M = ([\d.]+) \(kappa ([\d.]+)\)', line)
    if m: out['delta_M'] = float(m.group(1)); out['kappa'] = float(m.group(2))
    m = re.search(r'LR p = ([\d.e+-]+)', line)
    if m: out['p_LR'] = float(m.group(1))
    m = re.search(r'Q p = ([\d.e+-]+)', line)
    if m: out['p_Q'] = float(m.group(1))
    m = re.search(r'power at the margin delta_M = ([\d.]+)%', line)
    if m: out['power_margin'] = float(m.group(1)) / 100
    return out
def blocks(fname):
    res, cur = {}, None
    for line in (OUT / fname).read_text().splitlines():
        if line.startswith('== '):
            cur = re.sub(r'\s+', ' ', line[3:].split(';')[0].strip()); res[cur] = {}
        elif cur is not None and 'delta_M' in line and not line.startswith('  '):
            res[cur].update(summary(line))
        elif cur is not None:
            if line.startswith('tau^2 =') or line.startswith('  without the gate: tau^2 ='):
                pass
            m = re.match(r'\s{2}(\w+): (.*)$', line)
            if m:
                k, v = m.groups()
                try: res[cur][k] = float(v)
                except ValueError:
                    m2 = re.match(r'OR ([\d.]+) \[([\d.]+), ([\d.]+)\](?: p=([\d.]+))?', v)
                    res[cur][k] = dict(zip(('OR', 'lo', 'hi', 'p'), [float(x) if x else None for x in m2.groups()])) if m2 else v
    return res
nums = {}
for src in ('algorithm1_table_output.txt', 'algorithm1_table_cms_output.txt', 'real_partition_audit_output.txt'):
    for lab, d in blocks(src).items():
        nums[f'{src.split("_output")[0]}.{lab}'] = d
txt = (OUT / 'strata_sensitivity_output.txt').read_text()
m = re.search(r'Worst type I error over tau > 0\nK\n((?:\S+\s+[\d.]+\n)+)', txt)
nums['strata.worst_type1_tau_pos'] = {a: float(b) for a, b in (l.split() for l in m.group(1).strip().splitlines())}
(OUT / 'numbers.json').write_text(json.dumps(nums, indent=1))
print(f'{len(nums)} blocks written to output/numbers.json')
