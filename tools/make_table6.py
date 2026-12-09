#!/usr/bin/env python3
"""Prints the LaTeX rows of Table 6 (positive control on the panel sizes of Medicare Internal Medicine) from output/positive_control_cms.csv.
Usage: python tools/make_table6.py   (paste the rows into the table environment of main.tex; the full grid is Table S47)"""
import pandas as pd
from pathlib import Path
T = pd.read_csv(Path(__file__).resolve().parents[1] / 'output' / 'positive_control_cms.csv')
T = T[T.det == 'T1']
for a, lab in (('mean age', 'Mean age'), ('female', 'Share female')):
    for _, r in T[T.attr == a].iterrows():
        print(f'{lab} & {r.OR_true:.2f} & {r.median_kappa:.2f} & {r.unadj_rej:.1f} & {r.exactn_rej:.1f} & {r.oracle_strat_rej:.1f} & '
              f'{r.P_supported:.1f} & {r.P_true:.1f} & {r.P_meas:.1f} & {r.P_inconcl:.1f} \\\\')
        lab = ''
    print('\\midrule')
