"""Flowchart of Stage 0 and Algorithm 1 (Fig. S2; reviewer R3-M2c).  Usage: python src/make_fig_flow.py -> output/fig_flow.png"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent / 'output'
fig, ax = plt.subplots(figsize=(7.2, 8.4)); ax.set_xlim(0, 100); ax.set_ylim(-8, 118); ax.axis('off')
BL, GR, OR_, RD = '#d9e6f2', '#e6e6e6', '#fbe5c8', '#f2d5d5'
def box(x, y, w, h, t, fc=BL, fs=7.2): ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='#333', lw=0.8)); ax.text(x, y, t, ha='center', va='center', fontsize=fs, wrap=True)
def dia(x, y, w, h, t, fs=7.0):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], fc='#fff7d6', ec='#333', lw=0.8)); ax.text(x, y, t, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2, t='', dx=1.0, dy=0.6): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', lw=0.9, color='#333')); ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, t, fontsize=6.6, color='#333')
box(50, 113, 62, 7, 'Input: unit table $(n_i, A_i)$, outcomes $D_i$ of the audited units,\npartition rule, tolerances $\\epsilon$, $\\alpha_s$, $\\delta$, $\\kappa_{min}$', GR)
dia(50, 101, 44, 11, 'Stage 0a: >10% of audited\nunits with blank defining count?')
box(88, 101, 22, 8, 'not assessable\n(suppression)', RD); arr(72, 101, 77, 101, 'yes', -2.5, 1.2)
dia(50, 86, 44, 11, 'Boundary LR test\nrejects $\\tau^2=0$ at 5%?')
box(88, 86, 22, 9, 'decline to partition;\nreport detection\ngradient in $n_i$', RD); arr(72, 86, 77, 86, 'no', -2.5, 1.2)
arr(50, 95.5, 50, 91.5, 'no', 1.5, 0)
box(50, 72, 62, 9, 'Stage 0b: $R_i$, expected misclassification $M$, $\\eta_G$, $\\eta_D$,\npredicted spurious-disparity rate $\\hat r$ (Corollary 1)'); arr(50, 80.5, 50, 76.5, 'yes', 1.5, 0)
dia(50, 57, 44, 11, '$M\\leq\\epsilon$ and $\\hat r\\leq\\alpha_s$?'); arr(50, 67.5, 50, 62.5)
box(15, 43, 28, 11, 'Stage 1 (partition branch):\nunadjusted odds ratio on the\nobserved attribute', OR_); arr(32, 54, 15, 49, 'yes', -6, 1.0)
box(57, 43, 46, 12, 'Stage 2 (adjust branch): odds ratio stratified\non exact $n_i$ (20 quantile strata if $m<2{,}000$);\nreference: unadjusted, center split, Prop. 1 gap', OR_); arr(50, 51.5, 55, 49.5, 'no', 1.5, 0.5)
box(50, 28, 78, 7, 'Stages 3-4, supporting evidence: specificity (seven alternative covariates); mechanism\n(existence, temporal stability, sufficiency by simulation)', GR, 6.8); arr(15, 37.5, 28, 31.8); arr(57, 37, 55, 31.8)
box(50, 16.5, 78, 8, 'Decision rule: attenuated margin $\\delta_M$, $\\kappa=\\log\\delta_M/\\log\\delta$, MDE $=\\exp(-2.8\\,\\mathrm{SE}/\\kappa)$;\nequivalence tests against $\\delta_M$ and $\\delta$'); arr(50, 24.2, 50, 20.8)
for k, (x, t) in enumerate(((12, 'attribution\nsupported\n(CI excludes 1,\ncenter split null)'), (37, 'true-scale effect\nof size $\\delta$ excluded\n($\\kappa\\geq\\kappa_{min}$)'), (63, 'measured-partition\neffect excluded;\ntrue scale not\nassessable'), (88, 'inconclusive'))):
    box(x, -1, 22, 11, t, '#dfeedd' if k < 2 else ('#fff1c9' if k == 2 else RD)); arr(50, 12.4, x, 4.8, '', 0, 0)
fig.savefig(OUT / 'fig_flow.png', dpi=200, bbox_inches='tight'); print('written')
