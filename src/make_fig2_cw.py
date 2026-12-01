from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / 'output'
"""Fig. 2: (a) funnel of provider mean patient age against panel size with the quartile cut-offs and the sampling funnel, (b) detection rate and (c) median panel size by provider patient-age quartile (class-weighted logistic regression)."""
import sys, numpy as np
sys.path.insert(0, str(HERE))
from audit_common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pf = load(); fm = pf.Fraud.values == 1; n = pf.TotalUniqueBene.values.astype(float); age = pf.AvgPatientAge.values
oof = oof_lr(pf, pf.IsExtremeAge.values, strategy='class_weight')
qi = np.digitize(age, np.quantile(age, [.25, .5, .75]), right=True)
rate = [oof[fm & (qi == k)].mean() for k in range(4)]; nf = [int((fm & (qi == k)).sum()) for k in range(4)]
med_f = [np.median(n[fm & (qi == k)]) for k in range(4)]; med_a = [np.median(n[qi == k]) for k in range(4)]
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'font.family': 'DejaVu Sans'})
col = ['#b5483a', '#3f6aa6', '#3f6aa6', '#b5483a']; lab = ['Q1', 'Q2', 'Q3', 'Q4']
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
# (a) funnel
q1, q3 = np.quantile(age, [.25, .75]); outer_ = (age <= q1) | (age > q3); mu_ = age.mean(); SW = 12.7275
ax[0].scatter(np.log10(n[~outer_]), age[~outer_], s=3, color='#3f6aa6', alpha=.35, linewidths=0, label='middle half')
ax[0].scatter(np.log10(n[outer_]), age[outer_], s=3, color='#b5483a', alpha=.35, linewidths=0, label='outer quartiles')
xs = np.linspace(np.log10(n.min()), np.log10(n.max()), 200); ax[0].plot(xs, mu_ + 1.96 * SW / np.sqrt(10 ** xs), 'k:', lw=1); ax[0].plot(xs, mu_ - 1.96 * SW / np.sqrt(10 ** xs), 'k:', lw=1)
ax[0].axhline(q1, color='k', lw=.8, ls='--'); ax[0].axhline(q3, color='k', lw=.8, ls='--')
ax[0].set_xlabel('Panel size (beneficiaries, log scale)'); ax[0].set_ylabel('Provider mean patient age (years)'); ax[0].set_xticks([0, 1, 2, 3]); ax[0].set_xticklabels(['1', '10', '100', '1000'])
ax[0].set_ylim(20, 105); ax[0].text(.02, .97, '(a)', transform=ax[0].transAxes, va='top', fontweight='bold')
ax[0].legend(fontsize=7.5, loc='lower right', frameon=True, markerscale=3, handletextpad=.2, borderpad=.3)
b = ax[1].bar(range(4), rate, color=col, edgecolor='black', linewidth=.8)
for i, (v, k) in enumerate(zip(rate, nf)): ax[1].text(i, v+.015, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
ax[1].set_ylim(0, 1.18); ax[1].set_ylabel('Detection rate'); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(lab)
ax[1].set_xlabel('Age quartile'); ax[1].text(.02, .97, '(b)', transform=ax[1].transAxes, va='top', fontweight='bold')
ax[2].bar(np.arange(4)-.2, med_f, .4, color=col, edgecolor='black', linewidth=.8, label='fraud-labeled')
ax[2].bar(np.arange(4)+.2, med_a, .4, color='white', edgecolor=col, linewidth=1.3, hatch='///', label='all providers')
for i in range(4):
    ax[2].text(i-.2, med_f[i]+3, f'{med_f[i]:.0f}', ha='center', fontsize=8); ax[2].text(i+.2, med_a[i]+3, f'{med_a[i]:.0f}', ha='center', fontsize=8)
ax[2].set_ylim(0, 330); ax[2].set_ylabel('Median panel size'); ax[2].set_xticks(range(4)); ax[2].set_xticklabels(lab)
ax[2].set_xlabel('Age quartile'); ax[2].text(.88, .97, '(c)', transform=ax[2].transAxes, va='top', fontweight='bold')
ax[2].legend(fontsize=7.5, loc='upper left', frameon=False, bbox_to_anchor=(0.0, 1.0))
plt.tight_layout(); plt.savefig(OUT/'fig2.png', dpi=300, bbox_inches='tight')
print(rate, nf, med_f, med_a)
