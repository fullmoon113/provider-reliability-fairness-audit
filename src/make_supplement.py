"""Builds supplement.tex (Tables S1-S47 and Figures S1-S3) from saved outputs and recorded run numbers.
Table ids inside this script are internal; FIRST_CITED at the end renumbers them into the order of first citation in the main text.
Usage: python make_supplement.py OUTDIR   (then run pdflatex twice in OUTDIR)"""
import sys, re
from pathlib import Path
import pandas as pd, numpy as np
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / 'output'
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
REPO_REF = 57   # number of the repository entry in the reference list of the main text (last item); tools/check_consistency.py verifies it
out = []
def w(s=''): out.append(s)
def tab(num, title, note, header, rows, spec=None, small='\\small', after='', need=None, resize=False):
    w(f'\\Needspace{{{need or min(len(rows)+7,45)}\\baselineskip}}'); w(f'\\subsection*{{Table S{num}. {title}}}')
    if note: w(note + '\n')
    spec = spec or ('l' + 'r' * (len(header) - 1))
    w('\\begin{center}' + small + ('\\resizebox{\\textwidth}{!}{' if resize else '')); w(f'\\begin{{tabular}}{{{spec}}}\\toprule')
    w(' & '.join(header) + r' \\ \midrule')
    for r in rows:
        if r == '--': w('\\midrule'); continue
        if isinstance(r, str): w(f'\\multicolumn{{{len(header)}}}{{l}}{{\\emph{{{r}}}}} \\\\'); continue
        w(' & '.join(str(c) for c in r) + r' \\')
    w('\\bottomrule\\end{tabular}' + ('}' if resize else '') + '\\end{center}')
    if after: w(after + '\n')
def pan(t): return t
w(r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}\usepackage{booktabs,amsmath,amssymb,graphicx,array}
\usepackage[T1]{fontenc}\usepackage{lmodern}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
\usepackage{hyperref}\usepackage{needspace}
\title{Supplementary Material\\[2pt]\large Unreliable Aggregate Sensitive Attributes Can Manufacture Fairness Gaps: A Reliability Check for Provider-Level Audits}
\author{}\date{}
\begin{document}\maketitle
\noindent Reference numbers in square brackets refer to the reference list of the main text. Unless stated otherwise, the detection model is logistic regression with class weighting (the primary setting of the main text), the sensitive attribute is the extreme age-mix partition (outer quartiles versus the middle half of providers by mean beneficiary age), the unadjusted result is the odds ratio of detection for extreme versus middle age-mix among fraud-positive providers, and the adjusted result adds log(1+panel size). Odds ratios are given with 95\% confidence intervals where available. Null-simulation settings follow Table~S37 (5,000 replications); planted-effect settings follow Table~4 of the main text (2,000 replications per cell). The true between-provider standard deviation of mean age is $\tau=0.9$ years unless stated otherwise, and the within-provider SD is 12.73.
''')
# S1
tab(1, 'Detection strategy and random seed',
 'Extreme age-mix partition, logistic regression. SMOTE is applied within groups (group-wise) unless stated; the seed affects only the resampling.',
 ['Strategy','Seed','Unadj.\\ OR [95\\% CI]','$p$','Adj.\\ OR [95\\% CI]','$p$','Panel size $p$'],
 [['Class weighting (primary)','42','0.477 [0.282, 0.805]','0.0055','1.018 [0.566, 1.832]','0.952','$1.2\\times10^{-11}$'],'--',
  ['Group-wise SMOTE','42','0.462 [0.264, 0.809]','0.0070','0.823 [0.447, 1.516]','0.533','$6.7\\times10^{-7}$'],
  ['Group-wise SMOTE','1','0.466 [0.269, 0.809]','0.0066','0.835 [0.458, 1.521]','0.555','$3.5\\times10^{-7}$'],
  ['Group-wise SMOTE','7','0.439 [0.252, 0.765]','0.0037','0.776 [0.424, 1.419]','0.410','$7.7\\times10^{-7}$'],
  ['Group-wise SMOTE','99','0.519 [0.299, 0.901]','0.0199','0.811 [0.447, 1.472]','0.490','$1.0\\times10^{-4}$'],
  ['Group-wise SMOTE','2024','0.466 [0.269, 0.809]','0.0066','0.807 [0.444, 1.468]','0.483','$1.6\\times10^{-6}$'],'--',
  ['Pooled SMOTE','42','0.456 [0.271, 0.766]','0.0030','0.993 [0.553, 1.783]','0.982','$2.6\\times10^{-12}$'],
  ['No resampling or weighting','--','0.291 [0.181, 0.469]','$<$0.0001','0.941 [0.529, 1.672]','0.835','$9.7\\times10^{-25}$']],
 after='The unadjusted association is present under every strategy and seed and disappears after adjustment for panel size under every one of them; panel size is strongly associated with detection in every row (last column).')
# S2
tab(2, 'Age effect under restriction to larger providers',
 'Class weighting, no regression adjustment; the sample is restricted to providers above each panel-size threshold and the unadjusted test repeated.',
 ['Minimum panel size (beneficiaries)','Providers','Unadj.\\ OR','$p$'],
 [['$>0$ (all)','506','0.477','0.0055'],['$>10$','488','0.468','0.0075'],['$>20$','458','0.632','0.167'],['$>30$','432','0.612','0.179'],['$>50$','385','0.689','0.413'],['$>100$','281','0.559','0.326']],
 spec='lrrr', after='The unadjusted odds ratio rises from 0.477 to 0.689 as providers up to 50 beneficiaries are excluded and then falls to 0.559 above 100, so the pattern is not monotonic; the interval widens as the sample shrinks and the test loses significance above 20. We do not read the table as a dose-response. The size-adjusted analysis of Table 1 is the primary one.')
# S3
tab(3, 'Temporal stability of measured mean patient age by panel size (primary dataset)',
 'Claims split at 30 June 2009. Mean age is computed over unique beneficiaries in each half, matching the feature definition. This table does not depend on the detection model.',
 ['Minimum unique beneficiaries per half','Providers','Between-half correlation'],
 [['$\\ge1$','5,008','0.101'],['$\\ge5$','3,782','0.238'],['$\\ge10$','2,974','0.297'],['$\\ge20$','2,028','0.348'],['$\\ge30$','1,489','0.407'],['$\\ge50$','940','0.485'],['$\\ge100$','445','0.594']],
 spec='lrr', after='The reliability of a provider\'s measured age composition rises with the number of beneficiaries over which it is computed, as the aggregation mechanism of Section III predicts.')
# S4
mb = {}
for ln in (OUT / 'mitigation_burden_output.txt').read_text().split('\n')[1:]:
    q = ln.split()
    if len(q) == 4: mb[q[0]] = [float(x) for x in q[1:]]
def f3(k): return f'{mb[k][0]:.3f}', f'{mb[k][1]:.3f}'
tab(4, 'Fairness metrics and investigation burden before and after equalized-odds mitigation',
 'Exponentiated-gradient reduction ($\\epsilon=0.02$, 30 iterations), applied to the class-weighted logistic regression; the mitigated classifier is randomized, so the table reports means over 30 prediction draws. Gaps are between the middle and extreme age-mix groups.',
 ['Metric','Before','After'],
 [['Equalized-odds difference', *f3('eod')], ['Demographic parity difference', *f3('dpd')], ['F1', *f3('f1')],
  '--', ['Recall, middle age-mix', *f3('recall_mid')], ['Recall, extreme age-mix', *f3('recall_ext')],
  ['False-positive rate, middle age-mix', *f3('fpr_mid')], ['False-positive rate, extreme age-mix', *f3('fpr_ext')],
  ['Flag rate, middle age-mix', *f3('flag_mid')], ['Flag rate, extreme age-mix', *f3('flag_ext')], ['Flag rate, all providers', *f3('flag_all')],
  ['Precision, middle age-mix', *f3('ppv_mid')], ['Precision, extreme age-mix', *f3('ppv_ext')]],
 spec='lrr', after=f'Bootstrap (3,000 resamples of the 5,410 providers): recall gap (middle minus extreme) 0.100, 95\\% CI [0.028, 0.181]. After mitigation the equalized-odds difference is 0.031 (SD {mb["eod"][2]:.3f} over draws; reduced in 30 of 30 draws). Mitigation closes the gap by lowering recall in both groups, more in the middle group ({mb["recall_mid"][0]:.3f} to {mb["recall_mid"][1]:.3f}) than in the extreme group ({mb["recall_ext"][0]:.3f} to {mb["recall_ext"][1]:.3f}), and it raises the false-positive rate and the flag rate in both groups, so more providers without a fraud label are investigated (script mitigation\\_burden.py).')
def sub(title, header, rows, spec=None, size='\\small'):
    w(f'\\Needspace{{{min(len(rows)+5,48)}\\baselineskip}}'); w(f'\\textbf{{{title}}}\\nopagebreak'); w('\\begin{center}' + size); w(f'\\begin{{tabular}}{{{spec or "l"+"r"*(len(header)-1)}}}\\toprule'); w(' & '.join(header)+r' \\ \midrule')
    for r in rows:
        if r == '--': w('\\midrule'); continue
        w(' & '.join(map(str,r))+r' \\')
    w('\\bottomrule\\end{tabular}\\end{center}')
_ms = {}
for _l in (OUT / 'mitigation_size_groups_output.txt').read_text().splitlines()[1:]:
    _p = _l.split()
    if len(_p) >= 3 and _p[0] not in ('metric',): _ms[_p[0]] = (float(_p[1]), float(_p[2]), float(_p[3]) if len(_p) > 3 else 0.0)
sub('Panel D. The same constraint imposed across panel-size quartiles instead of age-mix groups (\\texttt{mitigation\\_size\\_groups.py}; means over 30 draws)',['Metric','Before','After'],
 [['Equalized-odds difference, age-mix groups', f'{_ms["eod_age"][0]:.3f}', f'{_ms["eod_age"][1]:.3f}'], ['Equalized-odds difference, panel-size quartiles', f'{_ms["eod_size"][0]:.3f}', f'{_ms["eod_size"][1]:.3f}'],
  ['Recall, middle age-mix', f'{_ms["recall_mid"][0]:.3f}', f'{_ms["recall_mid"][1]:.3f}'], ['Recall, extreme age-mix', f'{_ms["recall_ext"][0]:.3f}', f'{_ms["recall_ext"][1]:.3f}'],
  ['False-positive rate, middle age-mix', f'{_ms["fpr_mid"][0]:.3f}', f'{_ms["fpr_mid"][1]:.3f}'], ['False-positive rate, extreme age-mix', f'{_ms["fpr_ext"][0]:.3f}', f'{_ms["fpr_ext"][1]:.3f}'],
  ['F1', f'{_ms["f1"][0]:.3f}', f'{_ms["f1"][1]:.3f}'], ['Flag rate, all providers', f'{_ms["flag_all"][0]:.3f}', f'{_ms["flag_all"][1]:.3f}']], spec='lrr')
w('Constraining panel-size quartiles lowers the age gap as well, at a larger cost in recall and F1, because fraud prevalence rises steeply across the quartiles.\n')
# S5
tab(5, 'Robustness to outcome specification',
 'The binary detection indicator is replaced by continuous alternatives (ordinary least squares on the extreme age-mix indicator, fraud-positive providers).',
 ['Outcome','Unadj.\\ coefficient ($p$)','Adj.\\ coefficient ($p$)'],
 [['Predicted fraud probability','$-0.134$ ($2.5\\times10^{-8}$)','$-0.016$ (0.454)'],['Percentile rank of predicted probability','$-0.177$ ($1.1\\times10^{-9}$)','$-0.011$ (0.629)']],
 spec='lrr', after='The pattern does not depend on thresholding the model output.')
# S6
tab(6, 'Data integrity verification',
 'Checks on the primary dataset (Kaggle; four training files).',
 ['Check','Result'],
 [['Duplicate rows','0'],['Referential integrity (claims to beneficiaries and providers)','100\\%'],['Date of death missing','98.97\\%'],['Beneficiary age (years)','26.1 to 101.0, median 74.3'],['Length of stay (days)','mean 5.67, maximum 35'],['Gender codes','\\{1, 2\\}'],['Race codes (count)','1: 117,057; 2: 13,538; 3: 5,059; 5: 2,902'],['Largest absolute correlation with a training feature','0.130 (female ratio)'],['Fold prevalence across cross-validation folds','9.33\\% to 9.43\\%'],['Beneficiaries under 65','15.65\\% (of whom 14.8\\% carry the renal indicator)']],
 spec='ll')
# S7
w('\\Needspace{12\\baselineskip}'); w('\\subsection*{Table S7. Sensitivity of the null simulation}')
w('All panels use 5,000 replications unless stated; unadjusted = share of replications with a significant extreme age-mix disparity ($p<0.05$) before adjustment, adjusted = after adding log(1+panel size). Nominal level is 5\\%.\n')
def sub(title, header, rows, spec=None, size='\\small'):
    w(f'\\Needspace{{{min(len(rows)+5,48)}\\baselineskip}}'); w(f'\\textbf{{{title}}}\\nopagebreak'); w('\\begin{center}' + size); w(f'\\begin{{tabular}}{{{spec or "l"+"r"*(len(header)-1)}}}\\toprule'); w(' & '.join(header)+r' \\ \midrule')
    for r in rows:
        if r == '--': w('\\midrule'); continue
        w(' & '.join(map(str,r))+r' \\')
    w('\\bottomrule\\end{tabular}\\end{center}')
sub('Panel A. True between-provider SD of mean age ($\\tau$)',['$\\tau$ (years)','Unadjusted \\%','Adjusted \\%'],
 [['0','96.9','4.62'],['0.5','94.9','4.46'],['0.9 (main)','87.1','4.30'],['1.0','83.9','4.40'],['2.0','43.7','4.92'],['4.0','12.4','4.96'],['6.0','7.4','5.30']])
sub('Panel B. Strength of the panel-size effect on detection ($\\tau=0.9$; multiples of the main slope 1.213)',['Slope multiple','Unadjusted \\%','Adjusted \\%','Median unadj.\\ OR'],
 [['0.50','47.0','4.66','0.633'],['0.75','72.7','4.52','0.517'],['1.00 (main)','87.1','4.32','0.431'],['1.25','93.9','4.44','0.369'],['1.50','96.9','4.72','0.324']])
w('Panels A and B were run with separate random seeds, so the main setting ($\\tau=0.9$, slope multiple 1.00) appears with 4.30\\% adjusted rejection in Panel A and 4.32\\% in Panel B, which differ by Monte Carlo error.\n')
sub('Panel C. Reliability regimes calibrated to CMS data',['Regime','$\\tau$','Median unadj.\\ OR [interval]','Unadj.\\ \\%','Adj.\\ \\%'],
 [['Homogeneous specialty','1.65','0.572 [0.343, 0.976]','57.1','4.78'],['Specialty median','3.47','0.777 [0.470, 1.315]','16.6','4.90'],['Pooled specialties','4.85','0.853 [0.519, 1.439]','9.1','4.70'],
  ['Specialty median, panels $\\ge$11 (n = 3,825)','3.47','--','7.0','5.28'],['Specialty median, panels $\\ge$50 (n = 1,713)','3.47','--','4.4','4.40'],['Homogeneous, panels $\\ge$11','1.65','--','23.6','5.24'],['Homogeneous, panels $\\ge$50','1.65','--','6.3','4.82']])
w('The median panel size is 25 beneficiaries in the full simulated population and 43 and 104 in the restricted populations above. Under the specialty-median regime the unadjusted rate approaches the nominal level once small panels are excluded.\n')
pe = pd.read_csv(OUT / 'planted_effect_power.csv')
from decimal import Decimal, ROUND_HALF_UP
def HU(x, nd=1): return str(Decimal(repr(round(float(x), 6))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
def fm(x): return '--' if pd.isna(x) else HU(x)
cols = [('naive_rej','Unadj.'),('adjusted_rej','Size-adj.'),('stratified_rej','Strat.'),('shrunken_rej','Shrunken'),('RC_rej','Reg.\\ calib.'),('RCnosize_rej','Calib., no size'),('postdraw_rej','Post.\\ draw'),('procedure_rej','Procedure'),('oracle_rej','Oracle')]
nrep = int(pe.reps.iloc[0])
w(f'\\Needspace{{10\\baselineskip}}\\textbf{{Panel D. Planted effect: rejection rate (\\%) of the age-mix partition at the 5\\% level, {nrep:,} replications per cell (type I error at OR = 1)}}\n')
w('Audits: primary (5,410 providers, about 506 fraud-labeled), large (40,000 providers, about 3,700 labeled) and high-reliability (20,000 providers drawn from panels of at least 101 beneficiaries, $\\tau=4.85$). $\\rho$ is the correlation between true provider mean age and standardized log panel size (0.24 is the coupling observed in CMS). Monte Carlo standard error of a rejection rate near 5\\% is 0.5 percentage points. Columns: Unadj., outer-quartile partition of the observed age with no control; Size-adj., the same with log panel size added; Strat., the same stratified on exact panel size (20 quantile strata for the primary audit), the audit estimate of Algorithm 1; Shrunken, outer quartiles of the empirical Bayes estimate with log panel size as covariate; Reg.\\ calib., the posterior probability of the true outer group, with log panel size added; Calib., no size, the same probability without the size term; Post.\\ draw, outer quartiles of one posterior draw of the true age; Procedure, Algorithm 1 as a whole (shown only where it attributes); Oracle, the true age. ``--\'\' marks cells where Algorithm 1 declined in every replicate.\n')
for kind, ttl in (('primary','Primary audit'),('large','Large audit'),('highrel','High-reliability audit')):
    q = pe[pe.audit == kind]
    if kind == 'primary': q = q[q.tau > 0].copy()
    rows = []
    for _, r in q.sort_values(['rho','tau','OR_true'], ascending=[True,True,False]).iterrows():
        rows.append([f'{r.rho:.2f}', f'{r.tau:.2f}', f'{r.OR_true:.1f}'] + [fm(r[c]) for c, _ in cols])
    sub(ttl, ['$\\rho$','$\\tau$','OR']+[h for _, h in cols], rows, spec='rrr' + 'r'*len(cols), size='\\footnotesize')
def _cs(kind):
    q = pe[pe.audit == kind].sort_values(['rho','tau','OR_true'], ascending=[True,True,False]); rows = []
    _lab = {'primary': 'Primary', 'large': 'Large', 'highrel': 'High-rel.'}[kind]
    for _, r in q.iterrows(): rows.append([_lab, f'{r.rho:.2f}', f'{r.tau:.2f}', f'{r.OR_true:.1f}'] + [fm(r[c]) for c in ('P_decline','P_supported','P_noeffect','P_measonly','P_inconclusive')] + [f'{r.kappa_med:.2f}' if r.audit != 'primary' or r.tau > 0 else '--'])
    return rows
sub('Panel D2. Conclusions of Algorithm 1 (\\% of replicates): declined to partition, attribution supported, effect of size 0.70 excluded at the true scale (Excl.), excluded on the measured partition only (Meas.; the true-scale effect is not assessable because $\\kappa<0.5$), inconclusive; median share $\\kappa$ of the planted effect that survives on the measured groups', ['Audit','$\\rho$','$\\tau$','OR','Declined','Supported','Excl.','Meas.','Inconcl.','Median $\\kappa$'], _cs('primary') + ['--'] + _cs('large') + ['--'] + _cs('highrel'), spec='lrrrrrrrrr', size='\\scriptsize\\renewcommand{\\arraystretch}{0.92}')
_nl = pe[(pe.OR_true == 1) & (pe.tau > 0)]; _pr = pe[(pe.audit == 'primary') & (pe.tau > 0) & (pe.rho == 0) & (pe.OR_true == 0.7)]; _lg = pe[(pe.audit == 'large') & (pe.OR_true == 0.7)]
w(f'The branch is "adjust" in every replicate of the primary and large audits and "partition" in every replicate of the high-reliability audit; at $\\tau=0$ the rule declines to partition in {HU(pe[pe.tau == 0].P_decline.iloc[0])}\\% of replicates, and the stratified estimate alone would reject in {HU(pe[pe.tau == 0].stratified_rej.iloc[0])}\\%, because 20 quantile strata do not absorb a group membership that is itself a function of panel size when there is no true variance. Under the null, attribution is supported in at most {HU(_nl.P_supported.max())}\\% of replicates in any cell, and the stratified rejection rate lies between {HU(_nl[_nl.audit != "highrel"].stratified_rej.min())}\\% and {HU(_nl[_nl.audit != "highrel"].stratified_rej.max())}\\% in the primary and large audits (Monte Carlo standard error 0.5 points at 5\\%). "Excl." is the conclusion that an effect of size 0.70 is excluded at the true scale: at a true odds ratio of 0.70 it is reached in {_lg.P_noeffect.min():.0f}\\% to {_lg.P_noeffect.max():.0f}\\% of large-audit replicates and never in the primary audit. In most large-audit cells the effect is excluded on the measured partition only ("Meas."), because the measured partition of an unreliable attribute carries an attenuated effect ($\\kappa<\\kappa_{{\\min}}$). At $\\tau=0.9$ no estimator on the observed attribute has power in the primary audit: the stratified rejection rate at a true odds ratio of 0.7 is {HU(_pr.stratified_rej.min())}\\% to {HU(_pr.stratified_rej.max())}\\% across the four values of $\\tau$, against {HU(_pr.oracle_rej.min())}\\% to {HU(_pr.oracle_rej.max())}\\% for the oracle. The posterior-draw partition and the regression calibration with a size term are conservative or have low power throughout, and the shrunken estimate has lower power than the size-adjusted estimate in most primary-audit cells, which is why the audit estimate of Algorithm 1 is the stratified one. Panel D rounds every rate once, at one decimal, from the file written by \\texttt{{planted\\_effect\\_power.py}}.\n')
_sw2 = pd.read_csv(OUT / 'stepwise_size_adjustment.csv')
sub('Panel E. Size adjustment when detection depends on panel size through a step function (\\texttt{stepwise\\_size\\_adjustment.py}; rejection rate, \\%, 2,000 replicates per cell, $\\tau=0.90$)', ['Audited units','Detector $h(n)$','OR','Unadj.','Log-linear','Spline','Stratified'],
 [[f'{int(r.m):,}', r.h, f'{r.OR_true:.1f}', fm(r.naive), fm(r.linear), fm(r.spline), fm(r.stratified)] for _, r in _sw2.iterrows()], spec='rlrrrrr', size='\\footnotesize')
w('The detector is a boosted classifier fitted on log panel size to the detections of the labeled providers of the primary dataset (boosted) or a step at the median panel size (threshold). Stratified is the Mantel--Haenszel estimate on exact panel size (20 quantile strata for 506 units, exact panel size from 2,000 units upward). Under the null the spline adjustment rejects in up to ' + f'{_sw2[(_sw2.OR_true == 1) & (_sw2.m >= 20000)].spline.max():.1f}' + '\\% and the log-linear adjustment in up to ' + f'{_sw2[(_sw2.OR_true == 1)].linear.max():.1f}' + '\\% of the large audits, whereas the stratified estimate stays between ' + f'{_sw2[_sw2.OR_true == 1].stratified.min():.1f}' + '\\% and ' + f'{_sw2[_sw2.OR_true == 1].stratified.max():.1f}' + '\\%.\n')
# S8
tab(8, 'Sensitivity to the functional form of panel size',
 'Adjusted odds ratio for extreme age-mix, class weighting.',
 ['Panel size term','Adj.\\ OR [95\\% CI]','$p$'],
 [['None (unadjusted)','0.477 [0.282, 0.805]','0.0055'],['$\\log(1+n)$ (primary)','1.018 [0.566, 1.832]','0.952'],['$n$ (raw)','0.919 [0.528, 1.602]','0.767'],['$\\sqrt n$','1.003 [0.568, 1.772]','0.991'],['Quadratic in $\\log(1+n)$','1.030 [0.576, 1.839]','0.921'],['Natural cubic spline, 4 df','1.022 [0.572, 1.827]','0.942'],['Decile indicators (9)','0.984 [0.543, 1.783]','0.957'],['$1/n$','0.614 [0.353, 1.068]','0.084']],
 spec='lrr', after='Stratified comparison without regression: the stratum-weighted detection gap is 0.002 across panel-size quartiles and 0.020 across deciles, against 0.100 unstratified. The Mantel--Haenszel common odds ratio is 0.949 across quartiles and 0.984 across deciles, against 0.477 unstratified. Only the $1/n$ form leaves a residual association, and it remains non-significant.')
# S9
w('\\Needspace{14\\baselineskip}'); w('\\subsection*{Table S9. Replication of the aggregation mechanism in CMS data and decomposition of the flag-rate gaps}')
w('Medicare Physician and Other Practitioners public use file. Two independent year pairs: 2018--2019 (1,045,831 providers present in both years) and 2021--2022 (1,105,159 providers present in both years). Providers serving fewer than eleven beneficiaries are suppressed by CMS.\n')
sub('Panel A. Stability of provider mean beneficiary age by panel size',['Panel size band','SD of year change 2018--19','SD 2021--22','Correlation 2018--19','Correlation 2021--22'],
 [['11--20','4.29','4.16','0.892','0.882'],['21--50','3.14','3.03','0.905','0.898'],['51--100','2.33','2.19','0.915','0.904'],['101--200','1.76','1.64','0.925','0.906'],['201--500','1.26','1.19','0.942','0.920'],['$>500$','0.80','0.83','0.961','0.938']])
sub('Panel B. Within specialty: year-to-year correlation in the lowest and highest panel-size quartile',['Specialty','2018--19 low','2018--19 high','2021--22 low','2021--22 high'],
 [['CRNA','0.606','0.815','0.537','0.769'],['Anesthesiology','0.679','0.911','0.649','0.878'],['Emergency medicine','0.759','0.919','0.728','0.887'],['Physician assistant','0.788','0.933','0.778','0.904'],['Family practice','0.836','0.947','0.812','0.926'],['Physical therapist','0.808','0.884','0.817','0.861'],['Internal medicine','0.846','0.950','0.837','0.940'],['Nurse practitioner','0.852','0.949','0.856','0.934']])
w('The ordering holds in all eight groups and in both year pairs (sixteen of sixteen comparisons).\n')
sub('Panel C. Implied within-provider SD, sampling share and simulation $\\tau$',['Group','Implied $\\sigma_w$ 18--19 / 21--22','Sampling share \\% 18--19 / 21--22','$\\tau$ used'],
 [['All providers','12.92 / 12.51','6.3 / 7.6','--'],['CRNA','13.23 / 12.29','29.2 / 36.8','1.65'],['Anesthesiology','13.78 / 12.69','20.0 / 24.4','2.11'],['Emergency medicine','17.00 / 16.16','12.2 / 15.5','3.07'],['Physician assistant','15.15 / 14.58','11.6 / 14.3','4.13'],['Family practice','13.80 / 13.28','9.7 / 12.5','3.67'],['Physical therapist','10.01 / 9.52','15.3 / 15.4','3.26'],['Internal medicine','13.96 / 13.06','8.3 / 9.7','3.73'],['Nurse practitioner','16.65 / 15.49','7.9 / 8.5','6.22'],['Pooled (simulation)','--','--','4.85'],['Specialty median (simulation)','--','--','3.47'],['Primary dataset','12.73','96.2','0.90']])
w('The sampling share is 8.5\\% by the variance-ratio route of Section III-A (the reciprocal of the unweighted variance ratio of 11.8 in the 2022 file, 1,230,293 providers with more than ten beneficiaries, $\\sigma_w=12.52$ years; \\texttt{cms\\_stage0\\_sweep.py}) and 6.3\\% to 7.6\\% by the paired-year route.\n')
_dc = pd.read_csv(OUT / 'cms_artifact_decomposition.csv'); _dc = _dc[_dc.fails_stage0]
def _dr(lab, g):
    r = [lab]
    for det in ('T1', 'T2'):
        x = g[g.detector == det]
        r += [f'{x.obs_unadj.median():.2f}', f'{x.draw_median.median():.2f}', f'{x.artifact.median():.2f}', f'{x.pred_P1.median():.2f}', f'{x.pred_P2.median():.2f}']
    return r
sub('Panel D. Decomposition of the flag-rate gaps of the Medicare audit into a measurement component and a composition component (\\texttt{cms\\_artifact\\_decomposition.py}; median log odds ratio over the audits that fail Stage 0)',
 ['Attribute', 'T1 obs.', 'T1 draw', 'T1 artifact', 'T1 P1', 'T1 P2', 'T2 obs.', 'T2 draw', 'T2 artifact', 'T2 P1', 'T2 P2'],
 [_dr(a_.replace('65-74', '65--74').replace('75-84', '75--84'), _dc[_dc.attribute == a_]) for a_ in ['female','age 65-74','age 75-84','mean age','non-White','dual-eligible']] + [_dr('All failing audits', _dc)], spec='lrrrrrrrrrr', size='\\footnotesize')
w('Obs.: observed unadjusted log odds ratio of the outer-versus-middle partition on the measured attribute. Draw: median over 1,000 posterior draws of the attribute, under a mean that trends with panel size, of the log odds ratio of the partition on the draw, which carries no size artifact (Proposition 2a). Artifact: Obs. minus Draw. P1 and P2: predictions of Proposition 1 with a constant mean and with the mean trend. Each entry is a median over audits (the artifact is the median of the per-audit difference), so the columns need not add up. By attribute the artifact component departs from the prediction for the share of non-White beneficiaries, whose White counts are blank for most small providers, and for the share dual-eligible. ' + f'Across the audits that fail Stage 0 the artifact component correlates with P2 at {_dc[_dc.detector == "T1"].artifact.corr(_dc[_dc.detector == "T1"].pred_P2):.2f} for T1 and {_dc[_dc.detector == "T2"].artifact.corr(_dc[_dc.detector == "T2"].pred_P2):.2f} for T2. ' + 'Replacing the quadratic logistic detection curve by the mean flag rate within 40 equal-count bins of log panel size, a post hoc change, moves the median P2 prediction to ' + f'{_dc[_dc.detector == "T1"].pred_P2_emph.median():.2f} for T1 and {_dc[_dc.detector == "T2"].pred_P2_emph.median():.2f} for T2.\n')
_o3 = pd.read_csv(OUT / 'flag_rate_observed_2023.csv'); _p3 = pd.read_csv(OUT / 'flag_rate_predictions_2023.csv')
def _c3(det):
    a = _o3[_o3.detector == det]; f = a[a.fails_stage0]
    return [f'{len(a)} / {len(f)}', f'{(np.sign(a.obs_unadj) == np.sign(a.pred_P1)).mean() * 100:.1f} / {(np.sign(a.obs_unadj) == np.sign(a.pred_P2)).mean() * 100:.1f}',
            f'{f.obs_unadj.median():.2f} / {f.pred_P1.median():.2f} / {f.obs_unadj.median() / f.pred_P1.median():.1f}', f'{np.corrcoef(a.pred_P1, a.obs_unadj)[0, 1]:.2f} / {np.polyfit(a.pred_P1, a.obs_unadj, 1)[0]:.2f}',
            f'{int(f.criterion_holds.sum())}', f'{int((f.p_unadj < .05).sum())} / {int((f.p_adj < .05).sum())} / {int((f.p_exact < .05).sum())}']
_t1, _t2 = _c3('T1'), _c3('T2')
sub('Panel E. Out-of-time check on the 2023 file (\\texttt{flag\\_rate\\_predict.py} and \\texttt{flag\\_rate\\_observe.py} with \\texttt{CMS\\_YEAR=2023}; predictions deposited in GitHub commit 620173e before the observation was run)', ['Measure', 'T1', 'T2'],
 [['Audits / audits failing Stage 0', _t1[0], _t2[0]], ['Sign agreement with P1 / P2 (\\%)', _t1[1], _t2[1]], ['Median observed / predicted (P1) log OR over failing audits, ratio', _t1[2], _t2[2]],
  ['Correlation / slope of observed on P1 (all audits)', _t1[3], _t2[3]], ['Failing audits that meet the prediction criterion', _t1[4], _t2[4]],
  ['Failing audits significant: unadjusted / spline / exact $n$', _t1[5], _t2[5]]], spec='lrr', size='\\footnotesize')
w('Data year 2023 (1,134,912 providers with more than ten beneficiaries that are also in the 2022 file); 262 providers excluded on or after 2024-01-01 are the positive labels, and the audited units are the other providers. The criteria were deposited with the predictions (\\texttt{output/flag\\_rate\\_prereg\\_2023.md}): sign agreement of at least 75\\% (not reached), an observed-to-predicted ratio above 1.5 (reached), the number of failing audits that meet the 2022 prediction criterion (reported without a threshold), and at most 5 of 40 significant T1 audits after stratification on exact panel size (reached). Exact $n$: Mantel--Haenszel on exact panel size.\n')
# S10
tab(10, 'Maximum likelihood and Firth penalized likelihood',
 'Firth\'s penalized likelihood removes the first-order small-sample bias of maximum likelihood and remains finite under separation. Fraud-positive subgroups number 129, 56 and 103 providers. $p$-values in parentheses; for Firth they are penalized likelihood-ratio tests.',
 ['Partition','ML unadj.\\ (p)','Firth unadj.\\ (p)','ML adj.\\ (p)','Firth adj.\\ (p)'],
 ['Panel A. Sensitive-attribute partitions',['Extreme age-mix','0.477 (0.0055)','0.475 (0.0061)','1.018 (0.952)','1.010 (0.974)'],['High-elderly (top quartile)','0.444 (0.0166)','0.437 (0.0186)','0.807 (0.568)','0.793 (0.535)'],['High-minority (top quartile)','1.187 (0.601)','1.158 (0.647)','1.464 (0.285)','1.424 (0.304)']],
 spec='lrrrr')
sub('Panel B. Specificity: adjusted extreme age-mix effect when each alternative characteristic is used as the control',
 ['Control variable','$p$ (ML)','Holm (ML)','$p$ (Firth)','Holm (Firth)'],
 [['Panel size (log)','0.952','0.952','0.974','0.974'],['Mean length of stay','0.0004','0.0031','0.0004','0.0030'],['Chronic conditions','0.0023','0.0163','0.0022','0.0152'],['Claims per beneficiary (log)','0.0043','0.0207','0.0041','0.0189'],['Inpatient beneficiaries (log)','0.0025','0.0163','0.0026','0.0154'],['Outpatient reimbursement (log)','0.0115','0.0288','0.0109','0.0264'],['Deceased ratio','0.0041','0.0207','0.0038','0.0189'],['Female ratio','0.0096','0.0288','0.0088','0.0264']],
 spec='lrrrr')
w('In Panel B each row gives the $p$-value for the extreme age-mix effect when the named characteristic replaces panel size as the control variable (heavy right-skewed characteristics enter on the log scale, as panel size does); Holm adjustment over the eight rows. The age-mix effect stays significant after Holm correction when any of the seven alternatives is the control, and disappears only when panel size is. Joint model with all seven alternatives: extreme age-mix OR 0.475 [0.234, 0.965], $p=0.040$; adding panel size, 0.716 [0.250, 2.045], $p=0.532$. The adjusted age-mix estimate has standard error 0.300 on the log scale; the smallest odds ratio detectable at 80\\% power is 0.432. An equivalence test (TOST) against odds ratios of 0.8 and 1.25 gives $p=0.247$, so equivalence is not established.' + '\n')
# S11
tab(11, 'Sensitivity of the adjusted age effect to label-selection strength',
 'The analysis conditions on a positive fraud label. If the probability of receiving a label scales with panel size, conditioning on it can induce association among other causes. Each row reweights fraud-positive providers by an assumed selection probability proportional to $\\exp(-\\gamma z)$, with $z$ the standardized log panel size. Robust (sandwich) $p$-values.',
 ['$\\gamma$','Adj.\\ OR (extreme age-mix)','$p$'],
 [['0','1.018','0.953'],['0.25','1.036','0.909'],['0.50','1.064','0.852'],['1.0','1.139','0.754'],['1.5','1.199','0.744'],['2.0','1.192','0.815']],
 spec='lrr', after='The adjusted extreme age-mix association is non-significant at every selection strength.')
# S12
import json as _json, re as _re2
_t = (OUT / 'leie_cms_check_output.txt').read_text()
def _blk(tag):
    i = _t.index(tag); j = _t.find('Stage 1-2', i + 5); return _t[i:] if j < 0 else _t[i:j]
def _or(blk, part, kind):
    m = _re2.search(part + r'\s+' + kind + r'\s+OR ([\d.]+) \[([\d.]+), ([\d.]+)\]', blk); return f'{float(m.group(1)):.2f} [{float(m.group(2)):.2f}, {float(m.group(3)):.2f}]'
bx, bi = _blk('Stage 1-2 [age excluded'), _blk('Stage 1-2 [age included')
rec = float(_re2.search(r'recall overall ([\d.]+)', bx).group(1)) * 100
sl = _re2.search(r'slope of the top-10% rule among excluded providers: (-?[\d.]+) per SD of log panel size \[(-?[\d.]+), (-?[\d.]+)\], p=([\d.]+)', _t)
pred = float(_re2.search(r'Prop\. 1 prediction[^:]*: OR ([\d.]+)', _t).group(1))
sd = [_json.loads(l) for l in (OUT / 'leie_seeds_output.txt').read_text().splitlines() if l.strip()]
def rg(k, f=lambda v: f'{v:.2f}'):
    v = np.array([x[k] for x in sd]); return f'{f(v.min())} to {f(v.max())} (median {f(np.median(v))})'
LEIE_SLOPE_TEX = f'$-{abs(float(sl.group(1))):.2f}$' if float(sl.group(1)) < 0 else f'${float(sl.group(1)):.2f}$'
_tf = (OUT / 'leie_cms_check_fraudtypes_output.txt').read_text()
_bxf = _tf[_tf.index('Stage 1-2 [age excluded'):_tf.index('Stage 1-2 [age included')]
_bif = _tf[_tf.index('Stage 1-2 [age included'):]
_recf = float(_re2.search(r'recall overall ([\d.]+)', _bxf).group(1)) * 100
_npos_f = _re2.search(r'LEIE-positive after 2023-01-01: (\d+)', _tf).group(1)
_slf = _re2.search(r'slope of the top-10% rule among excluded providers: (-?[\d.]+) per SD of log panel size \[(-?[\d.]+), (-?[\d.]+)\], p=([\d.]+)', _tf)
tab(12, 'External check against the OIG exclusion list (LEIE)',
 'Providers in the 2021--2022 CMS file whose NPI appears in the OIG List of Excluded Individuals and Entities with an exclusion date from 1 January 2023: 416 of 1,105,159. A gradient-boosting classifier flags the top 10\\% of providers by out-of-fold score; odds ratios compare the share flagged among excluded providers. Reference run (seed 42), then the range over seeds 1 to 20 of the model fit.',
 ['Quantity','Reference run','Seeds 1--20: range (median)'],
 ['Age excluded from the model',
  ['Excluded providers flagged (recall), \\%', f'{rec:.1f}', rg('recall', lambda v: f'{100*v:.1f}')],
  ['Extreme age-mix, flagged: OR [95\\% CI], unadjusted', _or(bx, 'outer quartiles', 'unadjusted'), rg('or_unadj')],
  ['Extreme age-mix, adjusted for log panel size', _or(bx, 'outer quartiles', r'adj\. panel size'), rg('or_adj')],
  ['Outer age deciles versus the rest, unadjusted', _or(bx, 'outer deciles', 'unadjusted'), '--'],
  ['Outer age deciles, adjusted', _or(bx, 'outer deciles', r'adj\. panel size'), '--'],
  ['Size slope of the flag among excluded providers, per SD of log panel size', f'{LEIE_SLOPE_TEX} [${float(sl.group(2)):.2f}$, ${float(sl.group(3)):.2f}$], $p={float(sl.group(4)):.3f}$'.replace('$-', '$-'), rg('slope', lambda v: ('$-$' if v < 0 else '') + f'{abs(v):.2f}')],
  ['Proposition 1: predicted OR for the extreme age-mix partition', f'{pred:.2f}', '--'],
  '--', 'Age included as a model input',
  ['Extreme age-mix, flagged: OR [95\\% CI], unadjusted', _or(bi, 'outer quartiles', 'unadjusted'), '--'],
  ['Adjusted for log panel size', _or(bi, 'outer quartiles', r'adj\. panel size'), '--'],
  ['Outer age deciles, unadjusted', _or(bi, 'outer deciles', 'unadjusted'), '--'],
  '--', f'Restricted to fraud-related exclusion types (1128(a)(1), (a)(3), (b)(1), (b)(7); {_npos_f} providers), age excluded',
  ['Excluded providers flagged (recall), \\%', f'{_recf:.1f}', '--'],
  ['Extreme age-mix, flagged: OR [95\\% CI], unadjusted', _or(_bxf, 'outer quartiles', 'unadjusted'), '--'],
  ['Adjusted for log panel size', _or(_bxf, 'outer quartiles', r'adj\. panel size'), '--'],
  ['Size slope of the flag among excluded providers, per SD of log panel size', f'${float(_slf.group(1)):.2f}$ [${float(_slf.group(2)):.2f}$, ${float(_slf.group(3)):.2f}$], $p={float(_slf.group(4)):.3f}$'.replace('$-', '$-'), '--'],
  ['Age included as an input: extreme age-mix, unadjusted', _or(_bif, 'outer quartiles', 'unadjusted'), '--'],
  ['Age included, adjusted for log panel size', _or(_bif, 'outer quartiles', r'adj\. panel size'), '--']],
 spec='p{6.4cm}p{3.6cm}p{4.4cm}', after='Where age is not an input to the detection model, the reference run, which ranks flags over all providers, shows no significant disparity by age-mix; where it is an input, one appears. With flags ranked within specialty (T1 and T2, as in Section IV-G; lower panel), unadjusted gaps against the 416 exclusions are significant for T1 in the outer-versus-middle and top-quartile partitions and for T2 in the top quartile; none of the eight audits is significant after stratification on panel size. In the reference run the size slope among excluded providers is small and depends on the random seed of the model fit: it is nominally significant in the reference run and between $-0.18$ and $+0.10$ across seeds 1 to 20. With flags ranked within specialty (lower panel), detection depends on panel size more steeply ($\\eta_D$ 0.47 for T1 and 0.22 for T2 against the 416 exclusions, against 0.37 in the primary dataset). Restricting the exclusion list to fraud-related types gives the same pattern (no significant disparity with age withheld, a nominal one with age as an input), with wide intervals, because only 164 providers remain. The label itself depends on unit size, because large billers are investigated more often, so the check cannot separate detection bias from label bias. All values come from the software environment pinned in the repository ['+str(REPO_REF)+']. Script: \\texttt{leie\\_cms\\_check.py} (\\texttt{LEIE\\_SEED}, \\texttt{LEIE\\_SEED\\_ONLY}).')
_lc = (OUT / 'leie_composition_output.txt').read_text()
_ln = _re2.search(r'dated 2023 or later: ([\d,]+); with an NPI: ([\d,]+) \(([\d.]+)%\)', _lc)
_lt = {k: (int(n), float(pc)) for k, n, pc in _re2.findall(r'^\s+(1128\w+): (\d+) \(([\d.]+)%\)', _lc, _re2.M)}
w(f'Composition of the 416 matched exclusions by statutory basis: {_lt["1128b4"][1]:.1f}\\% license revocation or suspension (1128(b)(4)), {_lt["1128a1"][1]:.1f}\\% program-related conviction (1128(a)(1)), {_lt["1128a4"][1]:.1f}\\% felony conviction for controlled substances (1128(a)(4)) and {_lt["1128a3"][1]:.1f}\\% felony health-care fraud conviction (1128(a)(3)); the remaining bases account for the rest (\\texttt{{src/leie\\_composition.py}}). Of {_ln.group(1)} LEIE records dated 2023 or later, {_ln.group(2)} ({_ln.group(3)}\\%) carry an NPI, so the label covers a selected part of all exclusions.\n')
_ra = _json.loads((OUT / 'numbers.json').read_text())
def _pf(p): return '$<0.001$' if p < 0.001 else (f'{p:.4f}' if p < 0.01 else f'{p:.3f}')
def _orc(d, p=True): return f'{d["OR"]:.2f} [{d["lo"]:.2f}, {d["hi"]:.2f}]' + (f'; {_pf(d["p"])}' if p else '')
_prow = []
for _lab, _nm in (('(f)', '416'), ('(g)', '164')):
    for _det in ('T1', 'T2'):
        for _part in ('outer', 'top'):
            _d = next(v for k, v in _ra.items() if k.startswith('real_partition_audit.' + _lab) and f'detector {_det}, partition {_part}' in k)
            _est = _d['stratified'] if _d['branch'] == 'adjust' else _d['unadjusted']
            _prow.append([f'{_nm}, {_det}, ' + ('outer vs middle' if _part == 'outer' else 'top quartile'), f'{100*_d["M"]:.1f}', _d['branch'], _orc(_est, False), _orc(_d['unadjusted']), _orc(_d['stratified']), _orc(_d['center']), f'{_d["predicted_OR"]:.3f}', _d['conclusion']])
_ph = ['Exclusions (n), model, partition', '$M$ (\\%)', 'Branch', 'Audit estimate', 'Unadjusted', 'Stratified on $n$', 'Split at the center', 'Prop.~1', 'Conclusion']
w('\\Needspace{14\\baselineskip}'); w('\\textbf{Panel B. Flags ranked within specialty, as in the flag-rate audit (\\texttt{real\\_partition\\_audit.py}): odds ratio [95\\% CI]; $p$}')
w('\\begin{center}\\footnotesize\\resizebox{\\textwidth}{!}{\\begin{tabular}{lcccccccc}\\toprule'); w(' & '.join(_ph) + r' \\ \midrule')
for _r in _prow: w(' & '.join(_r) + r' \\')
w('\\bottomrule\\end{tabular}}\\end{center}')
w('Exclusions: 416 of all types, 164 fraud-related. Flags are ranked within specialty, as in Section IV-G. In the partition branch the audit estimate is the unadjusted one. All eight audits end inconclusive. The split at the center is significant for all four detector-label pairs, so attribution is withheld also in the two top-quartile audits of the 416 exclusions whose audit estimate is significant (T1, T2).\n')
# S13
import re as _re
w('\\Needspace{14\\baselineskip}'); w('\\subsection*{Table S13. Errors-in-variables remedies and methods for noisy sensitive attributes, in simulation}')
w('2,000 replications per setting. Median odds ratio and rejection rate (\\%) for the extreme age-mix partition. Null: no true effect. Planted: true odds ratio 0.70 in the outer quartiles of true age. RC = regression calibration: the standardized posterior probability $X_i=\\Pr(\\theta_i\\in S\\mid A_i,n_i)$ that the provider\'s true mean age lies in the outer quartiles of the true age distribution, entered per SD (Proposition 2(b)), with $\\tau^2$ estimated by the precision-weighted (DerSimonian--Laird) moment estimator; "moment $\\tau^2$" uses instead the unweighted estimator (variance of the observed ages minus the mean sampling variance); oracle = true provider mean age.\n')
blocks = _re.split(r'\n=== ', '\n' + (OUT / 'eiv_remedy_output.txt').read_text())[1:]
rows = []
for b in blocks:
    head = b.split('\n')[0]; tau = _re.search(r'SD ([\d.]+)', head).group(1); truth = 'Null' if 'null' in head else 'Planted 0.70'
    first = True
    for ln in b.split('\n')[3:]:
        m = _re.match(r'(.+?)\s{2,}([\d.]+)\s+\[([\d., ]+)\]\s+([\d.]+)$', ln)
        if m:
            lab = {'naive':'Unadjusted (naive)','adj. size':'Size-adjusted','RC':'RC','RC + size':'RC + size','RC, moment tau2':'RC, moment $\\tau^2$','RC + size, moment tau2':'RC + size, moment $\\tau^2$','oracle':'Oracle'}[m.group(1).strip()]
            rows.append([tau if first else '', truth if first else '', lab, f'{m.group(2)} [{m.group(3)}]', m.group(4)]); first = False
sub('Panel A. Remedies for the unadjusted partition', ['$\\tau$','Truth','Method','Median OR [interval]','Rejection \\%'], rows, spec='llllr')
w('The unweighted moment estimator of $\\tau^2$ is unstable when 96\\% of the variance is noise (interquartile range 0.27 to 1.32 for a true $\\tau^2$ of 0.81 at $\\tau=0.90$); with it, RC alone rejects in 15.3\\% of null replicates, whereas with the precision-weighted estimator it rejects in 0.4\\%, as Proposition 2(b) implies, and has little power at this reliability.\n')
rows = []
for tau, f in (('0.9','noisy_sd0.9.txt'),('1.65','noisy_sd1.65.txt'),('3.47','noisy_sd3.47.txt')):
    t = (OUT / f).read_text()
    g = lambda pat, k=1: _re.search(pat, t).group(k)
    flip = float(g(r'P\(G\^=1\|G\*=0\) = ([\d.]+),  P'))
    rows.append([tau, f'{flip:.3f} / {g(r"label-level error rate ([\d.]+)")}', g(r'rejected at 5% in ([\d.]+)%'), g(r'measured groups G\^\s+([+\-][\d.]+ \[[^\]]+\])') + ' / ' + g(r'significant in ([\d.]+)%'),
                 g(r'true gap, mean ([+\-][\d.]+)'), g(r'mean divisor 1 - g0 - g1 = ([\d.]+) \(all providers\), ([\d.]+)') + ' / ' + g(r'mean divisor 1 - g0 - g1 = ([\d.]+) \(all providers\), ([\d.]+)', 2),
                 g(r'correction with all-provider rates: ([+\-][\d.]+)'), g(r'with fraud-labeled rates: ([+\-][\d.]+)'), g(r'corrected ([+\-][\d.]+)\n'),
                 g(r'overall recall\s+([\d.]+) -> ([\d.]+)') + ' $\\to$ ' + g(r'overall recall\s+([\d.]+) -> ([\d.]+)', 2)])
names = ['Flip rate (all) / label-level error (labeled)','Conditional independence rejected, \\%','Measured recall gap / significant, \\%','True recall gap (mean)','Divisor $1-g_0-g_1$ (all / labeled)','Corrected gap, all-provider rates','Corrected gap, labeled rates','Corrected gap, size-independent noise','Overall recall before $\\to$ after post-processing']
sub('Panel B. Methods designed for noisy sensitive attributes (null truth)', ['Quantity'] + [f'$\\tau={r[0]}$' for r in rows], [[nm] + [r[k+1] for r in rows] for k, nm in enumerate(names) if k != 2] + [['Measured recall gap, median [2.5\\%, 97.5\\%]'] + [r[3].split(' / ')[0] for r in rows], ['Measured gap significant, \\%'] + [r[3].split(' / ')[1] for r in rows]], spec='p{5.6cm}ccc', size='\\footnotesize')
w('Flip rate = mean misclassification rate of the extreme-age label over all providers; label-level error = misclassification rate among fraud-labeled providers, over which recall is computed. Cond.\\ indep.\\ rejected = rejection rate of the test of conditional independence of the noisy group and detection given the true group, which is the assumption behind the guarantees of Awasthi et al.\\ (2020) and Lamy et al.\\ (2019). Both constructions are simplified. The correction divides the measured recall gap by one minus the sum of the two group flip rates, the mutual-contamination correction of Lamy et al.\\ (2019), with the rates supplied from the simulation (an oracle advantage). The post-processing is not the threshold-based equalized-odds post-processing of Hardt et al.\\ (2016) but a simplified equal-opportunity step that removes detections in the higher-recall group at random until the recall rates match. Size-independent noise: the same flip rates applied independently of panel size, as a control. The true gap is the mean recall gap between the true groups.\n')
pc = pd.read_csv(OUT / 'prop2_check.csv')
sub('Panel C. Partitions on profiling estimates under the null ($\\tau=0.90$, 2,000 replications)', ['Partition', 'Median OR', '2.5\\%', '97.5\\%', 'Rejection \\%'],
    [[str(r.iloc[0])] + [f'{r.iloc[k]:.3f}' for k in (1,2,3)] + [f'{r.iloc[4]:.1f}'] for _, r in pc.iterrows()], spec='lrrrr')
w('Posterior mean partitions invert the groups (Proposition 2(c)); posterior draws and posterior probabilities carry no size artifact (parts (a) and (b)). Reference audit (primary dataset, class-weighted logistic regression, $\\tau^2=0.812$): ' + ' '.join((OUT / 'prop2_observed_output.txt').read_text().split('\n')[1:4]).replace('%', '\\%') + '\n')

# S14
SD = OUT / 'cms_stage0'
order = ['mean age','age <65','age 65-74','age 75-84','age >84','female','non-White (any)','Black','Asian/Pacific Is.','Hispanic','Native American','Other race','dual-eligible']
def agg(fn):
    d = pd.read_csv(SD / fn); d = d[d.year == 'year 2']
    return d.groupby(['attribute', 'band']).apply(lambda x: pd.Series({'R': np.average(x.median_R, weights=x.providers), 'g': np.average(x.share_R_ge_0_7, weights=x.providers), 'm': np.average(x.mean_m, weights=x.providers)}), include_groups=False).reset_index()
sw = {f: pd.read_csv(SD / fn) for f, fn in (('5.5', 'cms_stage0_sweep.csv'), ('0', 'cms_stage0_sweep_zero.csv'))}
bands = ['11-20', '21-50', '51-100', '101-200', '201-500', '501+']
w('\\Needspace{22\\baselineskip}'); w('\\subsection*{Table S14. Reliability of multiple aggregate attributes in CMS claims (Stage 0 sweep)}')
w('Within-specialty analysis in the eight largest specialties, 2022 file, providers with more than ten beneficiaries, mean over specialties weighted by provider count. Bands are numbers of beneficiaries. Age-band shares are the band count divided by the number of beneficiaries; the share female is the female count divided by the sum of the female and male counts; race shares are the category count divided by the sum of the six race counts; non-White is one minus the White share. The sampling variance of a share is $\\bar p(1-\\bar p)/n_i$ with $\\bar p$ the specialty mean, and that of mean age is $\\sigma_w^2/n_i$ with $\\sigma_w=12.52$ (paired-year estimate). $R$ = median reliability; share = share of providers with $R_i\\ge0.7$; $m$ = expected share placed in the wrong group by an outer-versus-middle quartile split. Supp.\\ \\% = share of providers whose count for the category is blank in the file (suppressed, 1--10 beneficiaries, or zero); suppressed counts are set to 5.5 (midpoint) or 0. Mean age, share female and share dual-eligible are never blank; for non-White the White count is the blank count.\n')
for fill, lab, fn in (('5.5', 'midpoint fill (5.5)', 'cms_stage0_by_specialty_band.csv'), ('0', 'zero fill', 'cms_stage0_by_specialty_band_zero.csv')):
    G = agg(fn); sp = sw[fill]; sp = sp[sp.year == 'year 2'].set_index('attribute').suppressed_share
    rows = []
    for a in order:
        x = G[G.attribute == a].set_index('band')
        if x.empty: continue
        rows.append([a, f'{sp[a]*100:.1f}'] + [f'{x.loc[b,"R"]:.2f}' for b in bands] + [f'{x.loc[b,"g"]:.2f}' for b in bands] + [f'{x.loc[b,"m"]:.2f}' for b in bands])
    w('\\Needspace{18\\baselineskip}'); w(f'\\textbf{{Suppressed counts: {lab}}}'); w('\\begin{center}\\scriptsize\\setlength{\\tabcolsep}{2pt}')
    w('\\resizebox{\\linewidth}{!}{\\begin{tabular}{lr cccccc cccccc cccccc}\\toprule'); w(r' & & \multicolumn{6}{c}{Median $R$} & \multicolumn{6}{c}{Share $R_i\ge0.7$} & \multicolumn{6}{c}{$m$} \\')
    w(r'Attribute & Supp.\ \% & 11--20 & 21--50 & 51--100 & 101--200 & 201--500 & 501+ & 11--20 & 21--50 & 51--100 & 101--200 & 201--500 & 501+ & 11--20 & 21--50 & 51--100 & 101--200 & 201--500 & 501+ \\ \midrule')
    for r in rows: w(' & '.join(r) + r' \\')
    w('\\bottomrule\\end{tabular}}\\end{center}')
for fn, ttl in (('cms_stage0_testretest_within.csv', 'Panel A. Year-to-year (2021 to 2022) correlation of the provider value within specialty, by the smaller of the two years\' panel sizes'), ('cms_stage0_testretest.csv', 'Panel B. The same correlation pooled across specialties')):
    tr = pd.read_csv(SD / fn)
    sub(ttl, ['Attribute','All','11--20','21--50','51--100','101--200','201--500','501+'], [[r.attribute] + [f'{r[c]:.3f}' for c in ['all','n 11-20','n 21-50','n 51-100','n 101-200','n 201-500','n 501+']] for _, r in tr.iterrows()])
w('Panel A centers each year\'s value at its specialty mean (providers with the same specialty in both years), so differences between specialties do not count as stability; it rises with panel size for every attribute. It is not a second estimate of $R_i$: beneficiaries who stay with a provider from one year to the next enter both years, so their sampling errors are correlated and the correlation overstates reliability where panels are stable (share female: 0.51 against a computed $R$ of 0.27 in the smallest band). For the non-White share the opposite holds: the correlation (0.38 and 0.26 in the two smallest bands) is far below the computed reliability (0.87 and 0.94), because the White count is blank for most providers with fewer than 100 beneficiaries and the filled values drive the computed variance. Pooled across specialties (differences between specialties treated as true variance), median reliability is 0.84 to 0.99 across attributes and bands; this is the relevant figure only when an audit compares providers across specialties.\n')
# S15
tab(15, 'Sensitivity to the detection threshold',
 'Class weighting. The detection threshold applies to the predicted fraud probability; the primary analysis uses 0.5.',
 ['Threshold','Detection rate','Unadj.\\ OR','$p$','Adj.\\ OR','$p$'],
 [['0.3','0.951','0.348','0.011','0.629','0.296'],['0.4','0.921','0.428','0.012','0.737','0.401'],['0.5 (primary)','0.858','0.477','0.0055','1.018','0.952'],['0.6','0.787','0.440','0.0004','1.031','0.909'],['0.7','0.694','0.424','0.0001','1.055','0.833'],['0.8','0.595','0.379','$<$0.0001','1.139','0.621'],['0.9','0.468','0.292','$<$0.0001','0.910','0.738']],
 spec='lrrrrr', after='The unadjusted association is present at every threshold. The adjusted estimate is non-significant at every threshold and lies between 0.63 and 1.14.')
# S16
rows = []
for ln in (OUT / 'ablation_size_features_output.txt').read_text().split('\n')[1:]:
    m = re.match(r'(\w+)\s+(\w+)\s+(.+?)\s+([\d.]+)\s+(-?[\d.]+)\s+([\d.]+ \[[\d.,]+\])\s+([\d.]+)\s+([\d.]+ \[[\d.,]+\])\s+([\d.]+)', ln)
    if m:
        g = m.groups(); rows.append([{'LR':'Logit'}.get(g[0], g[0]), 'class weighting' if g[1]=='class_weight' else 'group-wise SMOTE', g[2].replace('(','(').strip(), g[3], g[5].replace(',',', '), ('$<$0.0001' if g[6]=='0.0000' else g[6]), g[7].replace(',',', '), ('$<$0.0001' if g[8]=='0.0000' else g[8])])
tab(16, 'Ablation: removing panel-size features from the detection model',
 'Extreme age-mix partition. "No direct size (10)" removes the three direct size features (unique inpatient beneficiaries, total unique beneficiaries, claims per beneficiary); "no size-related (8)" also removes the two attending-physician counts. Logit = logistic regression, RF = random forest, XGB = gradient boosting. Detection rate in percent.',
 ['Model','Training','Features','Detect \\%','Unadj.\\ OR [CI]','$p$','Adj.\\ OR [CI]','$p$'], rows, spec='lllrlrlr', small='\\scriptsize',
 after='Removing the direct size features moves the unadjusted age-mix odds ratio of the logistic regression above one (not significant) and weakens it in the random forest; in the random forest and gradient boosting it stays significant, and the size-adjusted estimate is non-significant in every row.')
# S17
tab(17, 'Empirical Bayes shrinkage of provider mean age',
 'Provider mean age is replaced by its posterior mean under a normal model with REML $\\hat\\tau^2=0.812$ and known $\\sigma_w=12.73$.',
 ['Quantity','Value'],
 ['Group composition',['SD of provider mean age, raw $\\to$ shrunken','4.55 $\\to$ 0.376'],['Providers that keep their extreme age-mix group','62.3\\%'],['Median panel size of the extreme group, raw $\\to$ shrunken','13 $\\to$ 45'],['Share of the extreme group in the top panel-size quartile','9.9\\% $\\to$ 37.7\\%'],['Fraud prevalence of the extreme group','4.8\\% $\\to$ 12.9\\%'],'--','Extreme age-mix association',['Raw attribute (class weighting)','unadj.\\ 0.477, adj.\\ 1.018'],['Shrunken attribute, detection model fixed','unadj.\\ 2.262 [1.362, 3.758] ($p=0.0016$); adj.\\ 1.127 [0.628, 2.023] ($p=0.688$)'],['Shrunken attribute, model refit on shrunken age','unadj.\\ 1.447 [0.828, 2.530] ($p=0.194$); adj.\\ 0.807 [0.429, 1.518] ($p=0.507$)'],['Shrunken attribute, pooled SMOTE','unadj.\\ 2.348 [1.417, 3.889] ($p=0.0009$); adj.\\ 1.141 [0.636, 2.046] ($p=0.658$)']],
 spec='lp{7.4cm}', after='Sweep over the assumed $\\tau^2$ with the detection model fixed (unadjusted odds ratio): 0.247 gives 2.685 ($p=0.0002$); 0.812 gives 2.262; 0.948 (upper profile limit) gives 2.092 ($p=0.0043$); 1.97 gives 1.686 ($p=0.0415$). Shrinkage inverts the group composition: the extreme group becomes the larger, higher-prevalence providers, so the sign of the unadjusted association flips, and no adjusted estimate differs from one.')
# S18
ex = pd.read_csv(OUT / 'cms_exposure.csv'); ex['g'] = ex.gamma1.round(3)
nm = {'All providers (pooled)':'All providers (pooled)','Certified Registered Nurse Anesthetist (CRNA)':'CRNA','Physical Therapist in Private Practice':'Physical therapist'}
grid = [0.25, 0.5, 0.901, 1.213]
w('\\Needspace{16\\baselineskip}'); w('\\subsection*{Table S18. Exposure to a spurious age disparity by size--detection slope}')
w('Percentage of audits reporting a significant spurious age disparity when the true age effect is zero, by specialty, for audits of $m$ fraud-labeled providers (asymptotic Wald test). Panel sizes, $\\sigma_w$ and $\\tau$ come from CMS 2021--2022; the size--label slope (1.398) and the mean detection rate (0.88) come from the primary dataset, because CMS carries no fraud labels. The columns vary the size--detection slope in the model of the audited detector, in units of log odds per SD of log panel size (1.213 is the primary-dataset value). The two-sided rate depends on the magnitude of the slope; its sign sets the direction of the spurious gap (Proposition 1(iii)). The size slope of the flag among excluded providers in the LEIE check (Table S12) is $-0.25$ in the reference run and between $-0.18$ and $+0.10$ across 20 other seeds; the column for 0.25 is the upper end of the magnitudes seen when flags are ranked over all providers; with flags ranked within specialty, $\\eta_D$ against the same exclusions is 0.45 to 0.47 (Table 5(f), (g) of the main text), above the primary-dataset value of 0.365.\n')
sub('Panel A. Audits of 10,000 fraud-labeled providers',['Group','$\\tau$']+[f'slope {g}' for g in grid],
    [[nm.get(r.group,r.group), f'{r.tau:.2f}'] + [f'{ex[(ex.group==r.group)&(ex.g==g)&(ex.m==10000)].sig_rate.iloc[0]:.1f}' for g in grid] for _, r in ex[(ex.g==0.25)&(ex.m==10000)].iterrows()])
rows=[]
for grp in ['All providers (pooled)','Certified Registered Nurse Anesthetist (CRNA)']:
    for m in [500,2000,10000,100000]:
        rows.append([nm.get(grp,grp), f'{m:,}'] + [f'{ex[(ex.group==grp)&(ex.g==g)&(ex.m==m)].sig_rate.iloc[0]:.1f}' for g in grid])
sub('Panel B. Audit size, for all providers and for the most homogeneous specialty',['Group','$m$']+[f'slope {g}' for g in grid], rows)
sub('Panel C. Audits of 500 fraud-labeled providers, all groups',['Group','$\\tau$']+[f'slope {g}' for g in grid],
    [[nm.get(r.group,r.group), f'{r.tau:.2f}'] + [f'{ex[(ex.group==r.group)&(ex.g==g)&(ex.m==500)].sig_rate.iloc[0]:.1f}' for g in grid] for _, r in ex[(ex.g==0.25)&(ex.m==500)].iterrows()])
w('The rate exceeds the nominal 5\\% only in large audits, and for small slopes only in homogeneous specialties.\n')

# S19
ct = pd.read_csv(OUT / 'corollary1_table.csv')
w('\\Needspace{20\\baselineskip}'); w('\\subsection*{Table S19. Corollary 1: predicted and simulated rate of a spurious disparity}')
w('Outer-versus-middle partition, true age effect zero, panel sizes and labels of the primary dataset unless stated. $\\eta_G$, $\\eta_D$ and $\\rho$ are the quantities of Corollary 1; $\\phi=\\rho\\,\\eta_D\\,\\eta_G$; predicted = $100\\{\\Phi(\\sqrt m|\\phi|-1.96)+\\Phi(-\\sqrt m|\\phi|-1.96)\\}$ with $m=506$ labeled providers (CMS rows: the audit size of the simulated population); simulated = share of 5,000 replicates with a significant unadjusted disparity; MC SE = Monte Carlo standard error.\n')
for pn, ttl in (('A','Panel A. True between-provider SD of mean age ($\\tau$)'),('B','Panel B. Strength of the panel-size effect on detection ($\\tau=0.9$)'),('C','Panel C. Primary dataset and CMS-calibrated reliability regimes')):
    x = ct[ct.panel == pn]
    sub(ttl, ['Setting','$\\tau$','$\\eta_G$','$\\eta_D$','$\\rho$','$\\phi$','Predicted \\%','Simulated \\%','MC SE'],
        [[r.setting.replace('>=','$\\ge$').replace('tau = ','$\\tau=$'), f'{r.tau:.2f}', f'{r.eta_G:.3f}', f'{r.eta_D:.3f}', f'{r.rho:.3f}', f'{r.phi:.3f}', f'{r.predicted:.1f}', f'{r.simulated:.1f}', f'{r.mc_se:.2f}'] for _, r in x.iterrows()], spec='lrrrrrrrr', size='\\footnotesize')
dev = (ct.predicted - ct.simulated).abs()
w(f'The prediction is within {dev.max():.1f} points of the simulated rate in every row (mean absolute difference {dev.mean():.1f}), above the Monte Carlo error in several rows. The prediction exceeds the simulation by 1 to 2 points where the rate is near 100\\% (Panels A and B); the Wald test on a $2\\times2$ table with a small cell is slightly conservative, and the number of labeled providers varies across replicates, whereas the formula uses the fixed expected number. Script: \\texttt{{corollary1.py}}.\n')
# S20
vc = (OUT / 'variance_component_inference_output.txt').read_text().split('\n')
def g(pat): return [l for l in vc if l.startswith(pat)][0]
import re as _re
def nums(l): return [float(x) for x in _re.findall(r'-?\d+\.\d+|-?\d+', l)]
tab(20, 'Between-provider variance of mean patient age: estimators and sensitivity',
 'Primary dataset, 5,410 providers; $\\sigma_w=12.73$ years from beneficiary-level data.',
 ['Estimator or check','Result'],
 [['REML, $\\hat\\tau^2$ ($\\hat\\tau$)', '0.812 (0.901); profile 95\\% interval [0.689, 0.948]; boundary-adjusted 90\\% two-sided interval [0.708, 0.925]'],
  ['ML, $\\hat\\tau^2$', '0.811; profile 95\\% interval [0.689, 0.947]'],
  ['DerSimonian--Laird, $\\hat\\tau^2$', '0.802'],
  ['Likelihood-ratio test of $\\tau^2=0$ (REML), boundary mixture', '465.8, $p<0.001$'],
  ["Cochran's $Q$", '7,206.5 on 5,409 df, $p<0.001$; $Q/(k-1)=1.332$'],
  ['Median $R$ at $\\tau^2=0.812$ / 0.948', '0.111 / 0.128'],
  ['Share of providers with $R<0.7$ at $\\tau^2=0.812$ / 0.948', '97.9\\% / 97.3\\%'],
  ['Providers with $R\\ge0.7$ at $\\tau^2=0.812$ / 0.948', '115 / 144'],
  ["$Q$ with $\\sigma_w$ scaled by 0.98 / 1.02", '7,503.7 / 6,926.7 (both $p<0.001$)']],
 spec='p{6.4cm}p{8.8cm}', after='The three estimators agree to within 0.01, and the conclusion that a small true component exists does not depend on $\\sigma_w$ within $\\pm2\\%$. Script: \\texttt{variance\\_component\\_inference.py}.')
# S21
tab(21, 'Provider-level features of the detection model',
 'Seventeen provider-level aggregates are derived from the claims; thirteen are model features. Size-related: direct size features (three) and attending-physician counts (two) are removed in the ablation of Table S16.',
 ['Feature (code name)','Domain','Role'],
 [['Unique inpatient beneficiaries (IP\\_UniqueBene)','inpatient','direct size'],['Mean inpatient reimbursement (IP\\_AvgReimbursed)','inpatient','feature'],['Mean length of stay (IP\\_AvgLOS)','inpatient','feature'],['Mean distinct diagnosis codes, inpatient (IP\\_AvgDiagCodes)','inpatient','feature'],['Unique attending physicians, inpatient (IP\\_UniqueAttPhysician)','inpatient','size-related'],
  ['Mean outpatient reimbursement (OP\\_AvgReimbursed)','outpatient','feature'],['Mean diagnosis-code count, outpatient (OP\\_AvgDiagCodes)','outpatient','feature'],['Unique attending physicians, outpatient (OP\\_UniqueAttPhysician)','outpatient','size-related'],
  ['Total unique beneficiaries (TotalUniqueBene)','composition','direct size'],['Proportion female (FemaleRatio)','composition','feature'],['Mean chronic-condition count (AvgChronicCondCount)','composition','feature'],['Proportion deceased (DeceasedRatio)','composition','feature'],['Claims per beneficiary (ClaimsPerBene)','intensity','direct size'],
  '--','Excluded from the feature set',['Inpatient claim count (IP\\_ClaimCount)','inpatient','near-duplicate of IP\\_UniqueBene, $r=0.998$'],['Outpatient claim count (OP\\_ClaimCount)','outpatient','near-duplicate of TotalUniqueBene, $r=0.928$'],['Mean patient age (AvgPatientAge)','composition','sensitive attribute'],['Proportion non-White (MinorityRatio)','composition','sensitive attribute']],
 spec='p{7.6cm}lp{3.6cm}', small='\\footnotesize', after='Maximum pairwise correlation among the thirteen features 0.853; maximum variance inflation factor 5.14. Table 2 of the main text uses inpatient beneficiaries and claims per beneficiary, both size-related features, as alternative controls.')

# S22-S24: additional robustness analyses (src/robustness_extras.py, src/reliability_checks_primary.py, src/mitigation_burden.py RF)
rep = pd.read_csv(OUT / 'robustness_extras_repeated_cv.csv')
rows = []
for nm, g in rep.groupby('part'):
    rows.append([nm.capitalize() if nm != 'extreme' else 'Extreme age-mix (Q1+Q4)', f'{g.uOR.mean():.3f} ({g.uOR.min():.3f}--{g.uOR.max():.3f})', f'{(g.up < .05).sum()} / 10',
                 f'{g.aOR.mean():.3f} ({g.aOR.min():.3f}--{g.aOR.max():.3f})', f'{(g.ap < .05).sum()} / 10'])
rows = [rows[1], rows[0]] if rows[0][0].startswith('Top') else rows
tab(22, 'Repeated stratified cross-validation',
 'Ten repetitions of stratified five-fold cross-validation with different fold assignments (seeds 1000--1009); class-weighted logistic regression, threshold 0.5, detection among the 506 fraud-labeled providers. The single split of the main text gives 0.477 and 1.018 for the extreme age-mix partition. Script: \\texttt{robustness\\_extras.py}.',
 ['Partition','Unadj.\\ OR, mean (range)','Signif.','Adj.\\ OR, mean (range)','Signif.'],
 rows, spec='lcccc', small='\\footnotesize', after='The unadjusted deficit is significant in every repetition and the size-adjusted estimate in none.')
txt = (OUT / 'robustness_extras_output.txt').read_text().split('\n')
flag = [l.split() for l in txt if re.match(r'^(LR|RF|XGB)\s+0\.\d{3}\s+\d', l)]
def flagrow(q):
    # model, detection, OR u [lo, hi] p=.., OR a [lo, hi] p=.. | flagrate, OR u, OR a [lo, hi] p=..
    return q
f_rows = []
for l in txt:
    m = re.match(r'^(LR|RF|XGB)\s+(\d\.\d{3})\s+(\S+) \[(\S+), (\S+)\] p=(\S+) (\S+) \[(\S+), (\S+)\] p=(\S+) \|\s+(\d\.\d{3})\s+(\S+) (\S+) \[(\S+), (\S+)\] p=(\S+)', l)
    if m:
        g = m.groups()
        f_rows.append([{'LR': 'Logistic regression', 'RF': 'Random forest', 'XGB': 'XGBoost'}[g[0]], g[1], f'{g[2]} [{g[3]}, {g[4]}]', f'{g[6]} [{g[7]}, {g[8]}]', g[10], g[11], f'{g[12]} [{g[13]}, {g[14]}]'])
tab(23, 'Flag-rule audit, threshold sweep and mitigation with a random-forest base',
 'Panel A. The model flags the top 10\\% of all providers by out-of-fold score (the operating point of the exclusion-label check). Detection is the flag rate among the 506 fraud-labeled providers, burden the flag rate among the 4,904 others; extreme age-mix partition; class-weighted models.',
 ['Model','Detect.','Unadj.\\ OR [95\\% CI]','Adj.\\ OR [95\\% CI]','Flag rate, unlab.','Unadj.\\ OR','Adj.\\ OR [95\\% CI]'],
 f_rows, spec='lcccccc', small='\\scriptsize', after='')
pf_ = lambda x: '$<$0.0001' if x == '0.0000' else x
sw = []
for l in txt:
    m = re.match(r'^(RF|XGB)\s+(\d\.\d)\s+(\d\.\d{3})\s+(\d\.\d{3})\s+(\S+)\s+(\d\.\d{3})\s+(\S+)$', l)
    if m: sw.append([{'RF': 'Random forest', 'XGB': 'XGBoost'}[m[1]], m[2], m[3], m[4], pf_(m[5]), m[6], pf_(m[7])])
w('Panel B extends Table S15 to the tree ensembles (extreme age-mix partition).\n')
sub('Panel B. Detection-threshold sweep, random forest and XGBoost',['Model','Threshold','Detection rate','Unadj.\\ OR','$p$','Adj.\\ OR','$p$'], sw, spec='lcccccc', size='\\footnotesize')
rf = {}
for ln in (OUT / 'mitigation_burden_RF_output.txt').read_text().split('\n')[1:]:
    q = ln.split()
    if len(q) == 4: rf[q[0]] = [float(x) for x in q[1:]]
def r3(k): return f'{rf[k][0]:.3f}', f'{rf[k][1]:.3f}'
sub('Panel C. Equalized-odds mitigation with a random-forest base (as Table S4; class-weighted random forest of 300 trees, exponentiated gradient with $\\epsilon=0.02$, 30 iterations, 30 draws; \\texttt{mitigation\\_burden.py RF})',['Metric','Before','After'],
 [['Equalized-odds difference', *r3('eod')], ['Recall, middle age-mix', *r3('recall_mid')], ['Recall, extreme age-mix', *r3('recall_ext')],
  ['False-positive rate, middle age-mix', *r3('fpr_mid')], ['False-positive rate, extreme age-mix', *r3('fpr_ext')], ['F1', *r3('f1')]], spec='lrr')
w('A random forest fits its training data almost perfectly, so the fairness constraint is met in sample and the mitigation leaves out-of-fold error rates unchanged; the logistic-regression base of Table S4 is used because it is the base that responds to the constraint.\n')
rc = (OUT / 'reliability_checks_primary_output.txt').read_text()
mm = re.search(r'beneficiaries ([\d,]+); linked to more than one provider: ([\d.]+)%; mean providers per beneficiary ([\d.]+)', rc)
sh = re.findall(r'^\s+(\S+)\s+(\d+)\s+(\d\.\d{3})\s+(\d\.\d{3})$', rc, re.M)
rg = re.search(r'sigma_w\^2 \(slope\) ([\d.]+) \[([\d.]+), ([\d.]+)\].*?tau\^2 \(intercept\) ([\d.\-]+) \[([\-\d.]+), ([\d.]+)\]', rc)
bs = re.search(r'bootstrap unadjusted OR median ([\d.]+), 2.5-97.5 percentile \[([\d.]+), ([\d.]+)\], significant in ([\d.]+)%; adjusted OR median ([\d.]+) \[([\d.]+), ([\d.]+)\], significant in ([\d.]+)%', rc)
tab(24, 'Direct checks of the reliability model in the primary dataset',
 f'Panel A. Random split-half reliability of provider mean age. Each provider\'s unique beneficiaries are split at random into two halves; the between-provider correlation of the half means is stepped up with the Spearman--Brown formula (mean over 200 random splits) and compared with the model-implied $R_i=\\tau^2/(\\tau^2+\\sigma_w^2/n_i)$ ($\\tau=0.901$, $\\sigma_w=12.7275$). {mm[2]}\\% of the {mm[1]} beneficiaries are linked to more than one provider (mean {mm[3]} providers). Script: \\texttt{{reliability\\_checks\\_primary.py}}.',
 ['Panel size','Providers','Split-half reliability','Model-implied mean $R_i$'],
 [[b.replace('-', '--'), f'{int(n):,}', a, c] for b, n, a, c in sh], spec='lrcc', after='')
sub('Panels B and C. Variance components by regression, and beneficiary bootstrap of the partition',['Quantity','Estimate','95\\% interval'],
 [['B: $\\sigma_w^2$ (slope of squared deviation on $1/n_i$)', rg[1], f'{rg[2]}--{rg[3]}'], ['B: $\\tau^2$ (intercept)', rg[4], f'{rg[5]}--{rg[6]}'],
  ['C: unadjusted OR, bootstrap median', bs[1], f'{bs[2]}--{bs[3]} (significant in {bs[4]}\\%)'], ['C: adjusted OR, bootstrap median', bs[5], f'{bs[6]}--{bs[7]} (significant in {bs[8]}\\%)']], spec='lcc')
w('Panel B regresses the squared deviation of the measured age from its mean on $1/n_i$ (HC3 intervals). Panel C resamples beneficiaries with replacement (500 samples, so that provider means share their sampling errors), recomputes provider mean ages and the outer-quartile partition, and holds the detection outcomes of the reference model fixed. The REML values of the main text ($\\sigma_w=12.73$, $\\tau^2=0.812$) lie inside the regression intervals; the bootstrap interval of the unadjusted odds ratio excludes 1 and that of the adjusted odds ratio includes it.\n')
_sw = _re2.findall(r'sigma_w ([\d.]+): REML tau\^2 ([\d.]+), median R ([\d.]+), providers with R >= 0.7: (\d+)', rc)
_ex = _re2.search(r'excluding providers with n <= 10: REML tau\^2 ([\d.]+) \((\d+) providers\)', rc)
sub('Panel D. Sensitivity of Stage 0 to $\\sigma_w$ (\\texttt{reliability\\_checks\\_primary.py}, section 5)',['$\\sigma_w$ (years)','REML $\\tau^2$','Median $R_i$','Providers with $R_i\\ge0.7$'],
 [['12.73 (main)','0.812','0.110','115']] + [[a, b, c, d] for a, b, c, d in _sw] + [[f'12.73, panels of more than 10 beneficiaries ({int(_ex.group(2)):,} providers)', _ex.group(1), '--', '--']], spec='lccc')
w('The values 11.18 and 13.25 are the limits of the regression interval for $\\sigma_w$ in Panel B; rounding $\\sigma_w$ from 12.7275 to 12.73 moves no provider across the threshold of 0.7.\n')

# S25: patient-level audit (src/patient_level_audit.py)
_pl = (OUT / 'patient_level_audit_output.txt').read_text()
_m0 = _re2.search(r'links[^:]*: ([\d,]+); beneficiaries ([\d,]+); providers (\d+); detection rate over links ([\d.]+)', _pl)
def _plor(tag, kind):
    m = _re2.search(tag + r'[^\n]*?' + kind + r' ([\d.]+) \[([\d.]+), ([\d.]+)\]', _pl); return f'{float(m.group(1)):.2f} [{float(m.group(2)):.2f}, {float(m.group(3)):.2f}]'
tab(25, 'Audit at the beneficiary level with each beneficiary\'s own age',
 f'Each beneficiary of a fraud-labeled provider is linked to that provider ({_m0.group(1)} links, {_m0.group(2)} beneficiaries, {_m0.group(3)} providers). The outcome is the detection decision of the provider\'s out-of-fold class-weighted logistic regression (detection rate over links {float(_m0.group(4)):.3f}); the sensitive attribute is the beneficiary\'s own age, which carries no aggregation error. Logistic regression with standard errors clustered by provider; the adjusted model adds log(1+panel size).',
 ['Age partition (beneficiary level)','Unadjusted OR [95\\% CI]','Adjusted OR [95\\% CI]'],
 [['Outer quartiles versus middle half', _plor('outer quartiles of beneficiary age', 'unadjusted OR'), _plor('outer quartiles of beneficiary age', 'adjusted for log panel size')],
  ['Top quartile versus the rest', _plor('top quartile of beneficiary age', 'unadjusted OR'), _plor('top quartile of beneficiary age', 'adjusted for log panel size')]],
 spec='p{6.4cm}p{3.6cm}p{3.6cm}', after='With the true age of each beneficiary, no age disparity is found, in agreement with the size-adjusted estimate at the provider level (1.02): the provider-level deficit of 0.48 is therefore consistent with an artifact of aggregating age, not with different detection of older or younger patients. Script: src/patient\\_level\\_audit.py (requires the raw claims files).')

# S31: sensitivity of the conclusions of Algorithm 1 to the tolerances (src/algorithm1_sensitivity.py)
_sv = (OUT / 'algorithm1_sensitivity_output.txt').read_text().splitlines()[1:]
_rows = []
for _l in _sv:
    _m = re.match(r'(\([a-g]\)) (.*?): reference (.*?); same in (\d+) of 81; M = ([\d.]+), r_hat = ([\d.]+)', _l)
    _rows.append([_m.group(1) + ' ' + _m.group(2).replace('_', '\\_'), _m.group(3), f'{_m.group(4)} of 81', f'{float(_m.group(5)) * 100:.1f}', f'{float(_m.group(6)) * 100:.1f}'])
tab(31, 'Sensitivity of the conclusions of Algorithm 1 to its tolerances',
 'Each of the seven audits (a) to (g) of Table 5 of the paper was evaluated at the 81 combinations of $\\varepsilon\\in\\{5,10,15\\}\\%$, $\\alpha_s\\in\\{5,7.5,10\\}\\%$, $\\delta\\in\\{0.6,0.7,0.8\\}$ and $\\kappa_{\\min}\\in\\{0.4,0.5,0.6\\}$. The reference setting is $\\varepsilon=10\\%$, $\\alpha_s=7.5\\%$, $\\delta=0.7$. Script: src/algorithm1\\_sensitivity.py.',
 ['Audit','Conclusion at the reference setting','Same conclusion','$M$ (\\%)','$\\hat r$ (\\%)'], _rows, spec='p{6.2cm}lccc')


# S32-S34: (src/coaggregated_features.py, src/strata_sensitivity.py, src/cms_gap_identity.py)
_cg = pd.read_csv(OUT / 'coaggregated_features.csv'); _cgt = (OUT / 'coaggregated_features_output.txt').read_text()
_rho = dict(re.findall(r'^\s+(female|chronic|deceased)\s+rho_b = ([+\-]\d\.\d{3})', _cgt, re.M))
_nm = dict(female='Share female (FemaleRatio)', chronic='Chronic conditions (AvgChronicCondCount)', deceased='Share deceased (DeceasedRatio)')
_cr = []
for _f in ('female', 'chronic', 'deceased'):
    for _, r in _cg[_cg.feature == _f].iterrows():
        _cr.append([_nm[_f], f'{r.rho_b:.3f}', f'{r.gamma2:+.2f}', f'{r.outer_unadj:.1f}', f'{r.outer_exact:.1f}', f'{r.top_unadj:.1f}', f'{r.top_exact:.1f}'])
    _cr.append('--') if _f != 'deceased' else None
_wo = re.findall(r'^\s+(all 13 features|without FemaleRatio[^\n]*?)\s{2,}(top quartile|outer vs middle)\s+unadjusted OR ([\d.]+) \(p ([\d.]+)\); log-n adjusted OR ([\d.]+) \(p ([\d.]+)\); exact-n \(20 strata\) CMH p ([\d.]+)', _cgt, re.M)
tab(32, 'Correlated sampling errors of detector features that are averaged over the same beneficiaries as the attribute',
 'Panel A. Type I error (\\%) of the audit of mean patient age at no age effect on detection ($\\tau=0.9$ years, 506 labeled providers, 2,000 replicates per row, Monte Carlo SE about 0.5 points). The within-provider correlation $\\rho_b$ between beneficiary age and the feature is the observed one (' + ', '.join(f'{k} {v}' for k, v in _rho.items()) + ') or twice it; $\\gamma_2$ is the effect of the standardized provider mean of the feature on the log odds of detection (zero, fitted, twice fitted). Unadj., unadjusted test; Exact, Mantel--Haenszel test stratified on 20 quantile strata of panel size.',
 ['Feature','$\\rho_b$','$\\gamma_2$','Outer: unadj.','Outer: exact','Top: unadj.','Top: exact'], _cr, spec='lcccccc', small='\\footnotesize')
sub('Panel B. Table 1 rows 1 and 2 with all 13 detector features and without the three co-aggregated features (class-weighted logistic regression, 506 labeled providers)', ['Detector features','Partition','Unadj.\\ OR ($p$)','Adj.\\ OR ($p$)','Exact-n CMH $p$'],
 [[('All 13' if a.startswith('all') else 'Without the three'), b, f'{c} ({d})', f'{e} ({f_})', g_] for a, b, c, d, e, f_, g_ in _wo], spec='llccc', size='\\footnotesize')

_st = pd.read_csv(OUT / 'strata_sensitivity.csv'); _srows = []
for (_t, _m), q in _st.groupby(['tau', 'm']):
    for _o in (1.0, 0.7):
        qq = q[q.OR_true == _o]
        _srows.append([f'{_t:.2f}', f'{int(_m):,}', f'{_o:.1f}'] + [f'{qq[qq.K.astype(str) == _k].reject.iloc[0]:.1f}' if (qq.K.astype(str) == _k).any() else '--' for _k in ('10', '20', '40', '80', 'exact')])
_kv = sorted(_st.K.unique())
tab(33, 'Number of strata of panel size in the Mantel--Haenszel audit estimate',
 'Rejection rate (\\%) of the Mantel--Haenszel test of the outer-versus-middle partition at the 5\\% level, 2,000 replicates per cell (Monte Carlo SE about 0.5 points), by number of equal-count strata of panel size (exact: one stratum per panel size). Odds ratio 1.0 gives the type I error, 0.7 the power. The worst type I error over the grid is 9.4\\% for 10 strata, 5.9\\% for 20, 5.6\\% for 40, 5.5\\% for 80 and 6.0\\% for exact panel size; Algorithm~1 uses 20 strata when fewer than 2,000 units are audited and exact panel size otherwise.',
 ['$\\tau$ (years)','Audited units','True OR','10','20','40','80','Exact'], _srows, spec='rrrrrrrr', small='\\footnotesize')

_gp = pd.read_csv(OUT / 'cms_gap_identity.csv'); _gl = (OUT / 'cms_gap_identity_output.txt').read_text().splitlines()
def _gsel(det, head):
    i = [k for k, l in enumerate(_gl) if l.startswith(f'== {det}, {head}')][0]; blk = []
    for l in _gl[i + 1:]:
        if l.startswith('==') or not l.strip(): break
        blk.append(l)
    return blk
_names = dict(P0_50='Empirical $\\pi(n)$, $h(n)$, 50 bins', P0_100='Empirical, 100 bins', P0_200='Empirical, 200 bins', P1='Normal, constant mean', P2='Normal, mean trend in $\\log n$', P3='Normal, mean trend and $\\tau^2(n)$ by size band', P1_emp='Constant mean, empirical flag rate', P2_emp='Mean trend, empirical flag rate', P3_emp='Trend and $\\tau^2(n)$, empirical flag rate')
_grow = []
for det in ('T1', 'T2'):
    for l in _gsel(det, 'fail Stage 0'):
        m = re.match(r'\s+(\S+)\s+median \|diff\| ([\d.]+); median pred/obs \(obs > 0.10, n = (\d+)\): ([\d.]+); corr (-?[\d.]+)', l)
        if m and m.group(1) in _names: _grow.append([det, _names[m.group(1)], m.group(2), m.group(4), m.group(5)])
    _grow.append('--')
_cc = (OUT / 'cms_gap_identity_output.txt').read_text(); _crow = []
for det in ('T1', 'T2'):
    seg = _cc[_cc.index('Complete-case audits'):]; seg = seg[seg.index(f'== {det}:'):]; seg = seg[:seg.index('\n\n')] if '\n\n' in seg else seg
    for l in seg.splitlines()[1:]:
        m = re.match(r'\s+(\S+)\s+n = (\d+); median \|diff\| ([\d.]+); median pred/obs \(obs > 0.10, n = \d+\): ([\d.]+); corr (-?[\d.]+)', l)
        _cn = dict(P0_100_cc='Empirical, 100 bins', P1_cc='Normal, constant mean', P2_cc='Normal, mean trend', P3_cc='Normal, mean trend and $\\tau^2(n)$', P4_cc='Beta-binomial, trend and dispersion', P4_emp_cc='Beta-binomial, empirical flag rate', P3_emp_cc='Normal, trend and $\\tau^2(n)$, empirical flag rate', P2_emp_cc='Normal, mean trend, empirical flag rate')
        if m and m.group(1) in _cn: _crow.append([det, _cn[m.group(1)], m.group(2), m.group(3), m.group(4), m.group(5)])
_bl = _gp[_gp.detector == 'T1'].groupby('attribute').q_blank.median()
tab(34, 'Why the observed Medicare flag-rate gaps exceed the predicted ones (post hoc)',
 'Predicted and observed log odds ratios of being flagged for the outer-versus-middle partition, audited units = providers not excluded, eight largest specialties (\\texttt{cms\\_gap\\_identity.py}). Panel A: the 39 audits per screening model that fail Stage 0; median absolute difference between observed and predicted log odds ratio, median predicted/observed ratio among audits with an observed log odds ratio above 0.10, and correlation across audits. For T1 the prediction with the empirical share of the extreme groups and the empirical flag rate within bins of panel size is an identity of Proposition~1(i) and reproduces the observed value. Panel B: audits restricted to providers whose defining count is reported (complete cases).',
 ['Model','Prediction of the log odds ratio','Median $|$diff$|$','Median pred./obs.','Correlation'], _grow[:-1], spec='llccc', small='\\footnotesize')
sub('Panel B. Complete-case audits (providers whose defining count is reported; audits with at least 200 audited providers)', ['Model','Prediction','Audits','Median $|$diff$|$','Median pred./obs.','Correlation'], _crow, spec='llcccc', size='\\footnotesize')
w('Share of audited providers with a blank defining count (median over specialties): ' + '; '.join(f'{k} {v*100:.1f}\\%' for k, v in _bl.items()) + '.\n')

# Tables moved from the main text (src/supp_moved.py)
from supp_moved import MOVED
for _n, (_title, _note, _tabular) in sorted(MOVED.items()):
    w(f'\\Needspace{{14\\baselineskip}}'); w(f'\\subsection*{{Table S{_n}. {_title}}}')
    if _note: w(_note + '\n')
    w('\\begin{center}\\small\\resizebox{\\textwidth}{!}{' + _tabular + '}\\end{center}')

# Tables S38-S39 (estimands and notation)
tab(38, 'Estimand of each audit: fairness criterion, outcome, population and reported quantity',
 'Odds ratios compare the outer quartiles (or the top quartile) of the measured attribute with the rest of the audited units; all detection outcomes are out-of-fold predictions. The screening models T1 and T2 and the exclusion labels are stand-ins for an operational detector, not reproductions of one.',
 ['Audit (main text)','Fairness criterion','Outcome','Audited population','Estimand reported'],
 [['Primary dataset, detection (Section IV-B to IV-D; Tables 1, 2, 5 a--c)','Equal opportunity (true-positive rate gap)','Flag by class-weighted logistic regression (out of fold)','506 fraud-labeled providers ($L=1$)','Odds ratio of detection; unadjusted, stratified on exact $n$, center split'],
  ['Primary dataset, burden (Section IV-B)','Flag-rate burden among providers without a fraud label (false-positive-rate type)','Flag by the same model','Providers without a fraud label','Odds ratio of being flagged; adjusted and equivalence test'],
  ['Medicare flag-rate audits (Section IV-G; Table 3, Table 5 d--e)','Demographic parity of the flag rate within specialty','Flag by screening model T1 (type and panel size) or T2 (adds utilization and payment fields), the 10\\% highest out-of-fold scores within each specialty','Providers not excluded, eight largest specialties (574,474)','Odds ratio of being flagged; predicted from Proposition 1, observed unadjusted, center split, spline, exact $n$'],
  ['Medicare audits against exclusions (Table 5 f--g; Table S12)','Equal opportunity among providers later excluded','Flag by T1 or T2 for providers excluded on or after 1 January 2023','416 excluded providers (164 fraud-related)','Odds ratio of detection for the top quartile of mean age; partition branch of Algorithm 1'],
  ['Mitigation (Section IV-J)','Equalized-odds and demographic-parity differences (Fairlearn)','Flag of the mitigated classifier (30 draws)','Primary dataset, five-fold out of fold','Differences in rates and recall, flag rate and precision before and after']],
 spec='p{3.4cm}p{3.0cm}p{3.4cm}p{2.9cm}p{3.3cm}', small='\\footnotesize', need=30)
tab(39, 'Notation',
 '',
 ['Symbol','Meaning'],
 [['$i$, $n_i$ (also $N$)','provider; panel size (number of unique beneficiaries)'],
  ['$A^{*}_i$, $A_i$','true patient mix of the provider (here mean age); measured mean over the beneficiaries billed'],
  ['$\\mu$, $\\tau^2$, $\\sigma_w^2$','population mean and variance of the true provider means; within-provider variance of the characteristic'],
  ['$R_i=\\tau^2/(\\tau^2+\\sigma_w^2/n_i)$','reliability of provider $i$'],
  ['$S$, $G_i$','partition set (outer quartiles, top quartile); indicator that the measured $A_i$ lies in $S$'],
  ['$L_i$, $D_i$','fraud label supplied; detection (flag) among labeled providers'],
  ['$h(n)=\\Pr(D=1\\mid n,L=1)$, $\\pi(n)=\\Pr(G=1\\mid n)$','detection rate and group-membership probability at panel size $n$'],
  ['$\\Delta_{\\mathrm{obs}}$, $\\Delta^{*}$, $\\Delta_N$','gap between measured groups; gap between true-composition groups; gap between measured groups at equal panel size'],
  ['$\\eta_G$, $\\eta_D$, $\\rho$, $\\phi$','correlation ratios of group membership and of detection with panel size; their correlation; correlation of $D$ and $G$ (Corollary 1)'],
  ['$\\hat r$','rate at which an audit of $m$ units reports a significant spurious disparity (Corollary 1(c))'],
  ['$m$','number of audited units'],
  ['$M$, $\\varepsilon$, $\\alpha_s$','expected misclassification of the audited units and its tolerance; tolerated spurious-disparity rate'],
  ['$\\delta$, $\\delta_M$, $\\kappa$, $\\kappa_{\\min}$','smallest true odds ratio that matters; the odds ratio it takes on the measured partition; $\\log\\delta_M/\\log\\delta$ (capped at 1); its minimum for a true-scale conclusion'],
  ['MDE','smallest true odds ratio detected with 80\\% power'],
  ['$\\hat A_i=R_iA_i+(1-R_i)\\bar A$','shrunken (posterior-mean) estimate; posterior draws $\\tilde\\theta_i$ and membership probabilities $X_i$ in Proposition 2']],
 spec='p{5.6cm}p{10.4cm}', small='\\footnotesize')


# Tables S40-S45 (they read the output files of the scripts named in each note)
import pandas as _pd
OUTD = Path(__file__).resolve().parent.parent / 'output'
def _txt(name): return (OUTD / name).read_text() if (OUTD / name).exists() else None
_fb = _txt('fold_bootstrap_output.txt')
if _fb:
    _m = re.findall(r'(unadjusted|with log panel size): median ([\d.]+); 95% percentile interval \[([\d.]+), ([\d.]+)\]; share of resamples with OR < 1: ([\d.]+)%', _fb)
    _pt = re.search(r'unadjusted OR ([\d.]+); with log panel size ([\d.]+)', _fb); _nb = re.search(r'(\d+) bootstrap resamples', _fb).group(1)
    tab(40, 'Interval of the headline odds ratios when the whole pipeline is resampled',
     f'Providers are drawn with replacement ({_nb} resamples), folds are reassigned within class, the class-weighted logistic regression is refitted to give new out-of-fold predictions, and the audit odds ratio of the outer-versus-middle partition is recomputed among the fraud-labeled providers (script fold\\_bootstrap.py). The Wald interval of the main text treats the out-of-fold predictions as independent.',
     ['Odds ratio (outer vs middle)','Point estimate','Wald 95\\% CI (main text)','Bootstrap median','Bootstrap 95\\% interval','Resamples with OR $<1$ (\\%)'],
     [['Unadjusted', _pt.group(1), '0.282 to 0.805', _m[0][1], f'{_m[0][2]} to {_m[0][3]}', _m[0][4]],
      ['With log panel size', _pt.group(2), '--', _m[1][1], f'{_m[1][2]} to {_m[1][3]}', _m[1][4]]], spec='lccccc', small='\\footnotesize', resize=True)
_mu = _txt('multiplicity_output.txt')
if _mu:
    _rows = []
    for ln in _mu.splitlines():
        m_ = re.match(r'\s*(failing attributes, T1|failing attributes, T2|failing attributes, both|all audits)\s+(unadjusted|spline-adjusted|exact panel size|center split)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', ln)
        if m_: _rows.append([m_.group(1).replace('failing attributes, ', 'failing, '), m_.group(2), *m_.groups()[2:]])
    tab(41, 'Significant Medicare flag-rate audits before and after multiplicity correction',
     'Audits with $p<0.05$ in the observed flag-rate audits (96 audits, 78 on attributes that fail Stage 0), without correction and after Holm, Benjamini--Hochberg and Bonferroni correction within each row (script multiplicity.py). The audits are descriptive; Algorithm 1 is applied to each audit separately and no conclusion rests on one significance test.',
     ['Audits','Test','Audits tested','Raw','Holm','BH','Bonferroni'], _rows, spec='llccccc', small='\\footnotesize')
_al = OUTD / 'alternatives_comparison.csv'
if _al.exists():
    _t = _pd.read_csv(_al); _ks = [('naive', 'Naive'), ('min30', '$n\\ge30$'), ('min100', '$n\\ge100$'), ('funnel0', 'Funnel'), ('funnel_od', 'Funnel (over-disp.)'), ('soft', 'Soft'), ('soft_size', 'Soft + size'), ('mcsimex', 'MC-SIMEX'), ('mcsimex_size', 'MC-SIMEX + size'), ('simex_cont', 'SIMEX (cont.)'), ('croon', 'Croon'), ('croon_size', 'Croon + size'), ('stratified', 'Stratified')]
    _rows = []
    for _, r_ in _t.iterrows():
        _rows.append([r_['audit'], f'{r_["tau"]:g}', f'{r_["rho"]:g}', f'{r_["OR_true"]:g}'] + [('--' if _pd.isna(r_[k + '_rej']) else f'{r_[k + "_rej"]:.1f}') for k, _ in _ks])
    tab(42, 'Alternatives to the reliability check in the planted-effect simulation: rejection rate at the 5\\% level (\\%)',
     'Same data-generating process as Table S7 (true effect with odds ratio OR planted on the true outer quartiles of the age; detection otherwise depends on panel size). Type I error at OR $=1$, power at OR $=0.7$; $\\rho$ is the correlation of true age with log panel size. Naive: outer quartiles of the measured age. $n\\ge30$, $n\\ge100$: the same after dropping providers below the panel-size threshold. Funnel: group = outside the 95\\% funnel limits (sampling error only; over-dispersed: limits widened by the estimated $\\tau^2$). Soft: posterior probability of the true outer group as a continuous exposure. MC-SIMEX: misclassification SIMEX for the outer label with the matrix of the unit-level model averaged over units. SIMEX (cont.) and Croon: SIMEX and the empirical-Bayes posterior mean of the continuous age, entered linearly, which cannot represent a two-tail effect, so only their type I error is informative. Stratified: exact panel size, 20 quantile strata (script alternatives\\_comparison.py). Monte Carlo SE about 0.5 points.',
     ['Audit','$\\tau$','$\\rho$','OR'] + [lab for _, lab in _ks], _rows, spec='lccc' + 'r' * len(_ks), small='\\small', need=30, resize=True)
_up = _txt('uncertainty_propagation_output.txt') + '\n' + _txt('uncertainty_propagation_oig_output.txt')
if _up:
    _rows = []
    for blk in re.split(r'(?m)^== ', _up)[1:]:
        lab = blk.split(':')[0]; g = lambda k: re.search(re.escape(k) + r': 95% interval \[([\d.e+-]+), ([\d.e+-]+)\]', blk)
        pt = re.search(r'point: tau2 ([\d.e+-]+)\s+M ([\d.]+)%\s+r_hat ([\d.]+)%\s+delta_M ([\d.]+)\s+kappa ([\d.]+)', blk); nd = re.search(r'(\d+) bootstrap draws', blk).group(1)
        f = lambda k, d=1: f'{float(g(k).group(1)):.{d}f} to {float(g(k).group(2)):.{d}f}'
        sh = re.search(r'branch shares: (.*)', blk).group(1).replace('%', '\\%')
        _rows.append([lab, nd, f'{float(pt.group(2)):.1f}', f('M (%)'), f'{float(pt.group(3)):.1f}', f('r_hat (%)'), pt.group(4), f('delta_M', 3), pt.group(5), f('kappa', 2), sh])
    tab(43, 'Uncertainty of the Stage 0 quantities in Table 5 (parametric bootstrap)',
     'The measured attribute of every unit is regenerated from the fitted random-effects model, Stage 0 is rerun on each draw (REML, boundary test, $M$ by simulation, $\\eta_G$, $\\hat r$, attenuated margin) and the 2.5th and 97.5th percentiles are reported (scripts uncertainty\\_propagation.py for (a)--(e) and uncertainty\\_propagation\\_oig.py for (f) and (g); 500 draws for (a)--(c), 100 for (d), (e), 200 for (f), (g), where each audit takes about 35 minutes). $\\sigma_w$ is estimated from about $10^5$ individuals or providers and is not resampled. The percentile intervals are not centered on the point estimates and can exclude them where a statistic depends nonlinearly on the re-estimated $\\tau^2$ (the bootstrap draws are regenerated at the REML estimate). Branch shares are the shares of draws ending in each branch; ``decline to partition\'\' appears for the share female, where $\\hat\\tau^2$ is on the boundary.',
     ['Audit','Draws','$M$ (\\%)','95\\% interval','$\\hat r$ (\\%)','95\\% interval','$\\delta_M$','95\\% interval','$\\kappa$','95\\% interval','Branch shares'], _rows, spec='p{3.3cm}rrcrcrcrcp{2.2cm}', small='\\small', need=25, resize=True)
_te = _txt('test_equivalence_output.txt')
if _te:
    _rows = []
    for ln in _te.splitlines():
        m_ = re.match(r'\s*([\d.]+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', ln)
        if m_: _rows.append([m_.group(1), m_.group(2), m_.group(3), *[f'{float(x):.1f}' for x in m_.groups()[3:8]], f'{float(m_.group(9)):.1f}'])
    tab(44, 'Pearson, Wald, likelihood-ratio and Firth tests of the group effect under the null simulation',
     'Rejection rate (\\%) at the 5\\% level when detection depends on panel size only (no age effect), outer-versus-middle partition of the measured age, with $m$ labeled providers (script test\\_equivalence.py). Pearson is the chi-square test of the $2\\times2$ table (statistic $m\\hat\\phi^{2}$) used in Corollary 1(c); Wald and likelihood-ratio refer to the logistic regression of detection on the group indicator; Firth is the penalized likelihood-ratio test. Agreement is the share of replicates in which the Pearson and Wald decisions coincide; the last column is the mean smallest expected cell count of the $2\\times2$ table.',
     ['$\\tau$','$m$','Replicates','Pearson','Wald','LR','Firth','Agreement','Min. expected cell'], [[r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]] for r in _rows], spec='lrrrrrrrr', small='\\footnotesize')
_mc = _txt('mitigation_ci_output.txt')
if _mc:
    _rows = []
    for mm in re.finditer(r'\((\d)\) (prediction bootstrap|refit bootstrap)[^\n]*\n((?:  .*\n?)+)', _mc):
        for ln in mm.group(3).splitlines():
            q = re.match(r'\s+(EOD|DPD): before ([\d.]+) \[([\d.]+), ([\d.]+)\]; after ([\d.]+) \[([\d.]+), ([\d.]+)\]; before minus after ([\d.]+) \[([\d.]+), ([\d.]+)\]', ln)
            if q: _rows.append([mm.group(2).replace(' bootstrap', ''), q.group(1), f'{q.group(2)} ({q.group(3)}, {q.group(4)})', f'{q.group(5)} ({q.group(6)}, {q.group(7)})', f'{q.group(8)} ({q.group(9)}, {q.group(10)})'])
    tab(45, 'Equalized-odds and demographic-parity differences before and after mitigation, with bootstrap intervals',
     'Class-weighted logistic regression with an exponentiated-gradient reduction under an equalized-odds constraint on the outer-versus-middle age groups (Section IV-J). Prediction: the 5,410 providers are resampled with the stored out-of-fold predictions held fixed. Refit: providers are resampled, folds reassigned and both models refitted on every resample. Means with 95\\% percentile intervals (script mitigation\\_ci.py).',
     ['Bootstrap','Difference','Before','After','Before minus after'], _rows, spec='llccc', small='\\footnotesize')

import csv as _csv
_f = OUT / 'audit_screen_extraction.csv'
if _f.exists():
    _R = list(_csv.DictReader(open(_f)))
    def _e(x): return x.replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('>=', '$\\geq$').replace('~', '\\~{}')
    _inc = [r for r in _R if r['decision'] == 'include']
    _exc = [r for r in _R if r['decision'].startswith('exclude')]
    _na = [r for r in _R if r['decision'].startswith('not assessed')]
    _yes = lambda k: sum(r[k].startswith('yes') for r in _inc)
    _rows = ['Audits that define groups by a unit-level or area-level aggregate']
    for r in _inc:
        _rows.append([r['id'], _e(r['reference']), _e(r['level']), _e(r['n_reported']), _e(r['min_unit_size_rule']), _e(r['reliability_assessed'])])
    _rows += ['--', f'Excluded: groups defined by individual attributes ({len(_exc) - 1}) or another attribute type (1)']
    for r in _exc:
        _rows.append([r['id'], _e(r['reference']), _e(r['level']), '', '', ''])
    _rows += ['--', f'Not assessed: page not retrievable ({len(_na)} entries)']
    for r in _na:
        _rows.append([r['id'], _e(r['reference']), '', '', '', ''])
    tab(46, 'Screening of fairness and disparity audits for the practice of defining groups by unit-level aggregates',
     f'Exploratory screen, not a systematic review: records found by web search on 30 November to 1 December 2026 (queries on hospital-, facility-, school- and area-level fairness or disparity audits), opened one at a time; the retrieved text (abstract or full text) was read through an automated page-extraction step and coded by one person, with no second coder and no database search (PubMed, ACM DL, IEEE Xplore and Google Scholar were not reachable). Of {len(_R)} records opened, {len(_R) - len(_na)} were assessed, {len(_inc)} defined groups by a unit-level or area-level aggregate (denominator $N={len(_inc)}$), {_yes("min_unit_size_rule")} stated or applied a minimum number of cases per unit for the aggregate ($k={_yes("min_unit_size_rule")}$) and {_yes("reliability_assessed")} assessed the reliability of the aggregate ($j={_yes("reliability_assessed")}$). Coding rules: ``minimum unit size\'\' requires a stated minimum denominator for the aggregate (a covariate for bed count does not count); ``reliability\'\' requires a reliability, intraclass or precision measure of the aggregate itself (confidence intervals of outcomes do not count). The sample is dominated by papers that the search reached, so the counts describe this sample, not the literature; the file output/audit\\_screen\\_extraction.csv holds the fields for each record.',
     ['\\#','Reference','Group-defining attribute','Unit sizes reported','Minimum unit size','Reliability assessed'], _rows,
     spec='rp{3.6cm}p{3.6cm}p{2.6cm}p{2.4cm}p{2.0cm}', small='\\scriptsize', need=30)
_pcf = OUTD / 'positive_control_cms.csv'
if _pcf.exists():
    _P = pd.read_csv(_pcf); _rows = []
    for (_a, _d), _g in _P.groupby(['attr', 'det'], sort=False):
        _rows.append(f'{"Mean patient age" if _a == "mean age" else "Share of female beneficiaries"}, screening model {_d}')
        for _, r in _g.iterrows():
            _rows.append([f'{r.OR_true:.2f}', f'{r.median_kappa:.2f}', f'{r.P_supported:.1f}', f'{r.P_true:.1f}', f'{r.P_meas:.1f}', f'{r.P_inconcl:.1f}',
                          f'{r.unadj_rej:.1f}', f'{r.spline_rej:.1f}', f'{r.exactn_rej:.1f}', f'{r.oracle_strat_rej:.1f}', f'{r.center_rej:.1f}'])
    tab(47, 'Positive control on the panel sizes of Medicare Internal Medicine',
     f'Detection is simulated and every other input is taken from the 2021--2022 Medicare panel (script positive\\_control\\_cms.py): the real panel sizes of the 84,859 Internal Medicine providers with more than ten beneficiaries, the trend of mean age in log panel size, the within-provider standard deviation of age (paired-year estimate) and, for the share of female beneficiaries, the Stage 0 estimates of the real audit (Table 5(d)). A true odds ratio of detection is planted on the outer quartiles of the true composition; detection depends on log panel size with the slope observed in Medicare (--1.41 per SD for T1, --0.75 for T2) and 10\\% of providers are detected at a true odds ratio of 1. {int(_P.reps.iloc[0])} replicates per cell. Conclusions of Algorithm 1: shares of replicates (\\%) with attribution supported, true-scale effect of size 0.70 excluded, measured-partition effect excluded only, inconclusive. Rejection rates (\\%) at the 5\\% level of the unadjusted, spline-adjusted and exact-$n$ stratified audits, and of the stratified audit on the true groups (oracle); center: rejection rate of the split at the median. $\\kappa$: median share of the planted effect that survives on the measured groups. Rows without a conclusion total are declined or not assessable.',
     ['True OR','$\\kappa$','Supp.','Excl.','Meas.','Inconcl.','Unadj.','Spline','Exact $n$','Oracle','Center'], _rows, spec='rrrrrrrrrrr', small='\\scriptsize', need=30)
w('\\Needspace{20\\baselineskip}\\subsection*{Figure S1. The aggregation mechanism in CMS claims}\n\\begin{center}\\includegraphics[width=\\textwidth]{fig4.png}\\end{center}\n(a) The year-over-year standard deviation of a provider\'s measured mean age falls about fivefold from the smallest to the largest panel-size band, in two disjoint year pairs. (b) Within each of the eight largest specialties, the year-over-year correlation of measured mean age is lower in the bottom panel-size quartile than in the top quartile (2021--2022; 2018--2019 in Table S9, Panel B). CRNA, certified registered nurse anesthetist.\n')
w('\\Needspace{24\\baselineskip}\\subsection*{Figure S2. Stage 0 and Algorithm 1 as a flowchart}\n\\begin{center}\\includegraphics[width=0.78\\textwidth]{fig_flow.png}\\end{center}\nStage 0 (completeness gate, boundary test, reliability, expected misclassification, predicted spurious-disparity rate) decides whether the audit partitions on the observed attribute or stratifies on exact panel size; Stages 1 to 4 are the evidence chain of Section III-E, and the decision rule ends in one of four conclusions. $\\epsilon$ is the tolerated expected misclassification.\n')
if (OUT / 'fig_funnel_cms.png').exists():
    w('\\Needspace{22\\baselineskip}\\subsection*{Figure S3. Funnel of provider mean patient age against panel size, Medicare Internal Medicine}\n\\begin{center}\\includegraphics[width=0.85\\textwidth]{fig_funnel_cms.png}\\end{center}\nEach point is a provider of the 2022 file (all Internal Medicine providers of the cohort; script make\\_fig\\_funnel\\_cms.py). Dashed: limits for sampling error alone, $\\hat\\mu\\pm1.96\\sigma_w/\\sqrt{n}$; red: limits widened by the between-provider variance, $\\hat\\mu\\pm1.96\\sqrt{\\hat\\tau^{2}+\\sigma_w^{2}/n}$; blue: the quartile cut-offs that define the outer groups. The quartile cut-offs (72.0 and 76.0 years) lie inside the dashed funnel for panels below about 150 beneficiaries, so for those providers membership in the outer groups cannot be told from sampling error; 46.3\\% of providers lie inside the dashed funnel, and the red limits show that real between-provider differences remain.\n')
w('\\end{document}')
# Renumber the tables into the order of first citation in the main text. The ids used above are internal;
# FIRST_CITED lists them in the order the main text first cites them .
FIRST_CITED = [6, 21, 26, 19, 22, 31, 14, 18, 20, 24, 10, 8, 2, 30, 1, 15, 5, 23, 27, 3, 28, 17, 29, 13, 7, 9, 12, 4, 25, 16, 11, 32, 35, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]
NEWNO = {old_: i + 1 for i, old_ in enumerate(FIRST_CITED)}
_txt = '\n'.join(out)
_parts = re.split(r'(?=\\Needspace\{\d+\\baselineskip\}\n\\subsection\*\{Table S\d+\.)', _txt)
_tail_i = _parts[-1].index('\\end{document}'); _end = _parts[-1][_tail_i:]; _parts[-1] = _parts[-1][:_tail_i]
_head, _secs = _parts[0], _parts[1:]
_secs.sort(key=lambda t: NEWNO[int(re.search(r'Table S(\d+)\.', t).group(1))])
_txt = _head + ''.join(_secs) + _end
_txt = re.sub(r'(Tables?~?\s?)S(\d+)', lambda m: m.group(1) + 'S' + str(NEWNO[int(m.group(2))]), _txt)
D.mkdir(parents=True, exist_ok=True)
(D / 'supplement.tex').write_text(_txt)
print('written', D / 'supplement.tex')
