#!/usr/bin/env python3
"""Regenerate the outputs of the paper with one command.

    python run_all.py                 # steps that need only the files in this repository
    python run_all.py --quick         # the same with small simulation sizes (smoke test, minutes)
    python run_all.py --cms2022 CMS2022_EXTRACT.csv.gz --leie UPDATED.csv    # adds the Medicare flag-rate audit and the LEIE check
    python run_all.py --list          # show the steps and what each needs
    python run_all.py --skip a.py,b.py   # leave out named steps (for example the slowest ones)

Steps whose inputs are not supplied are skipped and reported at the end. Each step writes into output/
(see README.md for the script-to-output map). Run from the repository root.
"""
import os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
args = sys.argv[1:]
def opt(name):
    return args[args.index(name) + 1] if name in args else None
QUICK, LIST = '--quick' in args, '--list' in args
CMS22, LEIE = opt('--cms2022'), opt('--leie')
SKIP = set((opt('--skip') or '').split(','))
RAW = ROOT / 'data' / 'raw' / 'Train-1542865627584.csv'
reps = {'SIM_REPS': '50'} if QUICK else {}

# (script, arguments, environment, requirement or None)
CORE = [
    ('primary_cw.py', [], {}, None),
    ('table4_cw.py', [], {}, None),
    ('table4b.py', [], {}, None),
    ('cw_text_numbers.py', [], {}, None),
    ('reliability_decomposition.py', [], {}, None),
    ('variance_component_inference.py', [], {}, None),
    ('rstar_table.py', [], {}, None),
    ('misclassification_by_reliability.py', [], {}, None),
    ('prop1_analytic.py', [], {}, None),
    ('prespecified_partitions.py', [], {}, None),
    ('supplement_runs.py', [], {}, None),
    ('ablation_size_features.py', [], {}, None),
    ('mitigation_burden.py', [], {}, None),
    ('algorithm1_table.py', [], {}, None),
    ('mitigation_size_groups.py', [], {}, None),
    ('prop2_observed.py', [], {}, None),
    ('sim5k.py', [], reps, None),
    ('make_null_sim_csv.py', [], {}, None),
    ('prop2_check.py', [], reps, None),
    ('eiv_remedy.py', [], reps, None),
    ('planted_effect_power.py', [], reps, None),
    ('positive_control_cms.py', [], {'SIM_REPS': '10'} if QUICK else {'SIM_REPS': '200'}, None),   # positive control on the panel sizes of Medicare Internal Medicine (Table 6, Table S47); about 50 minutes with 2 processes
    ('stepwise_size_adjustment.py', [], reps, None),
    ('noisy_attribute_comparison.py', [], reps, None),
    ('cms_coupling_check.py', [], {}, None),
    ('cms_exposure.py', [], {'SIM_REPS': '50'} if QUICK else {'SIM_REPS': '1000'}, None),   # the Monte Carlo check of the asymptotic rate is reported with 1000 replicates
    ('corollary1.py', [], {}, None),
    ('prop1_nonwhite.py', [], {}, None),
    ('robustness_extras.py', [], {}, None),
    ('sensitivity_groupwise_smote.py', [], {}, None),
    ('make_figures_1_2.py', [], {}, None),
    ('make_fig2_cw.py', [], {}, None),
    ('make_fig_null.py', [], {}, None),
    ('make_figure_cms.py', [], {}, None),
    ('strata_sensitivity.py', [], {'SIM_REPS': '50' if QUICK else '2000'}, None),
    ('make_fig_exposure.py', [], {}, None),
    ('make_fig_flow.py', [], {}, None),
    ('fold_bootstrap.py', [], {'BOOT': '5' if QUICK else '200'}, None),
    ('mitigation_ci.py', [], {'BOOT_P': '20' if QUICK else '1000', 'BOOT_R': '1' if QUICK else '40'}, None),
    ('alternatives_comparison.py', [], {'SIM_REPS': '50' if QUICK else '2000'}, None),
    ('test_equivalence.py', [], {'SIM_REPS': '30' if QUICK else '1000', 'CELLS': '2' if QUICK else ''}, None),
]
OPTIONAL = [
    ('reliability_checks_primary.py', [], {}, ('data/raw (Kaggle Train_*.csv)', RAW.exists())),
    ('coaggregated_features.py', [], {'SIM_REPS': '50' if QUICK else '2000'}, ('data/raw (Kaggle Train_*.csv)', RAW.exists())),
    ('permutation_null.py', ['50' if QUICK else '5000'], {}, ('data/raw (Kaggle Train_*.csv)', RAW.exists())),
    ('patient_level_audit.py', [], {}, ('data/raw (Kaggle Train_*.csv)', RAW.exists())),
    ('flag_rate_predict.py', [CMS22 or '', LEIE or ''], {}, ('--cms2022 and --leie', bool(CMS22 and LEIE))),
    ('flag_rate_observe.py', [CMS22 or '', LEIE or ''], {}, ('--cms2022 and --leie', bool(CMS22 and LEIE))),
    ('cms_artifact_decomposition.py', [CMS22 or ''], {}, ('--cms2022', bool(CMS22))),
    ('exact_n_summary.py', [], {}, ('--cms2022 and --leie', bool(CMS22 and LEIE))),
    ('algorithm1_table_cms.py', [CMS22 or ''], {}, ('--cms2022', bool(CMS22))),
    ('algorithm1_sensitivity.py', [CMS22 or '', LEIE or ''], {}, ('--cms2022 and --leie', bool(CMS22 and LEIE))),
    ('real_partition_audit.py', [CMS22 or '', LEIE or ''], {}, ('--cms2022 and --leie', bool(CMS22 and LEIE))),
    ('cms_gap_identity.py', [CMS22 or ''], {}, ('--cms2022 (after flag_rate_predict.py/flag_rate_observe.py)', bool(CMS22))),
    ('leie_composition.py', [LEIE or ''], {}, ('--leie', bool(LEIE))),
    ('mitigation_burden.py', [], {}, None),
    ('leie_cms_check.py', [LEIE or ''], {}, ('--leie', bool(LEIE))),
    ('cms_stage0_sweep.py', [CMS22 or ''], {}, ('--cms2022', bool(CMS22))),
    ('make_fig_funnel_cms.py', [CMS22 or ''], {}, ('--cms2022', bool(CMS22))),
    ('uncertainty_propagation.py', [CMS22 or ''] if CMS22 else [], {'BOOT': '10' if QUICK else '500'}, None),
    ('uncertainty_propagation_oig.py', [CMS22 or '', LEIE or ''], {'BOOT': '4' if QUICK else '200', 'B_INNER': '100'}, ('--cms2022 and --leie', bool(CMS22 and LEIE))),
    ('multiplicity.py', [], {}, ('output/flag_rate_observed.csv (after flag_rate_observe.py)', (ROOT / 'output' / 'flag_rate_observed.csv').exists())),
]
SLOW = [] if QUICK else [('mitigation_burden.py', ['RF'], {}, None)]      # random-forest base of the mitigation (several minutes)
steps = CORE + SLOW + [s for s in OPTIONAL if s[0] != 'mitigation_burden.py']
if LIST:
    for s, a, e, need in steps:
        print(f'{s:42s} needs: {need[0] if need else "repository files only"}')
    sys.exit(0)

(ROOT / 'output').mkdir(exist_ok=True)
report = []
for script, a, e, need in steps:
    if script in SKIP:
        report.append((script, 'skipped', 'by --skip')); continue
    if need and not need[1]:
        report.append((script, 'skipped', f'needs {need[0]}')); continue
    t0 = time.time(); print(f'--- {script} {" ".join(a)}', flush=True)
    r = subprocess.run([sys.executable, str(ROOT / 'src' / script)] + a, cwd=ROOT, env={**os.environ, **e})
    report.append((script, 'ok' if r.returncode == 0 else f'FAILED ({r.returncode})', f'{time.time() - t0:.0f} s'))
print('\n=== summary')
for s, st, note in report: print(f'{s:42s} {st:14s} {note}')
print('\nSupplement: python src/make_supplement.py OUTDIR, then pdflatex supplement.tex twice in OUTDIR.')
sys.exit(1 if any(r[1].startswith('FAILED') for r in report) else 0)
