"""Shared definitions of the Medicare flag-rate audit (paper Sections III-G and IV-G).
Inputs: the 2021-2022 provider panel (data/cms_2021_2022_merged.csv.gz), the 2022 "by Provider" file of CMS (columns listed in
EXTRACT_COLS; build the extract with src/make_cms2022_extract.py), and the OIG LEIE file (UPDATED.csv)."""
import os, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; DATA = ROOT / 'data'; OUT = ROOT / 'output'
FILL = 5.5                                    # suppressed category counts (1-10) are set to the midpoint, as in Table S7
YEAR = int(os.environ.get('CMS_YEAR', 2022))     # data year of the audited file: 2022 (main analysis) or 2023 (out-of-time check)
SUF = '' if YEAR == 2022 else f'_{YEAR}'         # suffix of the output files of the out-of-time check
CUT = pd.Timestamp(f'{YEAR + 1}-01-01')       # excluded on or after this date = positive label
EXTRACT_COLS = ['Rndrng_NPI', 'Rndrng_Prvdr_Type', 'Rndrng_Prvdr_Ent_Cd', 'Rndrng_Prvdr_Mdcr_Prtcptg_Ind', 'Tot_HCPCS_Cds', 'Tot_Benes',
                'Tot_Srvcs', 'Tot_Sbmtd_Chrg', 'Tot_Mdcr_Alowd_Amt', 'Tot_Mdcr_Pymt_Amt', 'Drug_Sprsn_Ind', 'Drug_Tot_Srvcs',
                'Drug_Mdcr_Pymt_Amt', 'Med_Sprsn_Ind', 'Med_Tot_Srvcs', 'Med_Mdcr_Pymt_Amt', 'Bene_Avg_Age', 'Bene_Age_LT_65_Cnt',
                'Bene_Age_65_74_Cnt', 'Bene_Age_75_84_Cnt', 'Bene_Age_GT_84_Cnt', 'Bene_Feml_Cnt', 'Bene_Male_Cnt', 'Bene_Race_Wht_Cnt',
                'Bene_Race_Black_Cnt', 'Bene_Race_API_Cnt', 'Bene_Race_Hspnc_Cnt', 'Bene_Race_NatInd_Cnt', 'Bene_Race_Othr_Cnt',
                'Bene_Dual_Cnt', 'Bene_Ndual_Cnt']
ATTRS = ['female', 'age 65-74', 'age 75-84', 'mean age', 'non-White', 'dual-eligible']
SPECIALTIES = 8                                # the eight largest provider types of the cohort
SW_MEAN_AGE = 12.52                            # fallback within-provider SD of age (CMS paired-year estimate)

def load_cohort(extract_path):
    """Provider table of the data year restricted to the NPIs of the panel, with the audited attributes.  For 2022 the panel is
    data/cms_2021_2022_merged.csv.gz; for the 2023 check (CMS_YEAR=2023) it is the 2022 extract named by CMS_PRIOR_EXTRACT, whose panel size and
    mean age play the role of the 2021 values (columns n21 and age21) in the estimate of sigma_w."""
    d = pd.read_csv(extract_path, low_memory=False)
    if YEAR == 2022:
        panel = pd.read_csv(DATA / 'cms_2021_2022_merged.csv.gz')
        n_prev, age_prev = panel.set_index('Rndrng_NPI').Tot_Benes_21, panel.set_index('Rndrng_NPI').Bene_Avg_Age_21
    else:
        pv = pd.read_csv(os.environ['CMS_PRIOR_EXTRACT'], usecols=['Rndrng_NPI', 'Tot_Benes', 'Bene_Avg_Age']).set_index('Rndrng_NPI')
        n_prev, age_prev = pv.Tot_Benes, pv.Bene_Avg_Age
    d = d[d.Rndrng_NPI.isin(n_prev.index)].copy()
    d['n21'] = d.Rndrng_NPI.map(n_prev); d['age21'] = d.Rndrng_NPI.map(age_prev)
    d = d.rename(columns={'Rndrng_NPI': 'NPI', 'Rndrng_Prvdr_Type': 'spec', 'Tot_Benes': 'n', 'Bene_Avg_Age': 'age'})
    f = lambda c: d[c].fillna(FILL)
    d['female'] = f('Bene_Feml_Cnt') / (f('Bene_Feml_Cnt') + f('Bene_Male_Cnt'))
    d['age 65-74'] = f('Bene_Age_65_74_Cnt') / d.n; d['age 75-84'] = f('Bene_Age_75_84_Cnt') / d.n
    race = ['Bene_Race_Wht_Cnt', 'Bene_Race_Black_Cnt', 'Bene_Race_API_Cnt', 'Bene_Race_Hspnc_Cnt', 'Bene_Race_NatInd_Cnt', 'Bene_Race_Othr_Cnt']
    rt = d[race].fillna(FILL).sum(axis=1).replace(0, np.nan)
    d['non-White'] = 1 - f('Bene_Race_Wht_Cnt') / rt
    d['dual-eligible'] = f('Bene_Dual_Cnt') / (f('Bene_Dual_Cnt') + f('Bene_Ndual_Cnt'))
    d['mean age'] = d.age
    d['logn'] = np.log(d.n)
    return d.reset_index(drop=True)

def leie_labels(d, leie_path):
    le = pd.read_csv(leie_path, dtype=str)
    le['NPI'] = pd.to_numeric(le['NPI'], errors='coerce').fillna(0).astype(np.int64)
    le = le[le.NPI > 0].copy(); le['dt'] = pd.to_datetime(le.EXCLDATE, format='%Y%m%d', errors='coerce')
    return d.NPI.isin(set(le.loc[le.dt >= CUT, 'NPI'])).astype(int).values

def sigma_w_mean_age(g):
    """Within-provider SD of age from the 2021 -> 2022 change, as in Table S26: slope of squared change on (1/n21 + 1/n22), providers with >= 50 beneficiaries."""
    dA = (g.age - g.age21).values; inv = (1 / g.n21 + 1 / g.n).values; keep = np.minimum(g.n21, g.n).values >= 50
    return float(np.sqrt(max(np.polyfit(inv[keep], dA[keep] ** 2, 1)[0], 1.0)))

def top_specialties(d, k=SPECIALTIES):
    return d.spec.value_counts().head(k).index.tolist()
