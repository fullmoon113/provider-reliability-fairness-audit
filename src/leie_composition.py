"""Composition of the LEIE exclusion labels (supplement, LEIE table note): share of LEIE records dated 2023 or later that carry an NPI, and the exclusion
types of the providers matched to the CMS 2021-2022 panel. Usage: python src/leie_composition.py [LEIE_CSV]   (LEIE file: see data/DATA.md)"""
import sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
le = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'UPDATED.csv', dtype=str, low_memory=False)
le['d'] = pd.to_datetime(le['EXCLDATE'], format='%Y%m%d', errors='coerce'); post = le[le.d >= pd.Timestamp('2023-01-01')].copy()
post['NPI'] = pd.to_numeric(post['NPI'], errors='coerce').fillna(0).astype('int64')
cms = pd.read_csv(ROOT / 'data' / 'cms_2021_2022_merged.csv.gz', usecols=['Rndrng_NPI'], low_memory=False)
L = [f'LEIE records dated 2023 or later: {len(post):,}; with an NPI: {(post.NPI > 0).sum():,} ({(post.NPI > 0).mean() * 100:.1f}%)']
m = post[(post.NPI > 0) & post.NPI.isin(set(cms.Rndrng_NPI))].drop_duplicates('NPI'); L.append(f'matched to the CMS 2021-2022 panel: {len(m)} providers')
t = m.EXCLTYPE.str.replace(r'[^0-9A-Za-z]', '', regex=True).str.lower().value_counts()
L += [f'  {k}: {v} ({v / len(m) * 100:.1f}%)' for k, v in t.items()]
s = '\n'.join(L); print(s); (ROOT / 'output' / 'leie_composition_output.txt').write_text(s + '\n')
