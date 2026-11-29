from pathlib import Path
HERE = Path(__file__).resolve().parent      # src/
ROOT = HERE.parent                          # repository root
DATA = ROOT / 'data'
OUT = ROOT / 'output'; OUT.mkdir(exist_ok=True)


import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,
 'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
 'figure.dpi':150,'savefig.dpi':300,'font.family':'DejaVu Sans'})
BINS=[0,20,50,100,200,500,1e9]; LAB=['11\u201320','21-50','51-100','101-200','201-500','>500']
a=pd.read_csv(DATA/'cms_2018_2019_merged.csv.gz',low_memory=False); a.columns=['NPI','v1','v2','age1','age2','spec']
b=pd.read_csv(DATA/'cms_2021_2022_merged.csv.gz',low_memory=False)
b=b.rename(columns={'Tot_Benes_21':'v1','Tot_Benes_22':'v2','Bene_Avg_Age_21':'age1','Bene_Avg_Age_22':'age2'})
def sd_by(d):
    d=d.copy(); d['vb']=pd.cut(d[['v1','v2']].min(1),BINS,labels=LAB)
    return d.groupby('vb',observed=True).apply(lambda s:(s.age2-s.age1).std())
s1,s2=sd_by(a),sd_by(b)
fig,ax=plt.subplots(1,2,figsize=(7.16,3.2),gridspec_kw={'width_ratios':[1,1.15]})
x=np.arange(len(LAB)); w=0.38
A=ax[0]
A.bar(x-w/2,[s1[l] for l in LAB],w,label='2018\u20132019',color='#4c72b0',edgecolor='black',lw=1)
A.bar(x+w/2,[s2[l] for l in LAB],w,label='2021\u20132022',color='#c44e52',edgecolor='black',lw=1)
A.set_xticks(x); A.set_xticklabels(['11\u201320','21\u201350','51\u2013100','101\u2013200','201\u2013500','>500'],rotation=35,ha='right',fontsize=8)
A.set_xlabel('Panel size (beneficiaries)',fontweight='bold')
A.set_ylabel('SD of year-over-year change\nin mean age (years)',fontweight='bold')
A.set_title('(a)',loc='left',fontweight='bold')
A.legend(loc='upper right'); A.grid(axis='y',alpha=.3)
for i,l in enumerate(LAB):
    A.text(i-w/2,s1[l]+.06,'%.2f'%s1[l],ha='center',va='bottom',fontsize=8,rotation=90)
    A.text(i+w/2,s2[l]+.06,'%.2f'%s2[l],ha='center',va='bottom',fontsize=8,rotation=90)
A.set_ylim(0,max(s1.max(),s2.max())*1.38)
SP=['Nurse Practitioner','Internal Medicine','Physical Therapist in Private Practice','Family Practice','Physician Assistant',
    'Emergency Medicine','Anesthesiology','Certified Registered Nurse Anesthetist (CRNA)']
SH=['Nurse practitioner','Internal medicine','Physical therapist','Family practice','Physician assistant','Emergency medicine','Anesthesiology','CRNA']
lo=[];hi=[]
for t in SP:
    s=b[b.Rndrng_Prvdr_Type_22==t]; v=s[['v1','v2']].min(1)
    l=s[v<=v.quantile(.25)]; h=s[v>=v.quantile(.75)]
    lo.append(np.corrcoef(l.age1,l.age2)[0,1]); hi.append(np.corrcoef(h.age1,h.age2)[0,1])
B=ax[1]; y=np.arange(len(SP))
B.barh(y-w/2,lo,w,label='Smallest panels (bottom quartile)',color='#c44e52',edgecolor='black',lw=1)
B.barh(y+w/2,hi,w,label='Largest panels (top quartile)',color='#4c72b0',edgecolor='black',lw=1)
B.set_yticks(y); B.set_yticklabels(SH,fontsize=8); B.set_ylim(len(SP)-0.5,-0.5)
B.set_xlabel('Year-over-year correlation, 2021\u20132022',fontweight='bold')
B.set_xlim(0,1.02)
B.set_title('(b)',loc='left',fontweight='bold')
B.legend(loc='upper center', bbox_to_anchor=(0.45,-0.27), ncol=2, frameon=False); B.grid(axis='x',alpha=.3)
plt.tight_layout(); plt.savefig(str(OUT/'fig4.png'),bbox_inches='tight')
print(dict(zip(SH,[round(x,3) for x in lo])),dict(zip(SH,[round(x,3) for x in hi])))
print('saved')
