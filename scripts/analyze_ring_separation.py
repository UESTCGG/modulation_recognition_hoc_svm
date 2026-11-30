"""Ring separation validation for 16APSK correct vs misclassified."""
import os,sys,time,warnings,json,numpy as np
project_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,project_root)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.data_loading.dataset import RadioMLDataset
warnings.filterwarnings('ignore')
DATA_PATH=r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR=os.path.join(project_root,"analysis","ring_separation_analysis")
os.makedirs(OUTPUT_DIR,exist_ok=True)
DT=['OOK','4ASK','8ASK','BPSK','QPSK','8PSK','16APSK','32PSK','32APSK','64APSK','128APSK',
    '16QAM','32QAM','64QAM','128QAM','256QAM','GMSK','OQPSK']
FM={'OOK':'ASK','4ASK':'ASK','8ASK':'ASK','BPSK':'PSK','QPSK':'PSK','8PSK':'PSK',
    '16APSK':'APSK','32PSK':'PSK','32APSK':'APSK','64APSK':'APSK','128APSK':'APSK',
    '16QAM':'QAM','32QAM':'QAM','64QAM':'QAM','128QAM':'QAM','256QAM':'QAM','GMSK':'CPM','OQPSK':'CPM'}
FO=['ASK','PSK','APSK','QAM','CPM']
f2i={f:i for i,f in enumerate(FO)}
snr_list=list(range(16,26,2))
print("="*60+"\n  16APSK 环结构可见性验证\n"+"="*60)

# 1. Load & classify
print("\n[1/4] 加载数据 & 家族分类...")
ds=RadioMLDataset(data_path=DATA_PATH,modulation_types=DT,snr_filter=snr_list,
    max_samples_per_snr_class=200,test_size=0.2,val_size=0.0,random_state=42)
X_all,y_all,_=ds.load()
y_fam=np.array([f2i[FM[DT[i]]] for i in y_all])
ti,te=train_test_split(np.arange(len(y_all)),test_size=0.2,random_state=42,stratify=y_fam)
feats=[extract_hoc_features(X_all,normalize=True,include_ratios=True),
       extract_constellation_features(X_all,amplitude_bins=20,phase_bins=16),
       extract_spectral_features(X_all,n_fft=256),
       extract_instantaneous_features(X_all),
       extract_envelope_features(X_all),
       extract_cyclostationary_features(X_all)]
Xf=np.nan_to_num(np.concatenate(feats,axis=1))
sc=StandardScaler(); X_tr_s=sc.fit_transform(Xf[ti]); X_te_s=sc.transform(Xf[te])
clf=SVC(kernel='rbf',C=100,gamma='scale',class_weight='balanced',random_state=42,cache_size=1000)
clf.fit(X_tr_s,y_fam[ti]); yp=clf.predict(X_te_s)

# 2. Extract correct/wrong 16APSK IQ
ap16=DT.index('16APSK'); ym=y_all[te]; am=ym==ap16; ap=yp[am]
cm=ap==f2i['APSK']; wm=ap!=f2i['APSK']
Xc=X_all[te][am][cm]; Xw=X_all[te][am][wm]
print(f"  正确 16APSK: {len(Xc)}  误分 16APSK: {len(Xw)}")

# 3. Analyze ring structure
def analyze(Xm):
    res=[]
    for i in range(len(Xm)):
        z=Xm[i,0,:]+1j*Xm[i,1,:]; r=np.abs(z); th=np.angle(z)
        rm=np.max(r); rn=r/rm if rm>1e-12 else r
        o=np.argsort(rn); rs=rn[o]; ts=th[o]
        gs=np.diff(rs); si=np.argmax(gs)+1; mg=gs[si-1]
        ri=rs[:si]; ro=rs[si:]
        im=np.mean(ri) if len(ri)>0 else 0
        om=np.mean(ro) if len(ro)>0 else 1
        istd=np.std(ri) if len(ri)>0 else 0
        ost=np.std(ro) if len(ro)>0 else 0
        r2r1=om/(im+1e-12); rsep=(om-im)/(om+im+1e-12); gr=mg/(istd+ost+1e-12)
        itv=np.var(ts[:si]) if len(ts[:si])>0 else 0
        otv=np.var(ts[si:]) if len(ts[si:])>0 else 0
        res.append({'inner_mean':im,'outer_mean':om,'inner_std':istd,'outer_std':ost,
            'r2_div_r1':r2r1,'ring_sep':rsep,'max_gap':mg,'gap_ratio':gr,
            'inner_count':len(ri),'outer_count':len(ro),
            'inner_theta_var':itv,'outer_theta_var':otv,
            'inner_theta':ts[:si],'outer_theta':ts[si:],
            'r_sorted':rs,'split_idx':si})
    return res

print("\n[2/4] 分析环结构...")
rc=analyze(Xc); rw=analyze(Xw)

# 4. Quantify
print("\n[3/4] 量化对比...")
def mstd(arr): return f"{np.mean(arr):.3f}±{np.std(arr):.3f}"
s={}
for lab,res,n in [('correct',rc,len(rc)),('wrong',rw,len(rw))]:
    r2=[r['r2_div_r1'] for r in res]; sp=[r['ring_sep'] for r in res]
    gap=[r['gap_ratio'] for r in res]; ic=[r['inner_count'] for r in res]
    itv=[r['inner_theta_var'] for r in res]; otv=[r['outer_theta_var'] for r in res]
    s[lab]={'n':str(n),'r2_div_r1':mstd(r2),'ring_sep':mstd(sp),'gap_ratio':mstd(gap),
        'inner_frac':f"{np.mean(ic)/1024*100:.1f}%±{np.std(np.array(ic)/1024*100):.1f}%",
        'inner_theta_var':mstd(itv),'outer_theta_var':mstd(otv)}

print(f"\n  {'Metric':<20s} {'Correct->APSK':<25s} {'Misclass->PSK':<25s}")
print("  "+"-"*70)
for k in ['n','r2_div_r1','ring_sep','gap_ratio','inner_frac','inner_theta_var','outer_theta_var']:
    print(f"  {k:<20s} {str(s['correct'].get(k,'-')):<25s} {str(s['wrong'].get(k,'-')):<25s}")

r2c=np.array([r['r2_div_r1'] for r in rc]); r2w=np.array([r['r2_div_r1'] for r in rw])
from scipy.stats import ttest_ind
tst,pv=ttest_ind(r2c,r2w)
print(f"\n  t-test (r2_div_r1): t={tst:.4f}, p={pv:.6f}")
print(f"  结论: {'显著差异' if pv<0.05 else '无显著差异'}")

# 5. Plot
print("\n[4/4] 绘图...")
# 5a. Radius sorted curves
fig,axes=plt.subplots(2,4,figsize=(16,7))
for j in range(4):
    ax=axes[0,j]; r=rc[j]['r_sorted']; si=rc[j]['split_idx']
    ax.plot(np.arange(len(r)),r,'-',color='#FF9800',lw=0.8)
    ax.axvline(x=si,color='#4CAF50',ls='--',alpha=0.7,label=f'split@{si}')
    ax.set_title(f'Correct #{j+1}',fontsize=10); ax.legend(fontsize=7); ax.grid(alpha=0.2)
    ax=axes[1,j]; r=rw[j]['r_sorted']; si=rw[j]['split_idx']
    ax.plot(np.arange(len(r)),r,'-',color='#F44336',lw=0.8)
    ax.axvline(x=si,color='#4CAF50',ls='--',alpha=0.7,label=f'split@{si}')
    ax.set_title(f'Misclass #{j+1}',fontsize=10); ax.legend(fontsize=7); ax.grid(alpha=0.2)
plt.suptitle('Radius Sorted Curve: Correct (top) vs Misclassified (bottom) 16APSK',fontsize=14,y=1.02)
plt.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR,'01_sorted_radius_curves.png'),dpi=150,bbox_inches='tight'); plt.close(fig)
print("  -> 01_sorted_radius_curves.png")

# 5b. r2/r1 distribution
fig,axes=plt.subplots(1,2,figsize=(12,5))
axes[0].hist([r['r2_div_r1'] for r in rc],bins=20,alpha=0.7,color='#FF9800',label=f'Correct(n={len(rc)})',density=True)
axes[0].hist([r['r2_div_r1'] for r in rw],bins=20,alpha=0.6,color='#F44336',label=f'Misclass(n={len(rw)})',density=True)
axes[0].set_xlabel('r_outer/r_inner'); axes[0].set_ylabel('Density'); axes[0].legend(); axes[0].grid(alpha=0.2)
axes[1].hist([r['ring_sep'] for r in rc],bins=20,alpha=0.7,color='#FF9800',label='Correct',density=True)
axes[1].hist([r['ring_sep'] for r in rw],bins=20,alpha=0.6,color='#F44336',label='Misclass',density=True)
axes[1].set_xlabel('(r2-r1)/(r2+r1)'); axes[1].legend(); axes[1].grid(alpha=0.2)
plt.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR,'02_ring_separation_distribution.png'),dpi=150,bbox_inches='tight'); plt.close(fig)
print("  -> 02_ring_separation_distribution.png")

# 5c. Inner ring size
fig,ax=plt.subplots(figsize=(8,5))
ic_c=np.array([r['inner_count'] for r in rc])
ic_w=np.array([r['inner_count'] for r in rw])
ax.hist(ic_c,bins=15,alpha=0.7,color='#FF9800',label=f'Correct mean={np.mean(ic_c)/1024*100:.0f}%',density=True)
ax.hist(ic_w,bins=15,alpha=0.6,color='#F44336',label=f'Misclass mean={np.mean(ic_w)/1024*100:.0f}%',density=True)
ax.axvline(x=256,color='gray',ls=':',alpha=0.6,label='4/16=25%')
ax.set_xlabel('Inner ring count (of 1024)'); ax.legend(); ax.grid(alpha=0.2)
fig.savefig(os.path.join(OUTPUT_DIR,'03_inner_ring_size_dist.png'),dpi=150,bbox_inches='tight'); plt.close(fig)
print("  -> 03_inner_ring_size_dist.png")

# 5d. Inner/outer angle polar hist (first sample)
fig,axes=plt.subplots(2,2,figsize=(10,10),subplot_kw={'projection':'polar'})
for row,(res,label,color) in enumerate([(rc,'Correct->APSK','#FF9800'),(rw,'Misclass->PSK','#F44336')]):
    axes[row,0].hist(res[0]['inner_theta'],bins=16,range=(-np.pi,np.pi),alpha=0.7,color=color,density=True)
    axes[row,0].set_title(f'{label}: Inner Ring',fontsize=11); axes[row,0].set_theta_zero_location('E'); axes[row,0].set_theta_direction(-1)
    axes[row,1].hist(res[0]['outer_theta'],bins=16,range=(-np.pi,np.pi),alpha=0.7,color=color,density=True)
    axes[row,1].set_title(f'{label}: Outer Ring',fontsize=11); axes[row,1].set_theta_zero_location('E'); axes[row,1].set_theta_direction(-1)
plt.tight_layout(); fig.savefig(os.path.join(OUTPUT_DIR,'04_angle_polar_dist.png'),dpi=150,bbox_inches='tight'); plt.close(fig)
print("  -> 04_angle_polar_dist.png")

# Save stats
with open(os.path.join(OUTPUT_DIR,'ring_separation_stats.json'),'w') as f:
    json.dump({'n_correct':len(rc),'n_wrong':len(rw),'correct':{k:str(v) for k,v in s['correct'].items()},
        'wrong':{k:str(v) for k,v in s['wrong'].items()},'ttest':{'t':float(tst),'p':float(pv)}},f,indent=2)

print(f"\n{'='*70}")
print(f"  结论: r2/r1 Correct={s['correct']['r2_div_r1']} vs Wrong={s['wrong']['r2_div_r1']}")
print(f"  RingSep Correct={s['correct']['ring_sep']} vs Wrong={s['wrong']['ring_sep']}")
print(f"  Inner%% Correct={s['correct']['inner_frac']} vs Wrong={s['wrong']['inner_frac']}")
print(f"  t-test p={pv:.6f}")
if pv<0.05:
    print(f"  -> 环结构有显著差异（信号质量影响误分）")
else:
    print(f"  -> 环结构无显著差异（现有特征未充分利用几何结构）")
print(f"{'='*70}")
