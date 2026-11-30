"""
Method 2 + 3 消融实验

Method 2 (Angular Occupancy): 2 维 - 内环/外环的角簇数量
Method 3 (Ring-wise Phase): 32 维 - 内环/外环条件相位直方图
Method 2+3 (融合): 34 维

实验: 各方案单独 + 加到 94 维基线
"""

import os,sys,time,warnings
import numpy as np

project_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,project_root)

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.feature_extraction.ringwise_phase import extract_ringwise_phase_features
from src.data_loading.dataset import RadioMLDataset

warnings.filterwarnings('ignore')

DATA_PATH=r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR=os.path.join(project_root,"analysis","ringwise_phase_ablation")
os.makedirs(OUTPUT_DIR,exist_ok=True)

DT=['OOK','4ASK','8ASK','BPSK','QPSK','8PSK','16APSK','32PSK','32APSK','64APSK','128APSK',
    '16QAM','32QAM','64QAM','128QAM','256QAM','GMSK','OQPSK']
FM={'OOK':'ASK','4ASK':'ASK','8ASK':'ASK','BPSK':'PSK','QPSK':'PSK','8PSK':'PSK',
    '16APSK':'APSK','32PSK':'PSK','32APSK':'APSK','64APSK':'APSK','128APSK':'APSK',
    '16QAM':'QAM','32QAM':'QAM','64QAM':'QAM','128QAM':'QAM','256QAM':'QAM','GMSK':'CPM','OQPSK':'CPM'}
FO=['ASK','PSK','APSK','QAM','CPM']
f2i={f:i for i,f in enumerate(FO)}

snr_list=list(range(16,26,2))

print("="*60)
print("  Method 2+3 消融实验")
print("="*60)

# 1. Load
print("\n[1/4] 加载数据...")
ds=RadioMLDataset(data_path=DATA_PATH,modulation_types=DT,snr_filter=snr_list,
    max_samples_per_snr_class=200,test_size=0.2,val_size=0.0,random_state=42)
X_all,y_all,_=ds.load()
y_fam=np.array([f2i[FM[DT[i]]] for i in y_all])
ti,te=train_test_split(np.arange(len(y_all)),test_size=0.2,random_state=42,stratify=y_fam)

# 2. Extract features
print("\n[2/4] 提取特征...")
t0=time.time()
X_base=np.nan_to_num(np.concatenate([
    extract_hoc_features(X_all,normalize=True,include_ratios=True),
    extract_constellation_features(X_all,amplitude_bins=20,phase_bins=16),
    extract_spectral_features(X_all,n_fft=256),
    extract_instantaneous_features(X_all),
    extract_envelope_features(X_all),
    extract_cyclostationary_features(X_all),
],axis=1))

X_m3=extract_ringwise_phase_features(X_all,method='m3')  # 32
X_m2=extract_ringwise_phase_features(X_all,method='m2')  # 2
X_all34=extract_ringwise_phase_features(X_all,method='all')  # 34
print(f"  基线: {X_base.shape[1]}维, M3: {X_m3.shape[1]}维, M2: {X_m2.shape[1]}维, 融合: {X_all34.shape[1]}维")
print(f"  耗时: {time.time()-t0:.1f}s")

# 3. Experiment function
def run_exp(X_feat, label):
    X_tr,X_te=X_feat[ti],X_feat[te]
    sc=StandardScaler()
    X_tr_s=sc.fit_transform(X_tr); X_te_s=sc.transform(X_te)
    clf=SVC(kernel='rbf',C=100,gamma='scale',class_weight='balanced',random_state=42,cache_size=1000)
    clf.fit(X_tr_s,y_fam[ti]); yp=clf.predict(X_te_s)
    
    fam_acc=accuracy_score(y_fam[te],yp)
    ap16=DT.index('16APSK'); ym=y_all[te]; am=ym==ap16; ap=yp[am]
    correct=int(np.sum(ap==f2i['APSK'])); total=int(am.sum())
    return {'name':label,'n_dims':X_feat.shape[1],'family_acc':fam_acc,
            'apsk16_correct_rate':correct/total if total>0 else 0,
            'apsk16_correct':correct,'apsk16_total':total}

# 4. Experiments
print("\n[3/4] 运行实验...")
experiments=[
    ('Baseline (94维)',X_base),
    ('+M3 RingwisePhase(32)',np.concatenate([X_base,X_m3],axis=1)),
    ('+M2 AngularOccupancy(2)',np.concatenate([X_base,X_m2],axis=1)),
    ('+M2+M3 (34)',np.concatenate([X_base,X_all34],axis=1)),
    ('仅M3 RingwisePhase(32)',X_m3),
    ('仅M2 AngularOccupancy(2)',X_m2),
    ('仅M2+M3 (34)',X_all34),
]

results=[]
for name,feat in experiments:
    r=run_exp(feat,name); results.append(r)
    print(f"  [{name:<35s}] 家族={r['family_acc']:.4f}  16APSK→APSK={r['apsk16_correct_rate']:.4f} ({r['apsk16_correct']}/{r['apsk16_total']})")

# 5. Summary
print(f"\n[4/4] 结论:")
print(f"  {'配置':<35s} {'16APSK→APSK':>13s} {'Δ':>7s} {'家族':>8s}")
print("  "+"-"*65)
baseline=results[0]['apsk16_correct_rate']
for r in results:
    delta=r['apsk16_correct_rate']-baseline
    print(f"  {r['name']:<35s} {r['apsk16_correct_rate']:>13.4f} {delta:>+7.4f} {r['family_acc']:>8.4f}")

print(f"\n✅ 完成!")
