"""
PSK 节点 46 维精简版 + 5类 16APSK 完整验证
"""
import os,sys,warnings
import numpy as np
project_root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,project_root)
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split as TTS
from sklearn.metrics import accuracy_score,confusion_matrix
from src.feature_extraction.psk_c80_features import extract_psk_c80_features
from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.data_loading.dataset import RadioMLDataset
warnings.filterwarnings('ignore')
DATA_PATH=r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
DT=['OOK','4ASK','8ASK','BPSK','QPSK','8PSK','16APSK','32PSK','32APSK','64APSK','128APSK',
    '16QAM','32QAM','64QAM','128QAM','256QAM','GMSK','OQPSK']
FM={'OOK':'ASK','4ASK':'ASK','8ASK':'ASK','BPSK':'PSK','QPSK':'PSK','8PSK':'PSK',
    '16APSK':'APSK','32PSK':'PSK','32APSK':'APSK','64APSK':'APSK','128APSK':'APSK',
    '16QAM':'QAM','32QAM':'QAM','64QAM':'QAM','128QAM':'QAM','256QAM':'QAM','GMSK':'CPM','OQPSK':'CPM'}
FO=['ASK','PSK','APSK','QAM','CPM']; f2i={f:i for i,f in enumerate(FO)}
ap16=DT.index('16APSK'); psk_clss=[DT.index(t) for t in ['BPSK','QPSK','8PSK','32PSK']]
valid_5=psk_clss+[ap16]
snr_list=list(range(16,26,2))
# 负贡献特征（PI < 0）
REMOVE_FEATS=[7,21,28,37]
KEEP_FEATS=[i for i in range(50) if i not in REMOVE_FEATS]

print("="*60+"\n  PSK 节点 46维精简版 完整验证\n"+"="*60)

# 1. Load + 94-dim family
print("\n[1/5] 加载 & 家族分类...")
ds=RadioMLDataset(data_path=DATA_PATH,modulation_types=DT,snr_filter=snr_list,
    max_samples_per_snr_class=500,test_size=0.0,val_size=0.0,random_state=42)
X_all,y_all,_=ds.load()
X94=np.nan_to_num(np.concatenate([
    extract_hoc_features(X_all,normalize=True,include_ratios=True),
    extract_constellation_features(X_all,amplitude_bins=20,phase_bins=16),
    extract_spectral_features(X_all,n_fft=256),
    extract_instantaneous_features(X_all),
    extract_envelope_features(X_all),
    extract_cyclostationary_features(X_all),
],axis=1))
y_fam=np.array([f2i[FM[DT[i]]] for i in y_all])
fi,ft=TTS(np.arange(len(y_all)),test_size=0.2,random_state=42,stratify=y_fam)
sc=StandardScaler()
clf=SVC(kernel='rbf',C=100,gamma='scale',class_weight='balanced',random_state=42,cache_size=1000)
clf.fit(sc.fit_transform(X94[fi]),y_fam[fi])
yp_fam=clf.predict(sc.transform(X94[ft]))
fam_acc=accuracy_score(y_fam[ft],yp_fam)
print(f"  家族准确率: {fam_acc:.4f}")

# 2. 路由到 PSK
print("\n[2/5] 提取流入 PSK 节点的数据...")
rout=yp_fam==f2i['PSK']
X_r=X_all[ft][rout]; y_r=y_all[ft][rout]
mask_v=np.isin(y_r,valid_5)
n_real=int(np.sum(np.isin(y_r,psk_clss)))
n_16=int(np.sum(y_r==ap16))
print(f"  总流入: {len(y_r)} (真PSK={n_real}, 16APSK误入={n_16})")

# 3. 提取特征
print("\n[3/5] 提取 46维 特征...")
X_c80=extract_psk_c80_features(X_r)
X_46=X_c80[mask_v][:,KEEP_FEATS]
y_psk=y_r[mask_v]
print(f"  特征: {X_46.shape[1]}维")

# 4. 训练 5 类
print("\n[4/5] 训练 5 类 PSK 节点...")
pi_v,pt_v=TTS(np.arange(len(y_psk)),test_size=0.3,random_state=42,stratify=y_psk)
sc=StandardScaler()
clf5=SVC(kernel='rbf',C=100,gamma='scale',class_weight='balanced',random_state=42,cache_size=500)
clf5.fit(sc.fit_transform(X_46[pi_v]),y_psk[pi_v])
X_te=sc.transform(X_46[pt_v])
yp5=clf5.predict(X_te)

# 评估
acc=accuracy_score(y_psk[pt_v],yp5)
ap_m=y_psk[pt_v]==ap16
ap_rec=np.mean(yp5[ap_m]==ap16) if ap_m.sum()>0 else 0
ap_correct=int(np.sum(yp5[ap_m]==ap16))
ap_total=int(ap_m.sum())
psk_m=np.isin(y_psk[pt_v],psk_clss)
psk_acc=np.mean(yp5[psk_m]==y_psk[pt_v][psk_m])

print(f"  准确率: {acc:.4f}")
print(f"  16APSK 召回: {ap_correct}/{ap_total} = {ap_rec:.2%}")
print(f"  真实 PSK 准确率: {psk_acc:.4f}")

# 混淆矩阵
cm=confusion_matrix(y_psk[pt_v],yp5)
labels=['BPSK','QPSK','8PSK','32PSK','16APSK']
li=[DT.index(l) for l in labels]
print(f"\n  混淆矩阵 (46维, 5类, test):")
print(f"    {'':>10s} {'BPSK':>6s} {'QPSK':>6s} {'8PSK':>6s} {'32PSK':>6s} {'16APSK':>8s}")
for i,t in enumerate(labels):
    print(f"    {t:>10s}{''.join(f'{cm[i][j]:>6d}' for j in range(5))}")

# 5. 对比 50维
print(f"\n[5/5] 对比 50维 vs 46维...")
X_50=X_c80[mask_v]
pi_v50,pt_v50=TTS(np.arange(len(y_psk)),test_size=0.3,random_state=42,stratify=y_psk)
sc50=StandardScaler()
clf50=SVC(kernel='rbf',C=100,gamma='scale',class_weight='balanced',random_state=42,cache_size=500)
clf50.fit(sc50.fit_transform(X_50[pi_v50]),y_psk[pi_v50])
yp50=clf50.predict(sc50.transform(X_50[pt_v50]))
ap_m50=y_psk[pt_v50]==ap16
ap_rec50=np.mean(yp50[ap_m50]==ap16) if ap_m50.sum()>0 else 0

print(f"  50维: 16APSK召回={ap_rec50:.2%}")
print(f"  46维: 16APSK召回={ap_rec:.2%}  (已移除4个负贡献特征)")
print(f"  46维 PSK准确率={psk_acc:.4f}")

# 整体提升
total_16apsk_test=int((y_all[ft]==ap16).sum())
print(f"\n{'='*70}")
print(f"  PSK 节点 46维 5类方案落地验证:")
print(f"  测试集总 16APSK: {total_16apsk_test} 个")
print(f"  误流入 PSK 节点: {n_16} 个")
print(f"  被 46维 5类纠正: {ap_correct} 个")
if ap_total>0:
    overall_recall_improvement = ap_correct/total_16apsk_test
    original_recall = 0.5816
    new_recall = original_recall + overall_recall_improvement
    print(f"  整体召回提升: +{overall_recall_improvement:.2%}")
    print(f"  预计网络整体 16APSK 召回: {new_recall:.2%}")
print(f"(46维 = 50维 - 4个负贡献特征: idx {REMOVE_FEATS})")
print(f"{'='*70}")
