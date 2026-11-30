"""
16APSK vs PSK 三种核心可视化

1. IQ Hexbin 密度图 — 直接看星座几何结构
2. Radius Histogram 叠加 — 双环 vs 单环的幅度分布差异
3. 16APSK 真实星座散点图 (30dB) — 物理解释图
"""

import os, sys, time, warnings
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from src.data_loading.dataset import RadioMLDataset

warnings.filterwarnings('ignore')

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR = os.path.join(project_root, "analysis", "apsk_psk_visualizations")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DIGITAL_TYPES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16APSK', '32PSK',
    '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM', '128QAM',
    '256QAM', 'GMSK', 'OQPSK',
]

# 关注的调制 + 一个高 SNR 跑
TYPES_OF_INTEREST = ['16APSK', 'BPSK', 'QPSK', '8PSK', '32PSK']
COLORS = {'16APSK': '#FF6F00', 'BPSK': '#1E88E5', 'QPSK': '#43A047',
          '8PSK': '#8E24AA', '32PSK': '#E53935'}

print("=" * 60)
print("  16APSK vs PSK — 三种核心可视化")
print("=" * 60)

# ── 加载数据：高 SNR ──
high_snr = list(range(24, 32, 2))  # 24-30dB
mid_high_snr = list(range(16, 32, 2))  # 16-30dB（散点图用）

print(f"\n[1/5] 加载数据...")

dataset = RadioMLDataset(
    data_path=DATA_PATH,
    modulation_types=DIGITAL_TYPES,
    snr_filter=high_snr,
    max_samples_per_snr_class=200,
    test_size=0.0, val_size=0.0,
    random_state=42,
)
X_all, y_all, _ = dataset.load()
print(f"  高SNR数据({high_snr}): {X_all.shape[0]} 样本")

# 也载入 30dB 单独（散射图用）
dataset30 = RadioMLDataset(
    data_path=DATA_PATH,
    modulation_types=DIGITAL_TYPES,
    snr_filter=[30],
    max_samples_per_snr_class=100,
    test_size=0.0, val_size=0.0,
    random_state=42,
)
X_30, y_30, _ = dataset30.load()
print(f"  30dB 数据: {X_30.shape[0]} 样本")

# ── 提取各类型 IQ 数据 ──
def get_iq_data(X, y, type_name):
    idx = DIGITAL_TYPES.index(type_name)
    mask = y == idx
    return X[mask]

iq_data = {}
for t in TYPES_OF_INTEREST:
    iq_data[t] = get_iq_data(X_all, y_all, t)

# 30dB 数据
iq_30 = {}
for t in TYPES_OF_INTEREST:
    iq_30[t] = get_iq_data(X_30, y_30, t)


# ═══════════════════════════════════════════════════════════
# 图1: IQ Hexbin 密度图
# ═══════════════════════════════════════════════════════════
print(f"\n[2/5] 图1: IQ Hexbin 密度图...")

fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))

for i, mod in enumerate(TYPES_OF_INTEREST):
    ax = axes[i]
    X_mod = iq_data[mod]  # (n, 2, 1024)

    # 展平所有 IQ 点
    I = X_mod[:, 0, :].reshape(-1)
    Q = X_mod[:, 1, :].reshape(-1)

    # Hexbin
    hb = ax.hexbin(I, Q, gridsize=60, cmap='hot', bins='log',
                   mincnt=1, alpha=0.85)
    ax.set_title(f'{mod}', fontsize=13)
    ax.set_aspect('equal')
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.grid(True, alpha=0.2, linestyle='--')

    if i == 0:
        ax.set_xlabel('I', fontsize=11)
        ax.set_ylabel('Q', fontsize=11)

plt.suptitle(f'IQ Constellation Density Map (SNR {high_snr[0]}-{high_snr[-1]}dB)',
             fontsize=14, y=1.02)
plt.tight_layout()

hexbin_path = os.path.join(OUTPUT_DIR, '01_iq_hexbin_density.png')
fig.savefig(hexbin_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {hexbin_path}")


# ═══════════════════════════════════════════════════════════
# 图2: Radius Histogram 叠加
# ═══════════════════════════════════════════════════════════
print(f"\n[3/5] 图2: Radius Histogram 叠加...")

fig, ax = plt.subplots(figsize=(10, 6))

# 取前 200 样本（太多的话直方图会太密）
N_SAMPLES = 100

for mod in TYPES_OF_INTEREST:
    X_mod = iq_data[mod][:N_SAMPLES]
    amplitude = np.abs(X_mod[:, 0, :] + 1j * X_mod[:, 1, :])
    # 归一化
    amp_max = np.max(amplitude, axis=-1, keepdims=True)
    amp_max = np.where(amp_max < 1e-12, 1.0, amp_max)
    amplitude = amplitude / amp_max
    all_amps = amplitude.reshape(-1)

    ax.hist(all_amps, bins=40, alpha=0.35,
            color=COLORS[mod], label=f'{mod} (n={N_SAMPLES})',
            density=True, histtype='stepfilled',
            linewidth=1.5)

ax.set_xlabel('Normalized Amplitude (Radius)', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.set_title(f'Amplitude Histogram: 16APSK vs PSK (SNR {high_snr[0]}-{high_snr[-1]}dB, {N_SAMPLES} samples each)',
             fontsize=13)
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3, linestyle='--')

radius_path = os.path.join(OUTPUT_DIR, '02_radius_histogram_overlay.png')
fig.savefig(radius_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {radius_path}")


# ═══════════════════════════════════════════════════════════
# 图3: 16APSK 真实星座散点图 (30dB)
# ═══════════════════════════════════════════════════════════
print(f"\n[4/5] 图3: 16APSK 星座散点图 (30dB)...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 取少量样本避免太密
N_SCATTER = 5  # 5 个突发信号

# --- 16APSK ---
X_apsk30 = iq_30['16APSK'][:N_SCATTER]
for j in range(N_SCATTER):
    I = X_apsk30[j, 0, :]
    Q = X_apsk30[j, 1, :]
    axes[0].scatter(I, Q, s=2, alpha=0.6, c=COLORS['16APSK'])

axes[0].set_title('16APSK (30dB)', fontsize=14)
axes[0].set_aspect('equal')
axes[0].set_xlim(-1.5, 1.5)
axes[0].set_ylim(-1.5, 1.5)
axes[0].set_xlabel('I', fontsize=12)
axes[0].set_ylabel('Q', fontsize=12)
axes[0].grid(True, alpha=0.3, linestyle='--')

# 标注内环（4点）和外环（12点）区域
circle_inner = plt.Circle((0, 0), 0.35, fill=False, color='white',
                          linestyle='--', linewidth=1.5, alpha=0.7)
circle_outer = plt.Circle((0, 0), 0.9, fill=False, color='white',
                          linestyle=':', linewidth=1.5, alpha=0.7)
axes[0].add_patch(circle_inner)
axes[0].add_patch(circle_outer)
axes[0].text(0.35, 0.0, 'Inner\nRing (4)', fontsize=9, color='white',
             ha='left', alpha=0.8)
axes[0].text(0.9, 0.0, 'Outer\nRing (12)', fontsize=9, color='white',
             ha='left', alpha=0.8)

# --- BPSK 对比 ---
X_bpsk30 = iq_30['BPSK'][:N_SCATTER]
for j in range(N_SCATTER):
    I = X_bpsk30[j, 0, :]
    Q = X_bpsk30[j, 1, :]
    axes[1].scatter(I, Q, s=2, alpha=0.6, c=COLORS['BPSK'])

axes[1].set_title('BPSK (30dB)', fontsize=14)
axes[1].set_aspect('equal')
axes[1].set_xlim(-1.5, 1.5)
axes[1].set_ylim(-1.5, 1.5)
axes[1].set_xlabel('I', fontsize=12)
axes[1].set_ylabel('Q', fontsize=12)
axes[1].grid(True, alpha=0.3, linestyle='--')

# BPSK 单环标注
circle_bpsk = plt.Circle((0, 0), 0.95, fill=False, color='white',
                          linestyle='--', linewidth=1.5, alpha=0.7)
axes[1].add_patch(circle_bpsk)
axes[1].text(0.95, 0.0, 'Single Ring', fontsize=9, color='white',
             ha='left', alpha=0.8)

plt.suptitle('16APSK vs PSK: Real Constellation at 30dB (5 bursts overlaid)',
             fontsize=14, y=1.02)
plt.tight_layout()

scatter_path = os.path.join(OUTPUT_DIR, '03_constellation_scatter_30dB.png')
fig.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {scatter_path}")


# ═══════════════════════════════════════════════════════════
# Bonus: 16APSK 各 SNR 对比（散点图，看双环随 SNR 退化）
# ═══════════════════════════════════════════════════════════
print(f"\n[5/5] Bonus: 16APSK 星座随 SNR 退化...")

snr_show = [0, 8, 16, 24, 30]
fig, axes = plt.subplots(1, len(snr_show), figsize=(18, 3.5))

for i, snr in enumerate(snr_show):
    ds = RadioMLDataset(
        data_path=DATA_PATH,
        modulation_types=DIGITAL_TYPES,
        snr_filter=[snr],
        max_samples_per_snr_class=50,
        test_size=0.0, val_size=0.0,
        random_state=42,
    )
    X_snr, y_snr, _ = ds.load()
    X_mod = get_iq_data(X_snr, y_snr, '16APSK')[:3]  # 3 bursts

    ax = axes[i]
    for j in range(min(3, len(X_mod))):
        I = X_mod[j, 0, :]
        Q = X_mod[j, 1, :]
        ax.scatter(I, Q, s=2, alpha=0.5, c=COLORS['16APSK'])

    ax.set_title(f'SNR={snr}dB', fontsize=12)
    ax.set_aspect('equal')
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.grid(True, alpha=0.2, linestyle='--')
    if i == 0:
        ax.set_xlabel('I', fontsize=11)
        ax.set_ylabel('Q', fontsize=11)

plt.suptitle('16APSK Constellation Degradation vs SNR', fontsize=14, y=1.05)
plt.tight_layout()

degrade_path = os.path.join(OUTPUT_DIR, '04_16apsk_snr_degradation.png')
fig.savefig(degrade_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {degrade_path}")


print(f"\n✅ 完成! 结果保存在: {OUTPUT_DIR}")
print(f"\n  文件列表:")
for f in os.listdir(OUTPUT_DIR):
    fpath = os.path.join(OUTPUT_DIR, f)
    size = os.path.getsize(fpath)
    print(f"    {f:<40s} {size//1024:>4d} KB")
