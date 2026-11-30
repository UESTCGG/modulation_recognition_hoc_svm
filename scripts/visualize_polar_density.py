"""
Polar Density Map: 二维极坐标热力图 (Amplitude × Phase)

将 20-bin Amplitude × 16-bin Phase 画成极坐标密度热力图，
直观对比 16APSK 与 PSK 在联合分布上的差异。
"""

import os, sys, time, warnings
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm

from src.data_loading.dataset import RadioMLDataset

warnings.filterwarnings('ignore')

DATA_PATH = r"E:\datasets\GOLD_XYZ_OSC.0001_1024.hdf5"
OUTPUT_DIR = os.path.join(project_root, "analysis", "polar_density_map")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DIGITAL_TYPES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16APSK', '32PSK',
    '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM', '128QAM',
    '256QAM', 'GMSK', 'OQPSK',
]

# 关注的调制类型
TARGET_TYPES = ['16APSK', 'BPSK', 'QPSK', '8PSK', '32PSK']
N_AMP_BINS = 20
N_PHASE_BINS = 16

print("=" * 60)
print("  Polar Density Map — 二维极坐标热力图")
print("=" * 60)

# ── 加载数据（只加载高 SNR 16-24dB） ──
snr_list = list(range(16, 26, 2))
print(f"\n[1/3] 加载数据 (SNR={snr_list})...")

dataset = RadioMLDataset(
    data_path=DATA_PATH,
    modulation_types=DIGITAL_TYPES,
    snr_filter=snr_list,
    max_samples_per_snr_class=500,
    test_size=0.0,
    val_size=0.0,
    random_state=42,
)
X_all, y_all, _ = dataset.load()
print(f"  总样本: {X_all.shape[0]}")

# ── 构造极坐标二维直方图 ──
def compute_polar_hist(X, n_amp_bins=20, n_phase_bins=16):
    """
    计算一批信号的极坐标二维直方图。

    返回: (n_amp_bins, n_phase_bins) 归一化密度矩阵
    """
    # 复数信号
    z = X[:, 0, :] + 1j * X[:, 1, :]

    # 幅度 & 相位差分（同特征提取一致）
    amplitude = np.abs(z)
    delta_phase = np.angle(z[:, 1:] * np.conj(z[:, :-1]))

    # 幅度归一化
    amp_max = np.max(amplitude, axis=-1, keepdims=True)
    amp_max = np.where(amp_max < 1e-12, 1.0, amp_max)
    amplitude = amplitude / amp_max

    # 幅度和ΔPhase长度对齐（ΔPhase少一个点）
    B, N = amplitude.shape
    amp_aligned = amplitude[:, :-1]  # 去掉第一个点，与 ΔPhase 对齐
    amp_flat = amp_aligned.reshape(-1)
    phase_flat = delta_phase.reshape(-1)

    # 2D 直方图
    hist, _, _ = np.histogram2d(
        amp_flat, phase_flat,
        bins=[n_amp_bins, n_phase_bins],
        range=[[0.0, 1.0], [-np.pi, np.pi]],
        density=True,
    )
    return hist.T  # (n_phase, n_amp) — 转置使行=角度列=半径


print(f"\n[2/3] 计算极坐标直方图...")
t0 = time.time()

density_maps = {}

for mod_name in TARGET_TYPES:
    mod_idx = DIGITAL_TYPES.index(mod_name)
    mask = y_all == mod_idx
    X_mod = X_all[mask]
    print(f"  {mod_name:>6s}: {X_mod.shape[0]} 个样本")

    # 按 SNR 分组，各 SNR 内采样 200 个样本以免不平衡
    hist_sum = np.zeros((N_PHASE_BINS, N_AMP_BINS))
    for snr in snr_list:
        # 取该 SNR 的样本（按顺序前 200 个）
        snr_mask = mask.copy()
        # 实际数据已按 SNR 排序，直接从 y 匹配
        snr_samples = X_mod[:200]
        if len(snr_samples) > 0:
            h = compute_polar_hist(snr_samples[:200])
            hist_sum += h
    # 平均
    density_maps[mod_name] = hist_sum / len(snr_list)

print(f"  耗时: {time.time()-t0:.1f}s")

# ── 绘图 ──
print(f"\n[3/3] 绘图...")

# 设置极坐标参数
amp_edges = np.linspace(0.0, 1.0, N_AMP_BINS + 1)
phase_edges = np.linspace(-np.pi, np.pi, N_PHASE_BINS + 1)
theta = (phase_edges[:-1] + phase_edges[1:]) / 2  # 角度中心
radii = (amp_edges[:-1] + amp_edges[1:]) / 2        # 半径中心
Theta, Radii = np.meshgrid(theta, radii)

# 颜色映射范围统一
vmin = 0
vmax = max(h.max() for h in density_maps.values())

# ---- 图1: 各类型独立极坐标热力图 ----
n_types = len(TARGET_TYPES)
fig, axes = plt.subplots(1, n_types, figsize=(5 * n_types, 5),
                         subplot_kw={'projection': 'polar'})

for i, mod_name in enumerate(TARGET_TYPES):
    ax = axes[i] if n_types > 1 else axes
    hist = density_maps[mod_name]  # (n_phase, n_amp)
    hist_T = hist.T  # (n_amp, n_phase) → pcolormesh 需要

    c = ax.pcolormesh(Theta, Radii, hist_T,
                       cmap='hot', shading='auto',
                       vmin=vmin, vmax=vmax)
    ax.set_title(mod_name, fontsize=13, pad=20)
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(-1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 极坐标刻度
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], fontsize=8)
    ax.set_thetagrids([0, 90, 180, 270], labels=['0°', '90°', '180°', '270°'], fontsize=8)

plt.suptitle('Polar Density Map (Amplitude × ΔPhase), SNR 16-24dB',
             fontsize=14, y=1.05)
plt.tight_layout()

indiv_path = os.path.join(OUTPUT_DIR, 'polar_density_individual.png')
fig.savefig(indiv_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {indiv_path}")

# ---- 图2: 16APSK vs PSK 差异图 ----
# 将 4 种 PSK 合为一个 PSK 平均密度
psk_names = ['BPSK', 'QPSK', '8PSK', '32PSK']
psk_avg = np.mean([density_maps[n] for n in psk_names], axis=0)

fig, axes = plt.subplots(1, 3, figsize=(15, 5),
                         subplot_kw={'projection': 'polar'})

# 16APSK
ax = axes[0]
c = ax.pcolormesh(Theta, Radii, density_maps['16APSK'].T,
                   cmap='hot', shading='auto', vmin=vmin, vmax=vmax)
ax.set_title('16APSK', fontsize=13, pad=20)
ax.set_theta_zero_location('E')
ax.set_theta_direction(-1)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_ylim(0, 1.0)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], fontsize=8)
ax.set_thetagrids([0, 90, 180, 270], labels=['0°', '90°', '180°', '270°'], fontsize=8)
fig.colorbar(c, ax=ax, shrink=0.6)

# PSK 平均
ax = axes[1]
c = ax.pcolormesh(Theta, Radii, psk_avg.T,
                   cmap='hot', shading='auto', vmin=vmin, vmax=vmax)
ax.set_title('PSK (avg of B/Q/8/32)', fontsize=13, pad=20)
ax.set_theta_zero_location('E')
ax.set_theta_direction(-1)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_ylim(0, 1.0)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], fontsize=8)
ax.set_thetagrids([0, 90, 180, 270], labels=['0°', '90°', '180°', '270°'], fontsize=8)
fig.colorbar(c, ax=ax, shrink=0.6)

# 差异图: 16APSK - PSK_avg
ax = axes[2]
diff = density_maps['16APSK'] - psk_avg
diff_max = max(abs(diff.min()), abs(diff.max()))
c = ax.pcolormesh(Theta, Radii, diff.T,
                   cmap='RdBu_r', shading='auto',
                   vmin=-diff_max, vmax=diff_max)
ax.set_title('16APSK − PSK (Difference)', fontsize=13, pad=20)
ax.set_theta_zero_location('E')
ax.set_theta_direction(-1)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_ylim(0, 1.0)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], fontsize=8)
ax.set_thetagrids([0, 90, 180, 270], labels=['0°', '90°', '180°', '270°'], fontsize=8)
fig.colorbar(c, ax=ax, shrink=0.6)

plt.suptitle('16APSK vs PSK: Polar Density Map Comparison (SNR 16-24dB)',
             fontsize=14, y=1.05)
plt.tight_layout()

diff_path = os.path.join(OUTPUT_DIR, 'polar_density_comparison.png')
fig.savefig(diff_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {diff_path}")

# ---- 图3: 各 PSK 类型独立图 + 16APSK 参考 ----
fig, axes = plt.subplots(1, 5, figsize=(25, 5),
                         subplot_kw={'projection': 'polar'})
all_types = ['16APSK'] + psk_names
for i, mod_name in enumerate(all_types):
    ax = axes[i]
    c = ax.pcolormesh(Theta, Radii, density_maps[mod_name].T,
                       cmap='hot', shading='auto', vmin=vmin, vmax=vmax)
    ax.set_title(mod_name, fontsize=13, pad=20)
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(-1)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], fontsize=8)
    ax.set_thetagrids([0, 90, 180, 270], labels=['0°', '90°', '180°', '270°'], fontsize=8)
    fig.colorbar(c, ax=ax, shrink=0.6)

plt.tight_layout()
all_path = os.path.join(OUTPUT_DIR, 'polar_density_all.png')
fig.savefig(all_path, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  -> {all_path}")

print(f"\n✅ 完成! 结果保存在: {OUTPUT_DIR}")
