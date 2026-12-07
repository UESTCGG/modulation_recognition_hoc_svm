# RML2018 调制识别分层 SVM 分类器

## 本分支基线

`13class-training` 的基线是 `dual-domain-v1`。同一个 13 类模型接收每帧 1,024 个原始复 IQ 样点，CPU 推理保留 QAM 幅度门控。RadioML Q15 固定测试为 5,084/5,720，新增多速率数字终验为 1,989/2,112。

- [分支实验与混淆矩阵档案](docs/dual_domain_baseline.html)
- [双域模型 C ABI](docs/RADIOML2018_API_DUAL_DOMAIN.md)
- [正式验收摘要](results/digital_dual_domain/formal/formal_summary.json)与[发布包重放结果](results/digital_dual_domain/release_zip_verification.json)

使用 Python 检查冻结模型，或输入形状为 `(N, 2, 1024)` 的 Float32 NPY 批量推理。

```powershell
python deployment/infer_dual_domain.py --check
python deployment/infer_dual_domain.py --input iq.npy
```

在 Windows x64 的 Python 3.11 环境重建发布包。冻结权重、配置和 DLL 随仓库提供。

```powershell
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r deployment/requirements-dual-domain-build.txt
python deployment/build_package_dual_domain.py
```

完整独立重放需要外部正式 Q15 向量和 RadioML HDF5。命令与原始验收口径见分支档案。

## 原分层 SVM

基于分层 SVM + 多域特征提取的自动调制识别系统，支持 RML2018 23类调制信号识别。

## 特征提取架构

共 **98 维特征**（Root 节点），分为 7 个模块：

| 模块 | 维度 | 说明 |
|------|:----:|------|
| HOC | 24 | 高阶累积量（四阶/六阶/八阶） |
| 星座图 | 42 | 幅度直方图(20)+相位分布(16)+统计量(6) |
| 谱特征 | 10 | PSD 统计量(6)+频谱形状(4) |
| 瞬时特征 | 10 | PAPR+σ_aa+幅度偏度峰度+频率统计+相位统计 |
| 包络特征 | 7 | 包络均值/标准差/方差/PAPR/峰值因子/偏度/峰度 |
| 循环谱 | 1 | 平方包络循环谱最大分量 |
| 轨迹特征 | 4 | 载波强度/谱不对称度/IQ离心率/包络峰度 |

## 双域特征提取器（Analog 子树专用）

Analog 节点和 AM 4类子分类节点使用专门设计的双域+跨域特征（25 维）：

| 域 | 维度 | 包含特征 |
|:---|:----:|:---------|
| 幅度域 | 10 | env_std/var/papr/crest/skew/kurt + sigma_aa + amp_skew/kurt + carrier_strength |
| 相位域 | 10 | ifreq_std/skew/kurt + sigma_dp + phase_mean + spectral_entropy/symmetry/bandwidth + spec_asym + phase_var_ratio |
| 跨域耦合 | 5 | amp_freq_corr + energy_ratio + env_psd_centroid + if_psd_centroid + DDI |

## 分层分类树

```
Root: 模拟 vs 数字（98维 SVM）→ 95.26%
├── Analog: FM vs AM（25维双域 SVM）→ 83.54%
│   ├── FM（叶节点）
│   └── AM 4类子分类（25维 SVM）→ 83.21%
│       ├── AM-SSB-WC
│       ├── AM-SSB-SC
│       ├── AM-DSB-WC
│       └── AM-DSB-SC
└── Digital: 数字调制 18类（94维 SVM）→ 78.32%
    └── OOK/ASK/PSK/APSK/QAM/GMSK/OQPSK
```

## 测试性能（SNR 16-24dB）

| 节点 | 准确率 | F1 |
|:----|:-----:|:--:|
| Root | 95.26% | — |
| Analog (FM vs AM) | 83.54% | 0.82/0.69 (AM/FM) |
| AM 4类 | 83.21% | — |
| Digital 18类 | 78.32% | — |
| **总体** | 73.48% | 0.73 |

## 训练方法

```bash
# 完整训练（SNR≥10, 每类200样本）
python scripts/train_hierarchical_2018.py --snr-min 10 --max-samples 200

# 快速验证（SNR 16-24, 每类100样本）
python scripts/train_hierarchical_2018.py --quick
```

训练完成后会把新版 RML2018 23 类分层模型保存到
`models/hierarchical_2018_model.joblib`。加载模型并预测 IQ 数据：

```python
import numpy as np
from src.classification.radioml2018 import load_radioml2018_classifier
from src.classification.hierarchical import RML2018_UNIQUE_TYPES

classifier = load_radioml2018_classifier("models/hierarchical_2018_model.joblib")
iq = np.load("iq_samples.npy")  # shape: (n_samples, 2, N), I/Q 两通道
prediction_indices = classifier.predict(iq)
prediction_names = [RML2018_UNIQUE_TYPES[i] for i in prediction_indices]
print(prediction_names)
```

使用 `--model-path` 可指定模型输出位置。模型使用的特征配置与训练脚本保持一致。

## 无 Python 环境推理包（Windows/Linux）

部署包提供 Windows DLL 或 Linux `.so` 的 C ABI；目标电脑不需要安装 Python。
新接口直接接收有符号 int16 I/Q 缓冲区，支持单帧或批量输入；默认按
`1/32768` 转换为 float32，输出为 JSON 调制类型列表。调用方不需要创建 `.npy` 文件。
源码文件不会放入交付目录，但编译后的二进制并不能阻止逆向。

在有 Python 3.11、项目依赖和 C 编译器的构建机上，准备
`models/hierarchical_2018_model.joblib` 后执行：

```bash
python -m pip install -r deployment/requirements-build.txt
python deployment/build_package.py
```

需在各目标操作系统上分别构建，不能将 Windows DLL 用于 Linux，或反过来。
Linux 包应在 glibc 不高于目标机器版本的 Linux 构建机上生成。
生成目录为 `dist/radioml2018-snr10-30/`；C ABI 签名、返回码和调用约定见
[`docs/RADIOML2018_API.md`](docs/RADIOML2018_API.md)；交付包简要说明见
`deployment/PACKAGE_README.txt`。交付时保持目录结构完整。

## 特征模块

每个特征模块位于 `src/feature_extraction/` 下，函数签名为：

```python
def extract_xxx_features(X: np.ndarray) -> np.ndarray:
    """X shape: (n_samples, 2, N) or (2, N) for batch support"""
```

所有模块均为纯 NumPy 实现，无第三方深度学习依赖。

## 项目结构

```
├── config/
│   ├── config.yaml                    # 主配置文件
│   └── config_2018_highsnr.yaml       # 高SNR专用配置
├── scripts/
│   ├── train.py                       # 单SVM训练入口（向后兼容）
│   ├── evaluate.py                    # 单SVM评估入口（向后兼容）
│   └── train_hierarchical_2018.py     # 分层SVM训练入口（主入口）
├── src/
│   ├── classification/
│   │   ├── hierarchical.py            # 分层分类器 + 树配置
│   │   ├── radioml2018.py             # 2018 特征模块与模型加载入口
│   │   └── svm_classifier.py          # SVM 封装
│   ├── data_loading/
│   │   └── dataset.py                 # RML2018 数据加载
│   ├── evaluation/
│   │   └── metrics.py                 # 评估指标 + 可视化
│   └── feature_extraction/
│       ├── __init__.py
│       ├── hoc.py                     # 高阶累积量（24维）
│       ├── constellation.py           # 星座图特征（42维）
│       ├── spectral.py                # 谱特征（10维）
│       ├── instantaneous.py           # 瞬时特征（10维）
│       ├── envelope.py                # 包络特征（7维）
│       ├── cyclostationary.py         # 循环谱特征（1维）
│       ├── trajectory.py              # 轨迹连续性特征（4维）
│       └── selectors.py               # 双域特征选择器（25维）
├── data/                              # 数据文件（gitignored）
├── models/                            # 保存的模型（gitignored）
├── results/                           # 训练结果
│   └── hierarchical_2018/             # 分层训练结果
├── tempfile/                          # 临时文件（gitignored）
├── README.md
├── requirements.txt
└── .gitignore
```

## 参考文献

1. Deepsig, "RadioML 2018.01A Dataset", https://www.deepsig.ai/datasets
2. O. A. Dobre et al., "Survey of automatic modulation classification techniques", *IEEE Communications Surveys & Tutorials*, 2007
3. A. Swami and B. M. Sadler, "Hierarchical digital modulation classification using cumulants", *IEEE Trans. Communications*, 2000

## License

MIT
