RadioML 2018 13 类双域混合树推理包（dual-domain-hybrid，Windows x64）

本包含一个本地 C ABI 动态库和一个 CPU 推理 worker。目标电脑不需要安装
Python、CUDA 或 PyTorch。整个包按解压后的目录结构使用，不要单独移动
radioml2018_api.dll。

输入
----
调用 radioml2018_predict_i16，传入有符号 int16 的 I、Q 数组。调用方不需要
创建输入文件。每个数组包含 batch_count * samples_per_frame 个值，按帧优先
（batch-major）连续存放。

本模型固定使用每帧 1024 点 I 和 1024 点 Q。默认转换比例为 Q15：

    float32_value = int16_value * (1.0 / 32768.0)

radioml2018_predict_i16_scaled 接受任意正的有限缩放比例。模型内部对每帧
做复 RMS 归一化，整窗幅度的恒定缩放不改变判决；本包冒烟已实测 ×2 与 ×0.5
两档与默认 Q15 的预测完全一致。int16 数据请按原始信号满量程量化，不要
削顶；过度衰减会降低有效信噪比。

前端为 raw：只使用当前 1024 点 IQ 窗本身，不读取采样率、符号率、SNR、
标签、源域 ID、文件名或录波上下文；不存在第二套模型或按域切换逻辑——
RadioML 域与多速率域共用同一个冻结分层 IQ 网络。QAM 叶子保留冻结的星座
幅度门控；其余数字叶子由多速率 IQ 网络判决。超过 1024 点的输入请由调用方
自行切窗；本包不提供自动分帧。

输出
----
radioml2018_predict_i16 写出 UTF-8 JSON，例如：

    {"modulations":["QPSK","16QAM"]}

modulations 的顺序与输入帧顺序一致。固定 13 类及类别索引为：

    0  4ASK
    1  8ASK
    2  BPSK
    3  QPSK
    4  8PSK
    5  16QAM
    6  32QAM
    7  64QAM
    8  128QAM
    9  AM-DSB-WC
    10 FM
    11 GMSK
    12 OQPSK

C ABI
-----
Windows: radioml2018_api.dll

C 头文件位于 include/radioml2018_api.h。

    int radioml2018_predict_i16(const int16_t *i_values,
                                const int16_t *q_values,
                                size_t batch_count,
                                size_t samples_per_frame,
                                char *output_json,
                                size_t output_capacity);
    int radioml2018_predict_i16_scaled(const int16_t *i_values,
                                       const int16_t *q_values,
                                       size_t batch_count,
                                       size_t samples_per_frame,
                                       float input_scale,
                                       char *output_json,
                                       size_t output_capacity);
    int radioml2018_convert_i16_to_float(const int16_t *input,
                                         float *output,
                                         size_t sample_count,
                                         float input_scale);
    const char *radioml2018_last_error(void);
    const char *radioml2018_api_version(void);

RADIOML2018_INT16_DEFAULT_SCALE 定义为 (1.0f / 32768.0f)。
旧的 radioml2018_predict_npy 路径接口继续保留。

返回码：
    0  成功
    1  参数无效
    2  推理或运行时失败
    3  输出缓冲区不足

请为 output_json 提供足够大的缓冲区。失败时调用 radioml2018_last_error
获取诊断信息。动态库每次调用会启动包内 worker 进程，并在内部创建和删除
临时输入文件。推理在 worker 中按 CPU 执行，CUDA 被显式禁用。

包目录
------
    radioml2018-13class-dual-domain-hybrid/
    ├── radioml2018_api.dll
    ├── include/
    │   └── radioml2018_api.h
    ├── worker/
    │   ├── radioml2018_infer.exe
    │   └── _internal/                  # 内置 Python 运行时与 CPU 依赖
    ├── models/
    │   └── digital_dual_domain/
    │       ├── digital_dual_domain_final.pt
    │       ├── digital80_candidate_config.json
    │       ├── qam_gate_config.json
    │       └── model_manifest.json
    ├── RADIOML2018_API.md
    └── PACKAGE_README.txt

worker 从自身所在位置解析包内相对模型目录，不依赖当前工作目录。请保持
上述目录结构与文件名不变。

适用范围与双域成绩
------------------
本包是同一 13 类分层 IQ 网络在 RadioML 2018 与多速率合成两个域上联合
训练并通过独立预登记验收后的发布形态。冻结正式验收（见下节哈希）五项
门槛全部达标，门槛为 RadioML 三个口径准确率不低于 80%、两个多速率
数字口径严格高于 80%：

    RadioML 2018.01A（SNR 10–30 dB，13 类，1024 点窗）：
    - test Q15：5084/5720 = 88.88%；
    - val float：2557/2860 = 89.41%；
    - val Q15（0.9 峰值衰减量化）：2557/2860 = 89.41%，与 float 口径一致。

    多速率合成域（11 个数字类；终验条件 0.18 与 0.07 cycles/sample，
    SNR 12/18/24 dB；训练覆盖归一化符号率约 0.058–0.425 cycles/sample）：
    - 全新录制（新种子、未留出）：1989/2112 = 94.18%
      （0.18 条件 1019/1056 = 96.50%，0.07 条件 970/1056 = 91.86%）；
    - 历史终验向量重放：1971/2112 = 93.32%；
    - AM-DSB-WC / FM 对照 192 窗：192 正确，准确率 100%，
      两个域数字误触发均为 0。

test Q15 分类准确率：4ASK 98.86%，8ASK 98.86%，BPSK 100%，QPSK 100%，
8PSK 99.77%，16QAM 65.91%，32QAM 97.05%，64QAM 60.23%，128QAM 34.77%，
AM-DSB-WC 100%，FM 100%，GMSK 100%，OQPSK 100%。高阶 QAM 在低 SNR 段
明显退化，是两域共同的弱项；逐类明细见验收证据。

本包不提供置信度、SNR 估计或“未知类别”判定，只返回模型预测的调制
类型。训练数据范围和终验条件描述模型用途，不代表接口能够测量输入 IQ
的实际 SNR 或符号率。

模型与完整性
------------
冻结 checkpoint: models/digital_dual_domain/digital_dual_domain_final.pt
SHA256: fd8885d4c6f4ef6e708c45144222d74c6a78a9ebc1baa060ff6295267944077f

候选配置 SHA256: 7f4a43f0368744f2e46632505cfe771bdbf6cefa37ff7c02dd70533128ece023
QAM 门控 SHA256: 859b9bd067475fd4f00f5ebd291831e278dc42b13f044e2dedd78da70e48ecd7
model_manifest  SHA256: 8ae4d393741c411d13185a1e644fe45995eb6a6dce1208654a3bd2b7b8848d3c

worker 启动时按包内相对路径校验上述文件；校验失败会拒绝推理。
本包与 dist/radioml2018-13class-digital80-hybrid、
dist/radioml2018-13class-snr10-30 相互独立；旧包继续服务各自的训练域，
三者共用同一份已验收 native DLL 的原字节副本与公开 ABI（API 版本 1.1.0）。

包内省略 Python 源文件。编译后的二进制和模型没有加密，可能被有经验的
人员逆向分析。CPU 依赖随包分发，不需要联网安装。
