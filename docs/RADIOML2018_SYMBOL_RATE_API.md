# RadioML 2018 双域包符号速率扩展接口

本文面向在 Linux ARM64（麒麟 V10 / glibc 2.31）上集成
`radioml2018-13class-dual-domain-hybrid` 的开发者，说明新增的实际
IQ 采样率入口、逐帧 `symbol_rate` JSON 字段、单位规则、可靠性
行为以及 Python 2.7 ctypes 用法。

旧接口 `radioml2018_predict_npy`、`radioml2018_predict_i16`、
`radioml2018_predict_i16_scaled` 的 ABI 和 JSON 负载保持不变。
新接口与旧接口编译在同一个 `libradioml2018_api.so` 中。

## 1. 设计范围

- 复用冻结 dual-domain-v1 模型、13 类分类流程和 QAM 门控，不重训，
  不修改模型权重、类别顺序或分类源码闭包。
- 新增入口接收调用方给出的实际复 IQ 采样率（`float`，单位 kHz），
  对同一 1024 点 IQ 帧盲估归一化符号率 `rho_hat`，输出物符号率。
- 预测调制类别只用于选择估计器（线性 RRC / GMSK）和判定模拟
  调制；`rho_hat` 完全来自 IQ，不使用“预测类别对应的典型符号率”
  之类的先验值。
- 模拟调制（AM-DSB-WC、FM）或估计不可靠时，对应帧输出 `null`。
- 旧接口不接收采样率，因此旧 JSON 不增加 `symbol_rate` 字段，保证
  严格兼容。

## 2. 符号率公式与单位

调用方传入的实际采样率为 `input_sample_rate_khz`（kHz）。物符号率：

```text
symbol_rate_hz = rho_hat * input_sample_rate_khz * 1000
```

`rho_hat` 的单位是 cycles/sample（归一化符号率），`1000` 完成
kHz 到每秒的换算。输出按 1000 自动选择单位，精确拼写为：

| 条件 | 单位 |
|---|---|
| `symbol_rate_hz < 1000` | `sample/s` |
| `1000 <= symbol_rate_hz < 1e6` | `ksample/s` |
| `1e6 <= symbol_rate_hz < 1e9` | `Msample/s` |
| `symbol_rate_hz >= 1e9` | `Gsample/s` |

输出字符串是“数字 空格 单位”，例如：

```text
250 ksample/s
720 ksample/s
1.28 Msample/s
```

数字最多保留 6 位小数，去掉尾零；整数值不带小数点。常规 RF
采样率输出十进制；极端小值（<1e-4）使用科学计数法，避免输出
`0 sample/s`。四舍五入跨到 1000 时会提升一级单位，例如
`999999.9999999 Hz` 输出 `1 Msample/s` 而不是
`1000 ksample/s`。

## 3. C ABI

头文件：`include/radioml2018_api_symbol_rate.h`（同时包含旧头文件
`radioml2018_api.h` 以取得 `RADIOML2018_INT16_DEFAULT_SCALE`）。

```c
int radioml2018_predict_i16_with_sample_rate(
    const int16_t *i_values,
    const int16_t *q_values,
    size_t batch_count,
    size_t samples_per_frame,
    float input_sample_rate_khz,
    char *output_json,
    size_t output_capacity);

int radioml2018_predict_i16_scaled_with_sample_rate(
    const int16_t *i_values,
    const int16_t *q_values,
    size_t batch_count,
    size_t samples_per_frame,
    float input_scale,
    float input_sample_rate_khz,
    char *output_json,
    size_t output_capacity);

const char *radioml2018_symbol_rate_last_error(void);
const char *radioml2018_symbol_rate_api_version(void);
```

### 参数

| 参数 | 方向 | 说明 |
|---|---|---|
| `i_values` | 输入 | 连续有符号 16 位 I 采样，batch-major |
| `q_values` | 输入 | 连续有符号 16 位 Q 采样，batch-major |
| `batch_count` | 输入 | 帧数，必须大于 0 |
| `samples_per_frame` | 输入 | 每帧复采样点数，本包固定 1024 |
| `input_scale` | 输入 | `float32_value = int16_value * input_scale`，有限正数 |
| `input_sample_rate_khz` | 输入 | 实际复 IQ 采样率，单位 kHz，有限正数 |
| `output_json` | 输出 | 调用方分配的 UTF-8 缓冲区 |
| `output_capacity` | 输入 | 缓冲区字节数，含结尾 NUL |

`input_sample_rate_khz` 必须是有限正数。`0`、负数、NaN、`+Inf`
均返回 `1`，错误信息通过
`radioml2018_symbol_rate_last_error()` 读取。

### JSON 输出

新接口成功时：

```json
{
  "modulations": ["QPSK", "GMSK", "FM"],
  "symbol_rate": ["720 ksample/s", "744.8 ksample/s", null]
}
```

- `modulations` 与旧接口逐帧一致。
- `symbol_rate` 与 `modulations` 等长、逐帧对应。
- 元素为“数字 空格 单位”的字符串，或 `null`。
- 模拟调制、估计门控失败、单帧异常都输出 `null`。

旧接口成功时仍为：

```json
{"modulations":["QPSK","16QAM"]}
```

### 返回码

| 返回码 | 含义 |
|---:|---|
| `0` | 成功 |
| `1` | 参数无效（空指针、尺寸为 0、缩放/采样率非法、容量为 0） |
| `2` | 推理或运行时错误（临时文件、worker、包目录、算法异常） |
| `3` | 输出缓冲区不足 |

### 版本

- `radioml2018_api_version()`：`"1.1.0"`（旧接口，冻结不变）。
- `radioml2018_symbol_rate_api_version()`：`"1.0.0"`（扩展）。

## 4. Python 2.7 ctypes 示例

包内 `examples/python27_ctypes_symbol_rate.py` 只依赖 Python 2.7
标准库。I/Q 原始文件是 little-endian int16，batch-major：

```bash
python2.7 examples/python27_ctypes_symbol_rate.py \
    --library ./libradioml2018_api.so \
    --i-file i.raw --q-file q.raw \
    --batch 3 --samples-per-frame 1024 \
    --sample-rate-khz 4000
```

核心声明：

```python
import ctypes as c
import json

api = c.CDLL("./libradioml2018_api.so")
api.radioml2018_last_error.restype = c.c_char_p
api.radioml2018_symbol_rate_last_error.restype = c.c_char_p
ptr = c.POINTER(c.c_int16)
api.radioml2018_predict_i16.argtypes = [
    ptr, ptr, c.c_size_t, c.c_size_t, c.c_char_p, c.c_size_t]
api.radioml2018_predict_i16_with_sample_rate.argtypes = [
    ptr, ptr, c.c_size_t, c.c_size_t, c.c_float,
    c.c_char_p, c.c_size_t]
api.radioml2018_predict_i16_scaled_with_sample_rate.argtypes = [
    ptr, ptr, c.c_size_t, c.c_size_t, c.c_float, c.c_float,
    c.c_char_p, c.c_size_t]

buffer = c.create_string_buffer(65536)
status = api.radioml2018_predict_i16_with_sample_rate(
    i_values, q_values, 1, 1024, c.c_float(4000.0),
    buffer, len(buffer))
if status != 0:
    raise RuntimeError(api.radioml2018_symbol_rate_last_error())
payload = json.loads(buffer.value)
print(payload["symbol_rate"])
```

`c_float` 对应 C 的 `float`；尺寸参数是 `c_size_t`。Python 2.7 的
`buffer.value` 是 `str`（UTF-8 字节），`json.loads` 可直接解析。

## 5. 估计器与可靠性

### 5.1 线性 RRC 家族（ASK / PSK / QAM / OQPSK）

复自相关 `R(tau)` 在 `tau = rho_hat * n` 处符合 RRC 脉冲自相关
模型。估计器先用首零点给出粗锚点，再对 `(rho, beta)` 做带尺度
和偏置的最小二乘拟合。单极性 ASK 的残余载波由偏置项吸收；
OQPSK 的 I/Q 半符号偏移不改变复自相关形状。

### 5.2 GMSK

GMSK 是恒包络 CPM，平方包络谱没有稳定符号率线。估计器拟合复
自相关模型：

```text
E[x(t+tau)x*(t)] = < prod_k cos(pi*(q(u+tau-kT)-q(u-kT))) >
```

其中 `q` 是归一化高斯频率积分，`T = 1/rho`。模型只依赖 BT 和
归一化速率，与数据、载波相位和 CFO 无关；AWGN 只在 `tau=0`
引入偏置，拟合从 `tau>=1` 开始。另用复自相关半衰宽度
`rho_hw ~= 1/width` 做交叉校验（BT 0.2~0.5 对应约 ±20%）。

### 5.3 门控

全帧拟合的 R2、尺度 A、两半帧估计一致性（GMSK 另加半衰宽度
一致性）必须同时通过。阈值按家族在合成开发集上预登记，估计
阶段不读取真值。任何一项失败都返回 `null`。因此：

- `null` 表示“本帧不输出可靠符号率”，不是“没有符号时钟”；
- 低 SNR、短帧、非 RRC 脉冲、非 GMSK 的恒包络信号可能触发
  `null`；
- GMSK 的覆盖率低于线性调制，这是当前实现的已知限制。

## 6. 验证口径

验证脚本 `scripts/validate_symbol_rate.py` 用仓库生成器合成已知
符号率的 11 个数字类波形。生成器真值只用于计算误差和覆盖率，
不进入估计器。脚本同时给出：

- `true_class` 路由：隔离估计器本身；
- `predicted_class` 路由：走冻结分类器，是发布包端到端路径。

验证环境、逐类误差、覆盖率和失败项见
`results/digital_dual_domain/symbol_rate/validation.json` 和独立
HTML 报告。注意：合成波形的标称 `rho` 只作为误差参照，不是
估计器输入；预测调制标签也不是真实符号率。

### 6.1 当前验证结果

测试集：11 个数字类 × 归一化符号率 {0.07, 0.10, 0.18, 0.25, 0.32}
× SNR {12, 18, 24} dB × 8 窗，共 1320 帧；使用冻结分类器做
`predicted_class` 路由，同时给出 `true_class` 隔离结果。两者总体
统计相同：分类器逐帧精确匹配 1269/1320，其余 51 帧的误分类仍
落在同一估计器家族内，不改变路由。

| 类别 | 帧数 | 覆盖率 | 中位相对误差 | p90 绝对误差 | >20% 接受帧 |
|---|---:|---:|---:|---:|---:|
| 4ASK | 120 | 90.0% | -3.2% | 12.7% | 2 |
| 8ASK | 120 | 90.0% | -1.1% | 11.8% | 2 |
| BPSK | 120 | 93.3% | -1.9% | 12.9% | 2 |
| QPSK | 120 | 99.2% | -1.0% | 8.7% | 1 |
| 8PSK | 120 | 99.2% | -0.0% | 9.2% | 0 |
| 16QAM | 120 | 99.2% | -0.9% | 9.5% | 0 |
| 32QAM | 120 | 99.2% | -1.0% | 10.2% | 1 |
| 64QAM | 120 | 98.3% | -1.3% | 9.1% | 0 |
| 128QAM | 120 | 99.2% | -0.9% | 9.5% | 2 |
| GMSK | 120 | 66.7% | -3.2% | 17.4% | 4 |
| OQPSK | 120 | 100.0% | -0.3% | 10.2% | 0 |
| 合计 | 1320 | 94.0% | -1.2% | 10.6% | 14 |

已知失败项：

- GMSK 覆盖率仅 66.7%，p90 误差 17.4%，是最弱类别；低 SNR、低
  归一化速率帧主要因两半帧估计不一致或半衰宽度交叉校验失败而
  返回 `null`。
- 4ASK/8ASK 在 0.07~0.10 cycles/sample 的覆盖率约 75%~90%，低
  SNR 时四舍五入/拟合偏差会触发 `half_inconsistent`。
- 1320 帧中有 14 帧被接受但误差 >20%（占接受帧 1.1%），主要集中
  在 GMSK 和低速率 ASK/BPSK；这些帧在 JSON 中仍是非 null，属于
  当前门控的残余风险，验证 JSON 的 `bad_frames` 逐帧列出。
- 以上数字来自合成开发集，不代表实采信号；实采验证是剩余工作。

## 7. 兼容性与打包

- 旧动态库符号、旧头文件和旧 JSON 不变；新入口与旧入口在同一个
  `.so` 中，旧调用方无需修改。
- 新 C 源码是独立翻译单元，不修改冻结的
  `deployment/native/radioml2018_api.c` 和
  `deployment/include/radioml2018_api.h`；dual-domain-v1 分类源码
  闭包校验保持不变。
- Linux ARM64 包由 GitHub Actions 在 Debian 11（glibc 2.31）中
  编译；CI 对解包产物扫描最高 GLIBC 符号版本（<= 2.31），并用
  Python 2.7 ctypes 同时调用旧接口和新接口。
- Windows 预编译 DLL 仍是旧 ABI（1.1.0）；从当前源码重新构建
  Windows DLL 时会把新旧入口一起链接。本 Linux ARM64 包不承诺
  Windows 预编译 DLL 包含扩展符号。