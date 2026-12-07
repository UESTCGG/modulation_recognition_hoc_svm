# RadioML 2018 调制识别接口文档（dual-domain-hybrid）

本文面向需要在 C、C++、C# 等软件中集成调制识别算法的开发者。算法包通过本地 C ABI 提供推理接口；目标电脑不需要安装 Python。公开 ABI 与既有 digital80-hybrid、snr10-30 包完全一致（同一份已验收 `radioml2018_api.dll` 原字节复用），本文所述包为 `radioml2018-13class-dual-domain-hybrid`。

## 1. 支持范围

- 算法：RadioML 2018.01A 13 类双域混合树（dual-domain-hybrid），CPU 推理。同一冻结分层 IQ 网络同时服务 RadioML 域与多速率合成域，无按域切换、无第二套模型。
- 模型训练数据范围：RadioML 2018.01A（SNR 10–30 dB）与标准合成多速率波形（归一化符号率约 0.058–0.425 cycles/sample）联合训练；正式验收口径见第 7 节。该范围描述模型用途，不代表接口能测量输入 IQ 的实际 SNR 或符号率。
- 输入前端：raw。只使用当前 1024 点 IQ 窗，不读取采样率、符号率、SNR、源域 ID、标签或录波上下文；QAM 叶子保留冻结的星座幅度门控。
- 推理设备：CPU。worker 启动时显式清空 CUDA 可见设备，目标电脑不需要 CUDA。
- 输入：有符号 16 位整数 I/Q 数组；无需由调用方创建文件。
- Windows：64 位 `radioml2018_api.dll`（本 ZIP 仅含 Windows 动态库；Linux 构建须在 Linux 构建机上另行生成）。
- API 版本：`1.1.0`。

算法包省略 Python 源文件，但打包二进制和模型不能防止有经验的人员逆向分析。

## 2. 包目录

解压后保持目录结构完整，不要单独移动动态库：

```text
radioml2018-13class-dual-domain-hybrid/
├── radioml2018_api.dll               # Windows x64 动态库
├── include/
│   └── radioml2018_api.h              # C/C++ 头文件
├── worker/
│   ├── radioml2018_infer.exe          # CPU 推理 worker
│   └── _internal/                     # 内置 Python 运行时及 CPU 依赖
├── models/
│   └── digital_dual_domain/
│       ├── digital_dual_domain_final.pt
│       ├── digital80_candidate_config.json
│       ├── qam_gate_config.json
│       └── model_manifest.json
├── RADIOML2018_API.md
└── PACKAGE_README.txt
```

包内的 worker 和 `_internal` 是实现细节。调用方只需加载动态库并调用 C ABI。每次调用都会启动一个 worker 进程；频繁推理时应考虑将多个样本合并成 batch。

## 3. IQ 输入格式

新接口直接接收分开的 I/Q `int16_t` 数组。调用方不需要创建或传递 `.npy` 文件。

I 数组和 Q 数组均按 batch-major 连续存放，每帧包含 `samples_per_frame` 个采样点：

```text
I: [frame0_I0, frame0_I1, ..., frame1_I0, ...]
Q: [frame0_Q0, frame0_Q1, ..., frame1_Q0, ...]
```

`batch_count` 和 `samples_per_frame` 必须大于 0。每个数组至少包含
`batch_count * samples_per_frame` 个元素。本包固定使用每帧 1024 点，
因此 `samples_per_frame` 必须为 1024；其他帧长会被 worker 拒绝。
调用方如需处理更长录波，请自行按 1024 点非重叠切窗。

默认接口使用 Q15 缩放：

```text
float32_value = int16_value / 32768.0
```

正式验收即按该比例量化 RadioML 与多速率向量；int16 数据应按原始信号满量程量化，避免削顶。

`radioml2018_predict_i16_scaled` 可指定其他正的有限缩放比例。
模型内部对每帧做复 RMS 归一化，整窗幅度的恒定缩放不改变判决；包冒烟已实测
`input_scale` 为默认值的 ×2 与 ×0.5 时，与默认 Q15 的预测完全一致。
`radioml2018_convert_i16_to_float` 单独公开相同的数值转换。
不要先在调用方缩放后又使用默认接口，以免重复缩放。

旧的 `radioml2018_predict_npy` 路径接口继续保留以兼容旧调用方，
NPY 为 `float32 (batch, 2, 1024)`，worker 不再二次缩放。

## 4. C ABI

头文件：`include/radioml2018_api.h`

```c
int radioml2018_predict_npy(
    const char *input_path_utf8,
    char *output_json,
    size_t output_capacity);

int radioml2018_predict_i16(
    const int16_t *i_values,
    const int16_t *q_values,
    size_t batch_count,
    size_t samples_per_frame,
    char *output_json,
    size_t output_capacity);

int radioml2018_predict_i16_scaled(
    const int16_t *i_values,
    const int16_t *q_values,
    size_t batch_count,
    size_t samples_per_frame,
    float input_scale,
    char *output_json,
    size_t output_capacity);

int radioml2018_convert_i16_to_float(
    const int16_t *input,
    float *output,
    size_t sample_count,
    float input_scale);

const char *radioml2018_last_error(void);
const char *radioml2018_api_version(void);
```

头文件定义 `RADIOML2018_INT16_DEFAULT_SCALE`，值为 `1.0f / 32768.0f`。

### `radioml2018_predict_i16`

使用默认 Q15 缩放值转换 IQ 数组并执行推理。DLL 在内部创建临时输入文件，
调用 worker 完成分类，并在调用结束后清理临时文件。

| 参数 | 输入/输出 | 说明 |
|---|---|---|
| `i_values` | 输入 | 连续的有符号 16 位 I 采样数组 |
| `q_values` | 输入 | 连续的有符号 16 位 Q 采样数组 |
| `batch_count` | 输入 | 帧数 |
| `samples_per_frame` | 输入 | 每帧采样点数 |
| `output_json` | 输出 | 调用方分配的可写缓冲区，接收 NUL 结尾的 UTF-8 JSON |
| `output_capacity` | 输入 | `output_json` 缓冲区容量，单位为字节，包含结尾 NUL 的空间 |

### `radioml2018_predict_i16_scaled`

与 `radioml2018_predict_i16` 相同，但使用调用方传入的 `input_scale`：
`float32_value = int16_value * input_scale`。比例必须是有限正数。

### `radioml2018_convert_i16_to_float`

将一个 `int16_t` 数组转换为调用方提供的 `float` 缓冲区。该工具函数不运行模型；
调用方负责分配至少 `sample_count` 个输出元素。使用默认比例时传入
`RADIOML2018_INT16_DEFAULT_SCALE`。

成功返回 `0`。其他返回码表示失败，调用 `radioml2018_last_error()` 获取诊断信息。

JSON 字段 `modulations` 是字符串数组，每条输入样本对应一个元素。单条输入也会返回数组：

```json
{"modulations":["QPSK"]}
```

批量输入示例：

```json
{"modulations":["QPSK","16QAM","GMSK"]}
```

固定 13 类及类别索引：

```text
0  4ASK      1  8ASK      2  BPSK     3  QPSK
4  8PSK      5  16QAM     6  32QAM    7  64QAM
8  128QAM    9  AM-DSB-WC 10 FM       11 GMSK
12 OQPSK
```

### 返回码

| 返回码 | 含义 | 常见原因 |
|---:|---|---|
| `0` | 成功 | 输出 JSON 已写入缓冲区 |
| `1` | 参数无效 | 空指针、输入尺寸为 0、缩放值无效或容量为 0 |
| `2` | 推理或运行时错误 | 临时文件写入失败、包目录不完整、worker 启动失败或算法异常 |
| `3` | 输出缓冲区不足 | 批量结果 JSON 大于输出缓冲区 |

输出容量不足时可扩大缓冲区后重试。API 不会自动分配或释放调用方的输出缓冲区。

### `radioml2018_last_error`

返回最近一次 API 错误的 UTF-8 C 字符串。成功调用后错误信息会清空。错误字符串由库持有；需要长期保存时，调用方应立即复制。Windows 构建按调用线程保存错误信息。

如果错误码为 `2`，worker 还可能向进程标准错误输出写入详细诊断。

### `radioml2018_api_version`

返回以 NUL 结尾的 ASCII 版本字符串，当前为 `1.1.0`。返回值由库持有，不要释放。

### 模型与完整性

发布包携带的冻结 checkpoint 为 `digital_dual_domain_final.pt`，SHA256：

```text
fd8885d4c6f4ef6e708c45144222d74c6a78a9ebc1baa060ff6295267944077f
```

`model_manifest.json` 记录 checkpoint、候选配置和 QAM 门控配置的 SHA256。
worker 每次启动都会按包内相对路径校验这些文件；文件缺失或哈希不一致时
拒绝推理，API 返回码为 `2`。

## 5. C 调用示例

```c
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "radioml2018_api.h"

int main(void) {
    const size_t samples_per_frame = 1024;
    int16_t i_values[1024] = {0};
    int16_t q_values[1024] = {0};
    size_t capacity = 64 * 1024;
    char *json = (char *)malloc(capacity);
    if (json == NULL) {
        return 10;
    }

    int status = radioml2018_predict_i16(
        i_values, q_values, 1, samples_per_frame, json, capacity);
    if (status != 0) {
        fprintf(stderr, "Inference failed (%d): %s\n",
                status, radioml2018_last_error());
        free(json);
        return status;
    }

    printf("%s\n", json);
    free(json);
    return 0;
}
```

将头文件目录加入 include path，并链接对应平台的动态库。Windows 使用 `radioml2018_api.dll`。部署时还要将完整 `worker/` 目录与动态库放在包原有位置。

## 6. C# P/Invoke 示例

以下示例适用于 .NET 6 或更新版本。`short[]` 对应 C ABI 的有符号 `int16_t` 数组。
将 `radioml2018_api.dll` 及整个 `worker/` 目录放在应用可定位的部署目录中。

```csharp
using System;
using System.Runtime.InteropServices;
using System.Text;

internal static class RadioMlApi
{
    [DllImport("radioml2018_api.dll",
        CallingConvention = CallingConvention.Cdecl,
        EntryPoint = "radioml2018_predict_i16")]
    internal static extern int PredictI16(
        [In] short[] iValues,
        [In] short[] qValues,
        UIntPtr batchCount,
        UIntPtr samplesPerFrame,
        [Out] byte[] outputJson,
        UIntPtr outputCapacity);

    [DllImport("radioml2018_api.dll",
        CallingConvention = CallingConvention.Cdecl,
        EntryPoint = "radioml2018_last_error")]
    private static extern IntPtr LastError();

    internal static string PredictJson(short[] iValues, short[] qValues)
    {
        if (iValues.Length != qValues.Length)
            throw new ArgumentException("I/Q arrays must have equal lengths.");

        byte[] output = new byte[64 * 1024];
        int status = PredictI16(
            iValues, qValues, (UIntPtr)1, (UIntPtr)iValues.Length,
            output, (UIntPtr)output.Length);
        if (status != 0)
        {
            string error = Marshal.PtrToStringUTF8(LastError()) ?? "Unknown error";
            throw new InvalidOperationException(
                $"RadioML inference failed ({status}): {error}");
        }

        int terminator = Array.IndexOf(output, (byte)0);
        if (terminator < 0)
        {
            throw new InvalidOperationException("API returned unterminated JSON.");
        }
        return Encoding.UTF8.GetString(output, 0, terminator);
    }
}
```

## 7. 双域正式成绩（冻结验收）

预登记门槛：RadioML 三个口径准确率 ≥ 80%，多速率两个数字口径严格 > 80%。
独立验收全部达标（formal_summary.passed=true）：

| 口径 | 样本 | 准确率 |
|---|---|---|
| RadioML test Q15（SNR 10–30） | 5720 | 88.88% |
| RadioML val float | 2860 | 89.41% |
| RadioML val Q15 | 2860 | 89.41% |
| 多速率全新录制（0.18 / 0.07 csps，SNR 12/18/24） | 2112 | 94.18% |
| 多速率历史向量重放 | 2112 | 93.32% |
| AM-DSB-WC / FM 对照（两域各 192 窗） | 384 | 100%，数字误触发 0 |

## 8. 部署及运行注意事项

1. 本 ZIP 只用于 Windows x64。将压缩包完整解压并保留目录结构，动态库从自身所在位置查找 `worker/`。
2. 新接口直接接收调用方内存中的 I/Q 数组，不依赖输入文件或路径。
3. 推理在独立 worker 进程中运行。worker 从自身所在位置解析包内相对模型目录
   `models/digital_dual_domain/`，无需另传模型路径，也不依赖当前工作目录；
   目标电脑无需安装开发 Python，无 GPU 亦可运行。
   启动时会校验 checkpoint、候选配置、QAM 门控与 model_manifest 的 SHA256。
4. API 没有超时参数；单次调用同步等待推理进程结束。
5. JSON 输出有 64 MiB 上限；单次调用输出超过上限会报错。
6. 并发调用会分别启动 worker 进程；请结合目标机器资源控制并发量。
7. 算法包不提供置信度、SNR 估计或“未知类别”判定，只返回模型预测的调制类型。
8. 本包与 `radioml2018-13class-digital80-hybrid`、`radioml2018-13class-snr10-30`
   并存且互不覆盖；三者 ABI 相同，可按各自适用域选择。双域弱项为低 SNR
   高阶 QAM（test Q15：128QAM 34.77%、64QAM 60.23%、16QAM 65.91%）。

## 9. 常见问题

### 返回码为 `2`

检查输入缓冲区和尺寸是否有效，以及解压后的 `worker/` 和 `_internal/` 是否完整。也可读取调用进程的标准错误输出获得 worker 诊断。

### 返回码为 `3`

增大 `output_capacity`。容量按字节计算，需包含 JSON UTF-8 内容和末尾的 NUL。

### Windows 找不到 DLL

检查应用位数、动态库文件名和部署目录。链接头文件不会自动复制运行时文件；运行时必须能找到 API 动态库及其配套 worker。

### 修改了 input_scale 后结果不同？

正常情况不应不同：模型逐帧 RMS 归一化，恒定缩放保持判决。若不同，请检查是否发生了 int16 削顶或输入本身含 NaN/Inf（worker 会拒绝非有限值并返回码 2）。
