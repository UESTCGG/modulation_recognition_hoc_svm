# RadioML 2018 调制识别接口文档

本文面向需要在 C、C++、C# 等软件中集成调制识别算法的开发者。算法包通过本地 C ABI 提供推理接口；目标电脑不需要安装 Python。

## 1. 支持范围

- 算法：RadioML 2018.01A 分层 SVM，23 类调制类型。
- 模型训练数据范围：SNR 10–30 dB。该范围描述训练数据，不代表接口能测量输入 IQ 的实际 SNR。
- 输入：有符号 16 位整数 I/Q 数组；无需由调用方创建文件。
- Windows：64 位 `radioml2018_api.dll`。
- Linux：64 位 `libradioml2018_api.so`。Linux 包须在 Linux 构建机上生成。
- API 版本：`1.1.0`。

算法包省略 Python 源文件，但打包二进制和模型不能防止有经验的人员逆向分析。

## 2. 包目录

解压后保持目录结构完整，不要单独移动动态库：

```text
radioml2018-snr10-30/
├── radioml2018_api.dll               # Windows；Linux 上为 libradioml2018_api.so
├── include/
│   └── radioml2018_api.h              # C/C++ 头文件
├── worker/
│   ├── radioml2018_infer.exe          # Windows；Linux 上为 radioml2018_infer
│   └── _internal/                     # 内置 Python 运行时及依赖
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
`batch_count * samples_per_frame` 个元素。模型训练数据默认每帧 1024 点；
建议传入相同帧长。当前特征接口不需要采样率参数。

默认接口使用 Q15 缩放：

```text
float32_value = int16_value / 32768.0
```

`radioml2018_predict_i16_scaled` 可指定其他正的有限缩放比例。
`radioml2018_convert_i16_to_float` 单独公开相同的数值转换。
不要先在调用方缩放后又使用默认接口，以免重复缩放。

旧的 `radioml2018_predict_npy` 路径接口继续保留以兼容旧调用方。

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

### 返回码

| 返回码 | 含义 | 常见原因 |
|---:|---|---|
| `0` | 成功 | 输出 JSON 已写入缓冲区 |
| `1` | 参数无效 | 空指针、输入尺寸为 0、缩放值无效或容量为 0 |
| `2` | 推理或运行时错误 | 临时文件写入失败、包目录不完整、worker 启动失败或算法异常 |
| `3` | 输出缓冲区不足 | 批量结果 JSON 大于输出缓冲区 |

输出容量不足时可扩大缓冲区后重试。API 不会自动分配或释放调用方的输出缓冲区。

### `radioml2018_last_error`

返回最近一次 API 错误的 UTF-8 C 字符串。成功调用后错误信息会清空。错误字符串由库持有；需要长期保存时，调用方应立即复制。Windows/Linux 的常规构建按调用线程保存错误信息。

如果错误码为 `2`，worker 还可能向进程标准错误输出写入详细诊断。

### `radioml2018_api_version`

返回以 NUL 结尾的 ASCII 版本字符串，当前为 `1.1.0`。返回值由库持有，不要释放。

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

将头文件目录加入 include path，并链接对应平台的动态库。Windows 使用 `radioml2018_api.dll`；Linux 使用 `libradioml2018_api.so`。部署时还要将完整 `worker/` 目录与动态库放在包原有位置。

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

## 7. 部署及运行注意事项

1. Windows 包只能用于 Windows x64；Linux `.so` 包只能用于兼容的 Linux x64。
2. 将压缩包完整解压并保留目录结构。动态库从自身所在位置查找 `worker/`。
3. 新接口直接接收调用方内存中的 I/Q 数组，不依赖输入文件或路径。
4. 推理在独立 worker 进程中运行。worker 会加载随包分发的模型，无需另传模型路径。
5. API 没有超时参数；单次调用同步等待推理进程结束。
6. JSON 输出有 64 MiB 上限；单次调用输出超过上限会报错。
7. 并发调用会分别启动 worker 进程；请结合目标机器资源控制并发量。
8. 算法包不提供置信度、SNR 估计或“未知类别”判定，只返回模型预测的调制类型。

## 8. 常见问题

### 返回码为 `2`

检查输入缓冲区和尺寸是否有效，以及解压后的 `worker/` 和 `_internal/` 是否完整。也可读取调用进程的标准错误输出获得 worker 诊断。

### 返回码为 `3`

增大 `output_capacity`。容量按字节计算，需包含 JSON UTF-8 内容和末尾的 NUL。

### Windows 找不到 DLL 或 Linux 找不到 `.so`

检查应用位数、动态库文件名和部署目录。链接头文件不会自动复制运行时文件；运行时必须能找到 API 动态库及其配套 worker。

### Linux 包在目标电脑无法加载

在与目标环境兼容的 Linux x64 构建机上重新构建。特别注意 glibc 版本：构建机版本不应高于目标机器版本。
