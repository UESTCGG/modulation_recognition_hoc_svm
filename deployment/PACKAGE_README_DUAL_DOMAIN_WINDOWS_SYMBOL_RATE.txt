RadioML 2018 13 类双域混合树推理包（dual-domain-hybrid，Windows x64）

本包含一个本地 C ABI 动态库和一个 CPU 推理 worker，面向 Windows 10/11
x64。目标机器不需要安装 Python、CUDA 或 PyTorch。整个包按解压后的
目录结构使用，不要单独移动 radioml2018_api.dll。

目录结构
--------
    radioml2018-13class-dual-domain-hybrid-windows-x64-symbol-rate\
    ├── radioml2018_api.dll          # 旧 ABI + 符号速率扩展
    ├── include\
    │   ├── radioml2018_api.h        # 旧接口（冻结，1.1.0）
    │   └── radioml2018_api_symbol_rate.h
    ├── worker\
    │   ├── radioml2018_infer.exe    # CPU 推理 worker
    │   └── _internal\               # 内置 Python 运行时与 CPU 依赖
    ├── models\digital_dual_domain\
    │   ├── digital_dual_domain_final.pt
    │   ├── digital80_candidate_config.json
    │   ├── qam_gate_config.json
    │   └── model_manifest.json
    ├── examples\
    │   └── python27_ctypes_symbol_rate.py
    ├── RADIOML2018_API.md
    ├── RADIOML2018_SYMBOL_RATE_API.md
    └── README.txt

输入
----
旧接口与新接口都接收有符号 int16 的 I、Q 数组；数组按帧优先
（batch-major）连续存放，每个数组包含
batch_count * samples_per_frame 个值。本模型固定使用每帧 1024 点
复采样，因此 samples_per_frame 必须为 1024。超过 1024 点的录波请
调用方自行按 1024 点非重叠切窗。

默认转换比例为 Q15：

    float32_value = int16_value * (1.0 / 32768.0)

radioml2018_predict_i16_scaled 和
radioml2018_predict_i16_scaled_with_sample_rate 接受任意正的有限
缩放比例。模型内部对每帧做复 RMS 归一化，整窗幅度的恒定缩放不
改变分类判决。

旧接口（保持兼容）
------------------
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

旧接口 JSON 负载保持不变：

    {"modulations":["QPSK","16QAM"]}

新接口（实际 IQ 采样率 + symbol_rate）
-------------------------------------
头文件 include\radioml2018_api_symbol_rate.h：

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

input_sample_rate_khz 是送入本库的复 IQ 数据的实际采样率，单位
kHz，类型 float；必须是有限正数，否则返回 1。新接口 JSON 负载：

    {"modulations":["QPSK","GMSK","FM"],
     "symbol_rate":["720 ksample/s","744.8 ksample/s",null]}

symbol_rate 与 modulations 逐帧对应。每个元素是“数字 空格 单位”
的字符串，单位按 1000 自动选择，精确拼写为：

    sample/s
    ksample/s
    Msample/s
    Gsample/s

例如 250 ksample/s。常规 RF 采样率输出十进制；极端小值（<1e-4）
使用科学计数法，避免输出 0 sample/s。物理符号率按下式计算：

    symbol_rate_hz = rho_hat * input_sample_rate_khz * 1000

其中 rho_hat 是从同一 1024 点 IQ 帧盲估的归一化符号率
（cycles/sample），不是预测调制类别的先验值。模拟调制
（AM-DSB-WC / FM）或估计不可靠时对应元素为 JSON null。预测类别
只用于选择估计器和判定模拟调制，不参与符号率数值计算。

返回码
------
    0  成功
    1  参数无效（空指针、尺寸为 0、缩放值无效、采样率非有限正数、
       输出缓冲区容量为 0）
    2  推理或运行时失败（临时文件、worker、包目录或算法异常）
    3  输出缓冲区不足

失败时分别调用 radioml2018_last_error()（旧接口）或
radioml2018_symbol_rate_last_error()（新接口）获取诊断信息。
新接口版本字符串为 radioml2018_symbol_rate_api_version()，
当前 "1.0.0"；旧接口 radioml2018_api_version() 保持 "1.1.0"。

Python 2.7 ctypes 用法（Windows）
---------------------------------
示例脚本 examples\python27_ctypes_symbol_rate.py 只依赖 Python 2.7
标准库。i.raw / q.raw 是 little-endian int16 原始数组。在解压后的
包根目录执行：

    python examples\python27_ctypes_symbol_rate.py ^
        --library .\radioml2018_api.dll ^
        --i-file i.raw --q-file q.raw ^
        --batch 3 --samples-per-frame 1024 ^
        --sample-rate-khz 4000

脚本会打印旧接口 JSON、新接口 JSON、symbol_rate 数组，并校验两者
modulations 完全一致。核心 ctypes 声明：

    import ctypes as c
    api = c.CDLL(r".\radioml2018_api.dll")
    api.radioml2018_symbol_rate_last_error.restype = c.c_char_p
    api.radioml2018_last_error.restype = c.c_char_p
    ptr = c.POINTER(c.c_int16)
    api.radioml2018_predict_i16_with_sample_rate.argtypes = [
        ptr, ptr, c.c_size_t, c.c_size_t, c.c_float,
        c.c_char_p, c.c_size_t]
    api.radioml2018_predict_i16_scaled_with_sample_rate.argtypes = [
        ptr, ptr, c.c_size_t, c.c_size_t, c.c_float, c.c_float,
        c.c_char_p, c.c_size_t]

    buf = c.create_string_buffer(65536)
    status = api.radioml2018_predict_i16_with_sample_rate(
        i_arr, q_arr, 1, 1024, c.c_float(4000.0), buf, len(buf))
    assert status == 0, api.radioml2018_symbol_rate_last_error()
    payload = json.loads(buf.value)

C 调用示例
----------
    #include <stdio.h>
    #include <stdint.h>
    #include "radioml2018_api.h"
    #include "radioml2018_api_symbol_rate.h"

    int main(void) {
        int16_t i_values[1024] = {0};
        int16_t q_values[1024] = {0};
        char json[65536];
        int status = radioml2018_predict_i16_with_sample_rate(
            i_values, q_values, 1, 1024, 4000.0f, json, sizeof(json));
        if (status != 0) {
            fprintf(stderr, "%d: %s\n", status,
                    radioml2018_symbol_rate_last_error());
            return status;
        }
        puts(json);
        return 0;
    }

MinGW-w64 可直接把 include\ 加入头文件路径并链接
radioml2018_api.dll；MSVC 工程可使用 LoadLibrary/GetProcAddress
加载 radioml2018_api.dll，或先由 DLL 导出表生成导入库。部署时保留
worker\、models\ 和动态库的相对位置；动态库从自身所在位置查找
worker\ 和模型，不依赖当前工作目录。

模型与完整性
------------
冻结 checkpoint:
models\digital_dual_domain\digital_dual_domain_final.pt
SHA256: fd8885d4c6f4ef6e708c45144222d74c6a78a9ebc1baa060ff6295267944077f

候选配置 SHA256: 7f4a43f0368744f2e46632505cfe771bdbf6cefa37ff7c02dd70533128ece023
QAM 门控 SHA256: 859b9bd067475fd4f00f5ebd291831e278dc42b13f044e2dedd78da70e48ecd7
model_manifest SHA256: 8ae4d393741c411d13185a1e644fe45995eb6a6dce1208654a3bd2b7b8848d3c

worker 启动时按包内相对路径校验上述文件；校验失败会拒绝推理。
符号率扩展不修改冻结分类源码闭包、模型、QAM 门控或验收口径；
新增的估计器源码和 C 入口随包编译进同一个动态库。

适用范围与限制
--------------
- 数字调制：4ASK、8ASK、BPSK、QPSK、8PSK、16QAM、32QAM、64QAM、
  128QAM、GMSK、OQPSK；模拟调制 AM-DSB-WC、FM 输出 null。
- 符号率估计在合成开发集（归一化符号率 0.07~0.32，SNR 12/18/24
  dB）上验证；GMSK 的可靠覆盖率明显低于线性调制，低 SNR 或短帧
  会返回 null。
- 本包不提供置信度、SNR 估计或“未知类别”判定；symbol_rate 为
  null 表示本次不输出可靠符号率，不表示信号一定没有符号时钟。
- 训练数据范围和终验条件描述模型用途，不代表接口能够测量输入 IQ
  的实际 SNR；符号率是盲估值，不是生成器真值。

验证结果摘要
------------
1320 帧合成数字波形（11 类 × 5 档归一化符号率 0.07~0.32 × SNR
12/18/24 dB × 8 窗，冻结分类器路由）：

- 总体覆盖率 94.0%，接受帧中位相对误差 1.2%，p90 绝对误差
  10.6%，接受帧中误差 >20% 的共 14 帧（1.1%）。
- 逐类覆盖率：QPSK 99.2%、8PSK 99.2%、16QAM 99.2%、32QAM
  99.2%、64QAM 98.3%、128QAM 99.2%、OQPSK 100%、BPSK 93.3%、
  4ASK/8ASK 90.0%、GMSK 66.7%。
- GMSK 是最弱类别（p90 17.4%）；低 SNR/低速率时多返回 null。
- 逐帧明细见 results/digital_dual_domain/symbol_rate/validation.json
  与独立报告。合成标称符号率只用于误差统计，不是估计器输入。

构建与验证
----------
Windows x64 包在本机 Windows 10/11 上构建：CPU 版 PyTorch 2.6.0
环境冻结 worker，MinGW-w64 从 radioml2018_api.c 与
radioml2018_api_symbol_rate.c 编译同一个 radioml2018_api.dll。
旧分类源码闭包按 dual-domain-v1 冻结 SHA256 校验。解包产物经
worker --check、旧/新 C 接口、缩放接口、非法采样率拒绝和
Python 2.7 示例脚本路径验证。