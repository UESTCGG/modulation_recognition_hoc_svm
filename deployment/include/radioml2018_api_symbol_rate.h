#ifndef RADIOML2018_API_SYMBOL_RATE_H
#define RADIOML2018_API_SYMBOL_RATE_H

/*
 * 双域 13 类发布包的符号速率扩展 ABI。
 *
 * 本头文件与 radioml2018_api.h 并存：旧接口（1.1.0）保持原字节
 * 兼容；本扩展新增带实际 IQ 采样率参数的 C 入口，输出逐帧
 * symbol_rate。Linux ARM64 包把旧源码与新源码编译进同一个
 * libradioml2018_api.so，因此调用方只需加载一个动态库。
 *
 * 采样率参数 input_sample_rate_khz 是送入本库的复 IQ 数据的
 * 实际采样率，单位 kHz，必须是有限正数。符号率按
 * rho_hat * input_sample_rate_khz * 1000 计算，rho_hat 为同一
 * 1024 点 IQ 帧上盲估的归一化符号率。模拟调制或估计不可靠时
 * 对应 JSON 元素为 null。
 */

#include <stddef.h>
#include <stdint.h>

#include "radioml2018_api.h"

#if defined(_WIN32)
#if defined(RADIOML2018_SYMBOL_RATE_API_BUILD)
#define RADIOML2018_SYMBOL_RATE_API __declspec(dllexport)
#else
#define RADIOML2018_SYMBOL_RATE_API __declspec(dllimport)
#endif
#else
#define RADIOML2018_SYMBOL_RATE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * 使用默认 Q15 缩放（1/32768）和调用方给定的实际采样率执行推理。
 * 成功时 output_json 写入：
 *   {"modulations":[...],"symbol_rate":["250 ksample/s",null,...]}
 * symbol_rate 与 modulations 逐帧对应。
 */
RADIOML2018_SYMBOL_RATE_API int
radioml2018_predict_i16_with_sample_rate(
    const int16_t *i_values,
    const int16_t *q_values,
    size_t batch_count,
    size_t samples_per_frame,
    float input_sample_rate_khz,
    char *output_json,
    size_t output_capacity);

/*
 * 与 radioml2018_predict_i16_scaled 相同，但额外接收实际采样率并
 * 输出 symbol_rate。input_scale 与 input_sample_rate_khz 均须为
 * 有限正数。
 */
RADIOML2018_SYMBOL_RATE_API int
radioml2018_predict_i16_scaled_with_sample_rate(
    const int16_t *i_values,
    const int16_t *q_values,
    size_t batch_count,
    size_t samples_per_frame,
    float input_scale,
    float input_sample_rate_khz,
    char *output_json,
    size_t output_capacity);

/* 扩展接口最近一次错误（UTF-8，库持有）。成功调用后清空。 */
RADIOML2018_SYMBOL_RATE_API const char *
radioml2018_symbol_rate_last_error(void);

/* 扩展接口版本，当前为 "1.0.0"。 */
RADIOML2018_SYMBOL_RATE_API const char *
radioml2018_symbol_rate_api_version(void);

#ifdef __cplusplus
}
#endif

#endif