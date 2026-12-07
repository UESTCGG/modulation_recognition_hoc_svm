#ifndef RADIOML2018_API_H
#define RADIOML2018_API_H

#include <stddef.h>
#include <stdint.h>

#define RADIOML2018_INT16_DEFAULT_SCALE (1.0f / 32768.0f)

#if defined(_WIN32)
#if defined(RADIOML2018_API_BUILD)
#define RADIOML2018_API __declspec(dllexport)
#else
#define RADIOML2018_API __declspec(dllimport)
#endif
#else
#define RADIOML2018_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

RADIOML2018_API int radioml2018_predict_npy(
    const char *input_path_utf8,
    char *output_json,
    size_t output_capacity);

RADIOML2018_API int radioml2018_predict_i16(
    const int16_t *i_values,
    const int16_t *q_values,
    size_t batch_count,
    size_t samples_per_frame,
    char *output_json,
    size_t output_capacity);

RADIOML2018_API int radioml2018_predict_i16_scaled(
    const int16_t *i_values,
    const int16_t *q_values,
    size_t batch_count,
    size_t samples_per_frame,
    float input_scale,
    char *output_json,
    size_t output_capacity);

RADIOML2018_API int radioml2018_convert_i16_to_float(
    const int16_t *input,
    float *output,
    size_t sample_count,
    float input_scale);

RADIOML2018_API const char *radioml2018_last_error(void);
RADIOML2018_API const char *radioml2018_api_version(void);

#ifdef __cplusplus
}
#endif

#endif
