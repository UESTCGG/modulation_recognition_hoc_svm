RadioML 2018 23-class modulation inference package

This package contains a native C ABI library and a private inference runtime.
The target computer does not need Python installed.

Input
-----
Call radioml2018_predict_i16 with signed int16 I and Q arrays.
The caller does not need to create an input file.
Each array contains batch_count * samples_per_frame values in batch-major order.
The default conversion is float32 = int16 * (1.0 / 32768.0).

Output
------
radioml2018_predict_i16 writes UTF-8 JSON such as:
  {"modulations":["QPSK","16QAM"]}

C ABI
-----
Windows: radioml2018_api.dll
Linux:   libradioml2018_api.so

The C header is in include/radioml2018_api.h.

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

RADIOML2018_INT16_DEFAULT_SCALE is defined as (1.0f / 32768.0f).
The legacy radioml2018_predict_npy path API remains available.

Return codes:
  0 success
  1 invalid argument
  2 inference/runtime failure
  3 output buffer too small

Call the function with an output buffer large enough for the JSON response.
On failure, call radioml2018_last_error for a diagnostic. The library starts
the bundled worker process for each call and creates/removes a temporary input
file internally. Keep the entire package directory
together; do not move the native library away from its worker subdirectory.
Build Linux packages on a Linux host with a glibc version no newer than the
deployment target.

The package omits Python source files. Compiled binaries and model files are
not cryptographically protected and may be reverse engineered.
