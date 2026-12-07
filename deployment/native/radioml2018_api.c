#if !defined(_WIN32)
#define _GNU_SOURCE
#endif

#define RADIOML2018_API_BUILD
#include "../include/radioml2018_api.h"
#undef RADIOML2018_API_BUILD

#include <stddef.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define AMC_EXPORT __declspec(dllexport)
static INIT_ONCE error_tls_once = INIT_ONCE_STATIC_INIT;
static DWORD error_tls_index = TLS_OUT_OF_INDEXES;
#else
#include <errno.h>
#include <dlfcn.h>
#include <limits.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#define AMC_EXPORT __attribute__((visibility("default")))
static _Thread_local char last_error[1024];
#endif

#define AMC_OUTPUT_LIMIT (64U * 1024U * 1024U)
#define AMC_NPY_HEADER_CAPACITY 512
#define AMC_CONVERSION_CHUNK 1024

#if defined(_WIN32)
static BOOL CALLBACK initialize_error_tls(PINIT_ONCE once, PVOID parameter,
                                          PVOID *context) {
    (void)once;
    (void)parameter;
    (void)context;
    error_tls_index = TlsAlloc();
    return error_tls_index != TLS_OUT_OF_INDEXES;
}

static char *get_error_buffer(void) {
    static char fallback[1024];
    if (!InitOnceExecuteOnce(&error_tls_once, initialize_error_tls, NULL, NULL)) {
        return fallback;
    }
    char *buffer = (char *)TlsGetValue(error_tls_index);
    if (!buffer) {
        buffer = (char *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, 1024);
        if (!buffer || !TlsSetValue(error_tls_index, buffer)) {
            if (buffer) {
                HeapFree(GetProcessHeap(), 0, buffer);
            }
            return fallback;
        }
    }
    return buffer;
}
#else
static char *get_error_buffer(void) {
    return last_error;
}
#endif

static void set_error(const char *message) {
    snprintf(get_error_buffer(), 1024, "%s", message);
}

static int append_output(char **output, size_t *length, size_t *capacity,
                         const char *data, size_t data_length) {
    if (data_length > AMC_OUTPUT_LIMIT - *length) {
        set_error("推理输出超过 64 MiB 限制");
        return -1;
    }
    if (*length + data_length + 1 > *capacity) {
        size_t next_capacity = *capacity ? *capacity : 4096;
        while (next_capacity < *length + data_length + 1) {
            next_capacity *= 2;
        }
        char *next = (char *)realloc(*output, next_capacity);
        if (!next) {
            set_error("无法分配输出缓冲区");
            return -1;
        }
        *output = next;
        *capacity = next_capacity;
    }
    memcpy(*output + *length, data, data_length);
    *length += data_length;
    (*output)[*length] = '\0';
    return 0;
}

#if defined(_WIN32)
static int get_worker_path(wchar_t *worker, size_t capacity) {
    HMODULE module = NULL;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCWSTR)&get_worker_path, &module)) {
        set_error("无法定位 API DLL");
        return -1;
    }
    wchar_t library_path[32768];
    DWORD length = GetModuleFileNameW(module, library_path,
                                      (DWORD)(sizeof(library_path) / sizeof(wchar_t)));
    if (length == 0 || length >= sizeof(library_path) / sizeof(wchar_t)) {
        set_error("无法读取 API DLL 路径");
        return -1;
    }
    wchar_t *slash = wcsrchr(library_path, L'\\');
    wchar_t *forward_slash = wcsrchr(library_path, L'/');
    if (forward_slash && (!slash || forward_slash > slash)) {
        slash = forward_slash;
    }
    if (!slash) {
        set_error("API DLL 路径无效");
        return -1;
    }
    *slash = L'\0';
    if (swprintf(worker, capacity, L"%ls\\worker\\radioml2018_infer.exe",
                 library_path) < 0) {
        set_error("推理程序路径过长");
        return -1;
    }
    if (GetFileAttributesW(worker) == INVALID_FILE_ATTRIBUTES) {
        set_error("未找到 worker\\radioml2018_infer.exe");
        return -1;
    }
    return 0;
}

static int run_worker(const char *input_path, char **output, size_t *output_length) {
    int input_length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                           input_path, -1, NULL, 0);
    if (input_length <= 0) {
        set_error("输入路径必须是有效的 UTF-8");
        return -1;
    }
    wchar_t *wide_input = (wchar_t *)calloc((size_t)input_length, sizeof(wchar_t));
    if (!wide_input || !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                            input_path, -1, wide_input,
                                            input_length)) {
        free(wide_input);
        set_error("无法转换输入文件路径");
        return -1;
    }

    wchar_t worker[32768];
    if (get_worker_path(worker, sizeof(worker) / sizeof(wchar_t)) != 0) {
        free(wide_input);
        return -1;
    }
    size_t command_capacity = wcslen(worker) + wcslen(wide_input) + 32;
    wchar_t *command = (wchar_t *)calloc(command_capacity, sizeof(wchar_t));
    if (!command) {
        free(wide_input);
        set_error("无法分配进程命令行");
        return -1;
    }
    swprintf(command, command_capacity, L"\"%ls\" --input \"%ls\"",
             worker, wide_input);
    free(wide_input);

    SECURITY_ATTRIBUTES security = {sizeof(SECURITY_ATTRIBUTES), NULL, TRUE};
    HANDLE read_pipe = NULL;
    HANDLE write_pipe = NULL;
    if (!CreatePipe(&read_pipe, &write_pipe, &security, 0)) {
        free(command);
        set_error("无法创建推理输出管道");
        return -1;
    }
    SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW startup;
    PROCESS_INFORMATION process;
    ZeroMemory(&startup, sizeof(startup));
    ZeroMemory(&process, sizeof(process));
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdOutput = write_pipe;
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

    BOOL created = CreateProcessW(worker, command, NULL, NULL, TRUE,
                                  CREATE_NO_WINDOW, NULL, NULL,
                                  &startup, &process);
    free(command);
    CloseHandle(write_pipe);
    if (!created) {
        CloseHandle(read_pipe);
        set_error("无法启动推理程序");
        return -1;
    }

    char chunk[8192];
    DWORD bytes_read = 0;
    char *result = NULL;
    size_t result_length = 0;
    size_t result_capacity = 0;
    int read_failed = 0;
    while (ReadFile(read_pipe, chunk, sizeof(chunk), &bytes_read, NULL) &&
           bytes_read > 0) {
        if (append_output(&result, &result_length, &result_capacity,
                          chunk, bytes_read) != 0) {
            read_failed = 1;
            break;
        }
    }
    CloseHandle(read_pipe);
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);

    if (read_failed || exit_code != 0 || result_length == 0) {
        free(result);
        if (!read_failed) {
            set_error("推理程序执行失败；详细信息见标准错误输出");
        }
        return -1;
    }
    *output = result;
    *output_length = result_length;
    return 0;
}
#else
static int get_worker_path(char *worker, size_t capacity) {
    Dl_info info;
    if (!dladdr((void *)&get_worker_path, &info) || !info.dli_fname) {
        set_error("无法定位 API 共享库");
        return -1;
    }
    char library_path[PATH_MAX];
    if (snprintf(library_path, sizeof(library_path), "%s", info.dli_fname) >=
        (int)sizeof(library_path)) {
        set_error("API 共享库路径过长");
        return -1;
    }
    char *slash = strrchr(library_path, '/');
    if (!slash) {
        set_error("API 共享库路径无效");
        return -1;
    }
    *slash = '\0';
    if (snprintf(worker, capacity, "%s/worker/radioml2018_infer",
                 library_path) >= (int)capacity) {
        set_error("推理程序路径过长");
        return -1;
    }
    if (access(worker, X_OK) != 0) {
        set_error("未找到可执行的 worker/radioml2018_infer");
        return -1;
    }
    return 0;
}

static int run_worker(const char *input_path, char **output, size_t *output_length) {
    char worker[PATH_MAX];
    if (get_worker_path(worker, sizeof(worker)) != 0) {
        return -1;
    }
    int pipe_fd[2];
    if (pipe(pipe_fd) != 0) {
        set_error("无法创建推理输出管道");
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pipe_fd[0]);
        close(pipe_fd[1]);
        set_error("无法启动推理程序");
        return -1;
    }
    if (pid == 0) {
        close(pipe_fd[0]);
        if (dup2(pipe_fd[1], STDOUT_FILENO) < 0) {
            _exit(126);
        }
        close(pipe_fd[1]);
        char *const argv[] = {worker, "--input", (char *)input_path, NULL};
        execv(worker, argv);
        _exit(127);
    }

    close(pipe_fd[1]);
    char chunk[8192];
    char *result = NULL;
    size_t result_length = 0;
    size_t result_capacity = 0;
    int read_failed = 0;
    ssize_t bytes_read;
    while ((bytes_read = read(pipe_fd[0], chunk, sizeof(chunk))) > 0) {
        if (append_output(&result, &result_length, &result_capacity,
                          chunk, (size_t)bytes_read) != 0) {
            read_failed = 1;
            break;
        }
    }
    close(pipe_fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (read_failed || !WIFEXITED(status) || WEXITSTATUS(status) != 0 ||
        result_length == 0) {
        free(result);
        if (!read_failed) {
            set_error("推理程序执行失败；详细信息见标准错误输出");
        }
        return -1;
    }
    *output = result;
    *output_length = result_length;
    return 0;
}
#endif

typedef struct {
    FILE *file;
    char *path_utf8;
#if defined(_WIN32)
    wchar_t *path_wide;
#endif
} temp_npy_file_t;

static int convert_i16_values(const int16_t *input, float *output,
                              size_t sample_count, float input_scale) {
    if (!input || !output || sample_count == 0 || !isfinite(input_scale) ||
        input_scale <= 0.0f) {
        set_error("转换参数无效");
        return -1;
    }

    for (size_t i = 0; i < sample_count; ++i) {
        double value = (double)input[i] * (double)input_scale;
        if (value > FLT_MAX || value < -FLT_MAX) {
            set_error("int16 转换结果超出 float32 范围");
            return -1;
        }
    }
    for (size_t i = 0; i < sample_count; ++i) {
        output[i] = (float)input[i] * input_scale;
    }
    return 0;
}

AMC_EXPORT int radioml2018_convert_i16_to_float(
    const int16_t *input, float *output, size_t sample_count,
    float input_scale) {
    get_error_buffer()[0] = '\0';
    return convert_i16_values(input, output, sample_count, input_scale) == 0
               ? 0
               : 1;
}

static int write_npy_header(FILE *file, size_t batch_count,
                            size_t samples_per_frame) {
    char dictionary[AMC_NPY_HEADER_CAPACITY];
    int dictionary_length = snprintf(
        dictionary, sizeof(dictionary),
        "{'descr': '<f4', 'fortran_order': False, 'shape': (%zu, 2, %zu), }",
        batch_count, samples_per_frame);
    if (dictionary_length < 0 ||
        (size_t)dictionary_length >= sizeof(dictionary)) {
        set_error("NPY 头部过长");
        return -1;
    }

    size_t padding =
        (16 - ((10 + (size_t)dictionary_length + 1) % 16)) % 16;
    size_t header_length = (size_t)dictionary_length + padding + 1;
    if (header_length > UINT16_MAX) {
        set_error("NPY 头部超过格式限制");
        return -1;
    }

    const unsigned char prefix[] = {
        0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
        (unsigned char)(header_length & 0xff),
        (unsigned char)((header_length >> 8) & 0xff),
    };
    if (fwrite(prefix, 1, sizeof(prefix), file) != sizeof(prefix) ||
        fwrite(dictionary, 1, (size_t)dictionary_length, file) !=
            (size_t)dictionary_length) {
        set_error("无法写入 NPY 头部");
        return -1;
    }
    for (size_t i = 0; i < padding; ++i) {
        if (fputc(' ', file) == EOF) {
            set_error("无法写入 NPY 头部");
            return -1;
        }
    }
    if (fputc('\n', file) == EOF) {
        set_error("无法写入 NPY 头部");
        return -1;
    }
    return 0;
}

static int write_npy_channel(FILE *file, const int16_t *input,
                             size_t sample_count, float input_scale) {
    float converted[AMC_CONVERSION_CHUNK];
    size_t offset = 0;
    while (offset < sample_count) {
        size_t count = sample_count - offset;
        if (count > AMC_CONVERSION_CHUNK) {
            count = AMC_CONVERSION_CHUNK;
        }
        if (convert_i16_values(input + offset, converted, count,
                               input_scale) != 0) {
            return -1;
        }
        if (fwrite(converted, sizeof(float), count, file) != count) {
            set_error("无法写入 NPY 数据");
            return -1;
        }
        offset += count;
    }
    return 0;
}

static int write_npy_iq(FILE *file, const int16_t *i_values,
                        const int16_t *q_values, size_t batch_count,
                        size_t samples_per_frame, float input_scale) {
    if (write_npy_header(file, batch_count, samples_per_frame) != 0) {
        return -1;
    }

    for (size_t batch = 0; batch < batch_count; ++batch) {
        size_t offset = batch * samples_per_frame;
        if (write_npy_channel(file, i_values + offset, samples_per_frame,
                              input_scale) != 0 ||
            write_npy_channel(file, q_values + offset, samples_per_frame,
                              input_scale) != 0) {
            return -1;
        }
    }
    if (fflush(file) != 0 || ferror(file)) {
        set_error("无法完成 NPY 文件写入");
        return -1;
    }
    return 0;
}

#if defined(_WIN32)
static int create_temp_npy_file(temp_npy_file_t *temp) {
    const size_t path_capacity = 32768;
    wchar_t *directory =
        (wchar_t *)calloc(path_capacity, sizeof(wchar_t));
    wchar_t *wide_path =
        (wchar_t *)calloc(path_capacity, sizeof(wchar_t));
    if (!directory || !wide_path) {
        free(directory);
        free(wide_path);
        set_error("无法分配临时文件路径");
        return -1;
    }

    DWORD directory_length =
        GetTempPathW((DWORD)path_capacity, directory);
    if (directory_length == 0 || directory_length >= path_capacity ||
        !GetTempFileNameW(directory, L"rml", 0, wide_path)) {
        free(directory);
        free(wide_path);
        set_error("无法创建临时 NPY 文件");
        return -1;
    }
    free(directory);

    int utf8_length = WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, wide_path, -1, NULL, 0, NULL, NULL);
    if (utf8_length <= 0) {
        DeleteFileW(wide_path);
        free(wide_path);
        set_error("无法转换临时文件路径");
        return -1;
    }
    char *utf8_path = (char *)malloc((size_t)utf8_length);
    if (!utf8_path ||
        !WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide_path, -1,
                             utf8_path, utf8_length, NULL, NULL)) {
        DeleteFileW(wide_path);
        free(wide_path);
        free(utf8_path);
        set_error("无法转换临时文件路径");
        return -1;
    }

    FILE *file = _wfopen(wide_path, L"wb");
    if (!file) {
        DeleteFileW(wide_path);
        free(wide_path);
        free(utf8_path);
        set_error("无法打开临时 NPY 文件");
        return -1;
    }
    temp->file = file;
    temp->path_utf8 = utf8_path;
    temp->path_wide = wide_path;
    return 0;
}
#else
static int create_temp_npy_file(temp_npy_file_t *temp) {
    const char *directory = getenv("TMPDIR");
    if (!directory || !directory[0]) {
        directory = "/tmp";
    }

    char template[PATH_MAX];
    int length = snprintf(template, sizeof(template),
                          "%s/radioml2018-XXXXXX", directory);
    if (length < 0 || (size_t)length >= sizeof(template)) {
        set_error("临时文件目录路径过长");
        return -1;
    }

    int descriptor = mkstemp(template);
    if (descriptor < 0) {
        set_error("无法创建临时 NPY 文件");
        return -1;
    }
    FILE *file = fdopen(descriptor, "wb");
    if (!file) {
        close(descriptor);
        unlink(template);
        set_error("无法打开临时 NPY 文件");
        return -1;
    }
    size_t path_length = strlen(template) + 1;
    char *path = (char *)malloc(path_length);
    if (!path) {
        fclose(file);
        unlink(template);
        set_error("无法分配临时文件路径");
        return -1;
    }
    memcpy(path, template, path_length);
    temp->file = file;
    temp->path_utf8 = path;
    return 0;
}
#endif

static int close_temp_npy_file(temp_npy_file_t *temp) {
    int failed = 0;
    if (temp->file) {
        if (fclose(temp->file) != 0) {
            set_error("无法关闭临时 NPY 文件");
            failed = 1;
        }
        temp->file = NULL;
    }
#if defined(_WIN32)
    if (temp->path_wide &&
        !DeleteFileW(temp->path_wide) &&
        GetLastError() != ERROR_FILE_NOT_FOUND) {
        set_error("无法删除临时 NPY 文件");
        failed = 1;
    }
    free(temp->path_wide);
    temp->path_wide = NULL;
#else
    if (temp->path_utf8 && unlink(temp->path_utf8) != 0 &&
        errno != ENOENT) {
        set_error("无法删除临时 NPY 文件");
        failed = 1;
    }
#endif
    free(temp->path_utf8);
    temp->path_utf8 = NULL;
    return failed ? -1 : 0;
}

static int copy_worker_output(const char *input_path, char *output_json,
                              size_t output_capacity) {
    char *result = NULL;
    size_t result_length = 0;
    if (run_worker(input_path, &result, &result_length) != 0) {
        return 2;
    }
    if (result_length + 1 > output_capacity) {
        free(result);
        set_error("输出缓冲区不足；请增加容量后重试");
        return 3;
    }
    memcpy(output_json, result, result_length);
    output_json[result_length] = '\0';
    free(result);
    return 0;
}

AMC_EXPORT int radioml2018_predict_npy(const char *input_path,
                                       char *output_json,
                                       size_t output_capacity) {
    get_error_buffer()[0] = '\0';
    if (!input_path || !output_json || output_capacity == 0) {
        set_error("input_path、output_json 和 output_capacity 均不能为空");
        return 1;
    }
    output_json[0] = '\0';
    return copy_worker_output(input_path, output_json, output_capacity);
}

AMC_EXPORT int radioml2018_predict_i16(
    const int16_t *i_values, const int16_t *q_values, size_t batch_count,
    size_t samples_per_frame, char *output_json, size_t output_capacity) {
    return radioml2018_predict_i16_scaled(
        i_values, q_values, batch_count, samples_per_frame,
        RADIOML2018_INT16_DEFAULT_SCALE, output_json, output_capacity);
}

AMC_EXPORT int radioml2018_predict_i16_scaled(
    const int16_t *i_values, const int16_t *q_values, size_t batch_count,
    size_t samples_per_frame, float input_scale, char *output_json,
    size_t output_capacity) {
    get_error_buffer()[0] = '\0';
    if (!i_values || !q_values || !output_json || output_capacity == 0 ||
        batch_count == 0 || samples_per_frame == 0 ||
        !isfinite(input_scale) || input_scale <= 0.0f) {
        set_error("I/Q 指针、输入尺寸、缩放比例和输出缓冲区必须有效");
        return 1;
    }
    if (batch_count > SIZE_MAX / samples_per_frame ||
        batch_count * samples_per_frame > SIZE_MAX / 2 / sizeof(float)) {
        set_error("输入尺寸超出支持范围");
        return 1;
    }
    output_json[0] = '\0';

    temp_npy_file_t temp = {0};
    if (create_temp_npy_file(&temp) != 0) {
        return 2;
    }
    int write_failed = write_npy_iq(
        temp.file, i_values, q_values, batch_count, samples_per_frame,
        input_scale);
    if (fclose(temp.file) != 0 && write_failed == 0) {
        set_error("无法关闭临时 NPY 文件");
        write_failed = -1;
    }
    temp.file = NULL;
    if (write_failed != 0) {
        close_temp_npy_file(&temp);
        return 2;
    }

    char *result = NULL;
    size_t result_length = 0;
    int worker_failed =
        run_worker(temp.path_utf8, &result, &result_length) != 0;
    int cleanup_failed = close_temp_npy_file(&temp) != 0;
    if (worker_failed || cleanup_failed) {
        free(result);
        return 2;
    }
    if (result_length + 1 > output_capacity) {
        free(result);
        set_error("输出缓冲区不足；请增加容量后重试");
        return 3;
    }
    memcpy(output_json, result, result_length);
    output_json[result_length] = '\0';
    free(result);
    return 0;
}

AMC_EXPORT const char *radioml2018_last_error(void) {
    return get_error_buffer();
}

AMC_EXPORT const char *radioml2018_api_version(void) {
    return "1.1.0";
}
