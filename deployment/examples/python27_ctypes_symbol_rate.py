#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Python 2.7 ctypes 示例：旧分类接口与新符号速率接口。

用法（在解包后的 Linux ARM64 包根目录）：

    python2.7 examples/python27_ctypes_symbol_rate.py \
        --library ./libradioml2018_api.so \
        --i-file i.raw --q-file q.raw \
        --batch 3 --samples-per-frame 1024 \
        --sample-rate-khz 4000

i.raw / q.raw 是 little-endian int16 原始数组，按 batch-major 连续存放；
每个数组包含 batch * samples_per_frame 个值。示例同时调用旧接口
radioml2018_predict_i16（JSON 只有 modulations）和新接口
radioml2018_predict_i16_with_sample_rate（逐帧 symbol_rate），并校验
两者的 modulations 完全一致。

本文件只依赖 Python 2.7 标准库；目标机器不需要 numpy 或 Python 3。
"""

from __future__ import print_function

import argparse
import array
import ctypes as c
import json
import os
import sys


def _read_i16(path, count):
    """读取 little-endian int16 原始文件并返回 ctypes 数组。"""
    values = array.array("h")
    with open(path, "rb") as stream:
        try:
            values.fromfile(stream, count)
        except EOFError:
            raise SystemExit(
                "文件 %s 不足 %d 个 int16 值" % (path, count))
        extra = stream.read(2)
        if extra:
            raise SystemExit("文件 %s 超过 %d 个 int16 值" % (path, count))
    if sys.byteorder != "little":
        values.byteswap()
    return (c.c_int16 * count)(*values)


def _error(api, extension):
    getter = (api.radioml2018_symbol_rate_last_error if extension
              else api.radioml2018_last_error)
    text = getter()
    if not text:
        return "unknown error"
    if not isinstance(text, str):
        text = text.decode("utf-8", "replace")
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Python 2.7 ctypes RadioML 符号速率示例")
    parser.add_argument(
        "--library", default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "libradioml2018_api.so"),
        help="libradioml2018_api.so 路径")
    parser.add_argument("--i-file", required=True, help="I 路 raw int16")
    parser.add_argument("--q-file", required=True, help="Q 路 raw int16")
    parser.add_argument("--batch", type=int, default=1, help="帧数")
    parser.add_argument("--samples-per-frame", type=int, default=1024,
                        help="每帧复采样点数（本包固定 1024）")
    parser.add_argument("--sample-rate-khz", type=float, required=True,
                        help="实际复 IQ 采样率（kHz）")
    parser.add_argument("--input-scale", type=float, default=None,
                        help="可选：int16 -> float 缩放；默认 Q15")
    parser.add_argument("--capacity", type=int, default=65536,
                        help="JSON 输出缓冲区字节数")
    args = parser.parse_args(argv)

    if args.batch <= 0 or args.samples_per_frame <= 0:
        raise SystemExit("--batch 和 --samples-per-frame 必须为正")
    if (args.sample_rate_khz != args.sample_rate_khz
            or args.sample_rate_khz <= 0.0
            or args.sample_rate_khz == float("inf")):
        raise SystemExit("--sample-rate-khz 必须是有限正数（kHz）")

    library = os.path.abspath(args.library)
    api = c.CDLL(library)

    api.radioml2018_last_error.restype = c.c_char_p
    api.radioml2018_symbol_rate_last_error.restype = c.c_char_p
    api.radioml2018_api_version.restype = c.c_char_p
    api.radioml2018_symbol_rate_api_version.restype = c.c_char_p

    pointer = c.POINTER(c.c_int16)
    api.radioml2018_predict_i16.argtypes = [
        pointer, pointer, c.c_size_t, c.c_size_t, c.c_char_p, c.c_size_t]
    api.radioml2018_predict_i16_with_sample_rate.argtypes = [
        pointer, pointer, c.c_size_t, c.c_size_t, c.c_float,
        c.c_char_p, c.c_size_t]
    api.radioml2018_predict_i16_scaled_with_sample_rate.argtypes = [
        pointer, pointer, c.c_size_t, c.c_size_t, c.c_float, c.c_float,
        c.c_char_p, c.c_size_t]

    count = args.batch * args.samples_per_frame
    i_values = _read_i16(args.i_file, count)
    q_values = _read_i16(args.q_file, count)
    output = c.create_string_buffer(args.capacity)

    status = api.radioml2018_predict_i16(
        i_values, q_values, args.batch, args.samples_per_frame,
        output, len(output))
    if status != 0:
        raise SystemExit("旧接口失败（%d）：%s"
                         % (status, _error(api, False)))
    old_json = output.value
    old = json.loads(old_json)
    print("old_classification:", json.dumps(old, ensure_ascii=False))

    status = api.radioml2018_predict_i16_with_sample_rate(
        i_values, q_values, args.batch, args.samples_per_frame,
        c.c_float(args.sample_rate_khz), output, len(output))
    if status != 0:
        raise SystemExit("新接口失败（%d）：%s"
                         % (status, _error(api, True)))
    new = json.loads(output.value)
    print("new_with_symbol_rate:", json.dumps(new, ensure_ascii=False))

    if old.get("modulations") != new.get("modulations"):
        raise SystemExit("新/旧接口 modulations 不一致")
    if "symbol_rate" not in new:
        raise SystemExit("新接口缺少 symbol_rate 字段")
    if len(new["symbol_rate"]) != len(new["modulations"]):
        raise SystemExit("symbol_rate 与 modulations 长度不一致")
    print("symbol_rate:", json.dumps(new["symbol_rate"], ensure_ascii=False))
    print("classification_consistent: PASS")

    if args.input_scale is not None:
        status = api.radioml2018_predict_i16_scaled_with_sample_rate(
            i_values, q_values, args.batch, args.samples_per_frame,
            c.c_float(args.input_scale), c.c_float(args.sample_rate_khz),
            output, len(output))
        if status != 0:
            raise SystemExit("scaled 新接口失败（%d）：%s"
                             % (status, _error(api, True)))
        scaled = json.loads(output.value)
        print("scaled_with_symbol_rate:",
              json.dumps(scaled, ensure_ascii=False))
        if scaled.get("modulations") != old.get("modulations"):
            raise SystemExit("scaled 新接口 modulations 不一致")

    print("old_api_version:",
          api.radioml2018_api_version().decode("ascii"))
    print("symbol_rate_api_version:",
          api.radioml2018_symbol_rate_api_version().decode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main())