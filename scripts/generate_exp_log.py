#!/usr/bin/env python
"""
实验记录自动生成器

用法:
  # 从最新训练结果自动生成（走 train_hierarchical_2018.py 后推荐）
  python scripts/generate_exp_log.py --name "APSK Radius增强"

  # 手动指定核心指标（适合局部实验、消融实验）
  python scripts/generate_exp_log.py --name "PSK消融-HOC单独" \
      --acc 0.7479 --f1 0.74 \
      --time 5.2 \
      --layers '{"digital_psk": 0.8125, "digital": 0.9028}' \
      --desc "验证仅HOC特征对PSK 4类的分类能力"
"""

import argparse
import os
import sys
import json
import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(project_root, "results", "experiment_log")
RESULT_DIR = os.path.join(project_root, "results", "hierarchical_2018")
os.makedirs(LOG_DIR, exist_ok=True)

NODE_NAMES = {
    'root': '模拟 vs 数字',
    'analog': 'FM vs AM',
    'am_mods': 'AM 4类',
    'digital': '家族分类 (ASK/PSK/APSK/QAM/CPM)',
    'digital_ask': 'ASK子分类',
    'digital_psk': 'PSK子分类',
    'digital_apsk': 'APSK子分类',
    'digital_qam': 'QAM子分类',
    'digital_gmsk_oqpsk': 'GMSK/OQPSK',
}


def load_from_json():
    """从训练结果 JSON 文件加载指标"""
    json_path = os.path.join(RESULT_DIR, "layer_accuracies_2018.json")
    if not os.path.exists(json_path):
        print(f"[警告] 未找到训练结果文件: {json_path}")
        return None
    with open(json_path) as f:
        return json.load(f)


def generate_log(name, desc="", acc=None, f1=None, train_time=None, layers=None, times=None,
                  before_name=None, before_data=None):
    """生成实验日志 Markdown"""
    now = datetime.datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    file_name = f"{date_str}_{name.replace(' ', '_')}.md"
    
    # 避免覆盖
    if os.path.exists(os.path.join(LOG_DIR, file_name)):
        base, ext = os.path.splitext(file_name)
        i = 1
        while os.path.exists(os.path.join(LOG_DIR, f"{base}_{i}{ext}")):
            i += 1
        file_name = f"{base}_{i}{ext}"
    
    file_path = os.path.join(LOG_DIR, file_name)
    
    lines = [
        f"# {name}",
        "",
        "## 基本信息",
        f"- **日期**: {date_str}",
    ]
    
    if acc is None and f1 is None:
        # 尝试从 JSON 加载
        data = load_from_json()
        if data:
            acc = data.get('overall_accuracy')
            f1 = data.get('overall_f1')
            train_time = data.get('total_training_time')
            layers = data.get('layer_accuracies', {})
            times = data.get('training_times', {})
    
    lines.append("")
    if desc:
        lines.append("## 实验目的")
        lines.append(desc)
        lines.append("")
    
    if acc is not None:
        lines.append("## 实验结果")
        lines.append("")
        lines.append("### 核心指标")
        lines.append("| 指标 | 值 |")
        lines.append("|:----|:--:|")
        acc_str = f"{acc:.4f}"
        if before_data and 'overall_accuracy' in before_data:
            delta = acc - before_data['overall_accuracy']
            acc_str += f" | vs 前次 {before_data['overall_accuracy']:.4f} ({delta:+.2%})"
        lines.append(f"| 总体准确率 | {acc_str} |")
        if f1 is not None:
            f1_str = f"{f1:.4f}"
            if before_data and 'overall_f1' in before_data:
                delta = f1 - before_data['overall_f1']
                f1_str += f" | vs 前次 {before_data['overall_f1']:.4f} ({delta:+.2%})"
            lines.append(f"| 总体F1 | {f1_str} |")
        if train_time is not None:
            lines.append(f"| 总训练时间 | {train_time:.2f}s |")
        lines.append("")
    
    if layers:
        lines.append("### 逐层准确率")
        lines.append("| 节点 | 任务 | 准确率 |")
        lines.append("|:----|:----|:-----:|")
        for node, acc_val in sorted(layers.items()):
            name_lbl = NODE_NAMES.get(node, node)
            acc_str = f"{acc_val:.2%}"
            if before_data and 'layer_accuracies' in before_data and node in before_data['layer_accuracies']:
                delta = acc_val - before_data['layer_accuracies'][node]
                acc_str += f" ({delta:+.2%})"
            lines.append(f"| {node:>16s} | {name_lbl} | **{acc_str}** |")
        lines.append("")
    
    if times:
        lines.append("### 训练时间")
        lines.append("| 节点 | 时间 |")
        lines.append("|:----|:---:|")
        for node, t in sorted(times.items()):
            lines.append(f"| {node:>16s} | {t:.2f}s |")
        lines.append("")
    
    lines.append("## 分析")
    lines.append("_待补充_")
    lines.append("")
    lines.append("## 发现")
    lines.append("_待补充_")
    lines.append("")
    lines.append("## 下一步")
    lines.append("- [ ] 待补充")
    lines.append("")
    
    content = "\n".join(lines)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"[实验日志] 已保存: {file_path}")
    
    if acc is not None:
        print(f"  总体准确率: {acc:.4f}")
    if layers:
        for node, acc_val in sorted(layers.items()):
            print(f"  {node:>18s}: {acc_val:.4f}")
    
    return file_path


def _parse_layers(arg_str):
    """解析 --layers 的 JSON 字符串"""
    if not arg_str:
        return None
    try:
        return json.loads(arg_str)
    except json.JSONDecodeError as e:
        print(f"[错误] 无法解析 --layers 参数: {e}")
        return None


def _parse_json_file(path):
    """读取对比实验的 JSON 文件"""
    full_path = os.path.join(LOG_DIR, path)
    if not os.path.exists(full_path):
        full_path = path
    if os.path.exists(full_path):
        try:
            with open(full_path) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"[警告] 无法读取对比文件 {full_path}: {e}")
    return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='生成实验日志')
    parser.add_argument('--name', '-n', required=True, help='实验名称')
    parser.add_argument('--desc', '-d', default='', help='实验描述')
    parser.add_argument('--acc', type=float, default=None, help='总体准确率（手动传入）')
    parser.add_argument('--f1', type=float, default=None, help='总体F1（手动传入）')
    parser.add_argument('--time', type=float, default=None, help='训练时间秒数（手动传入）')
    parser.add_argument('--layers', type=str, default=None,
                        help='逐层准确率JSON，如 \'{"digital_psk": 0.81}\'')
    parser.add_argument('--before', type=str, default=None,
                        help='对比的旧实验日志文件路径或名称')
    args = parser.parse_args()
    
    before_data = None
    if args.before:
        before_data = _parse_json_file(args.before)
    
    layers = _parse_layers(args.layers)
    
    generate_log(
        name=args.name,
        desc=args.desc,
        acc=args.acc,
        f1=args.f1,
        train_time=args.time,
        layers=layers,
        before_data=before_data,
    )
