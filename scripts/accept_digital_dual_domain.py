#!/usr/bin/env python3
"""使用同一个 IQ 入口验收 RadioML 和跨速率合成波形。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.accept_digital80_package import sha256_file, write_csv, write_json
from scripts.digital80_candidate_entry import build_entry
from src.classification.qam_iq_85 import load_rows_as_iq
from src.digital80 import config as C
from src.digital80.framing import quantize_q15
from src.digital80.generator import derive_seed, generate_recording

ROOT_RESULTS = ROOT / 'results'
SPLIT = ROOT_RESULTS / 'qam85_iq/manifest/split_all13.npz'
FINGERPRINTS = SPLIT.with_name('fingerprints.json')
REGISTRY = ROOT_RESULTS / 'digital80/config/final_registry.json'
ORIGINAL = ROOT_RESULTS / 'digital80_acceptance/frozen_epoch7_raw_v2/formal_summary.json'
PREREGISTRATION = ROOT_RESULTS / 'digital_dual_domain/acceptance_protocol.json'
TRAIN_DATA = ROOT_RESULTS / 'digital80_remediation/dataset'
RML_DATA = Path('E:/datasets/GOLD_XYZ_OSC.0001_1024.hdf5')
Q15_FULL_SCALE = int(C.Q15_FULL_SCALE)
RML_Q15_PEAK = 0.9
NEW_RECORDING_INDEX_OFFSET = 820_000
ANALOG = ('AM-DSB-WC', 'FM')
EXPECTED_COUNTS = {'digital': 2112, 'controls': 192}
RML_COUNTS = {'train': 20020, 'val': 2860, 'test': 5720}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def array_hash(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def register_protocol():
    """先登记留出条件与种子移动量，此处只读行号和既有登记表。"""
    registry = read_json(REGISTRY)
    with np.load(SPLIT, allow_pickle=False) as split:
        row_ids = {name: split[name + '_row_ids'] for name in RML_COUNTS}
    for name, rows in row_ids.items():
        if len(rows) != RML_COUNTS[name] or np.any(np.diff(rows) <= 0):
            raise ValueError(f'RadioML {name} 行号不符合基准协议')
    if len(np.unique(np.concatenate(tuple(row_ids.values())))) != sum(RML_COUNTS.values()):
        raise ValueError('RadioML 划分之间存在重复行')

    conditions = list(registry['condition_defs'].values())
    train_seeds = set()
    for split in ('train', 'val'):
        rows = read_json(TRAIN_DATA / f'{split}_manifest.json')['recordings']
        for key in ('fs_hz', 'rs_hz', 'rho'):
            if {row[key] for row in rows}.intersection(cond[key] for cond in conditions):
                raise ValueError(f'新模型合成 {split} 与终验条件的 {key} 重合')
        train_seeds.update(row['seed_symbols'] for row in rows)

    fresh_seeds = []
    for kind, count in EXPECTED_COUNTS.items():
        plan = registry['recording_plan'][kind]
        if len(plan) * C.N_WINDOWS_PER_RECORDING != count:
            raise ValueError(f'{kind} 终验分母不符')
        for row in plan:
            seed_args = ('final', row['condition_id'], row['class_name'], row['snr_db'])
            fresh_seeds.append(derive_seed(
                *seed_args, row['recording_index'] + NEW_RECORDING_INDEX_OFFSET, 'symbols'))
            train_seeds.add(derive_seed(*seed_args, row['recording_index'], 'symbols'))
    if len(set(fresh_seeds)) != len(fresh_seeds) or train_seeds.intersection(fresh_seeds):
        raise ValueError('新录波种子出现重合')

    return {
        'schema': 'digital_dual_domain.acceptance_protocol.v1',
        'threshold': {'rml_min_accuracy': 0.8, 'multirate_strictly_above': 0.8},
        'rml_counts': RML_COUNTS,
        'rml_row_ids_sha256': {name: array_hash(rows) for name, rows in row_ids.items()},
        'rml_split_sha256': sha256_file(SPLIT),
        'rml_fingerprints_sha256': sha256_file(FINGERPRINTS),
        'rml_q15_peak_when_attenuated': RML_Q15_PEAK,
        'multirate_registry_sha256': sha256_file(REGISTRY),
        'previous_formal_summary_sha256': sha256_file(ORIGINAL),
        'multirate_conditions': registry['condition_defs'],
        'fresh_recording_index_offset': NEW_RECORDING_INDEX_OFFSET,
        'fresh_recording_seeds_sha256': array_hash(np.array(fresh_seeds, dtype='<u4')),
        'multirate_counts': EXPECTED_COUNTS,
    }


def to_q15(frames):
    if not np.isfinite(frames).all():
        raise ValueError('RadioML 波形存在非有限值')
    # 统一衰减 I 和 Q，保持相位、相对幅度和时间网格。
    peak = np.max(np.abs(frames), axis=(1, 2), keepdims=True)
    gain = np.float32(RML_Q15_PEAK) / np.maximum(peak, np.float32(RML_Q15_PEAK))
    scaled = np.rint(frames * gain * Q15_FULL_SCALE)
    if np.max(scaled) > 32767 or np.min(scaled) < -32768:
        raise ValueError('RadioML Q15 转换发生削顶')
    return scaled.astype(np.int16), gain.reshape(-1)


def accuracy(correct):
    return {'n': len(correct), 'correct': int(np.count_nonzero(correct)),
            'accuracy': float(np.mean(correct))}


def score(entry, frames, truth, rows, output_dir, kind, int16=None):
    detail = entry.predict_detailed(frames)
    predicted = np.asarray(detail['final_pred'])
    vocabulary = np.asarray(entry.modulation_types)
    if (predicted.shape != truth.shape or len(frames) != len(rows)
            or np.any(predicted < 0) or np.any(predicted >= len(vocabulary))):
        raise ValueError(f'{kind} 预测缺失或类别索引越界')
    correct = predicted == truth
    true_names = vocabulary[truth]
    pred_names = vocabulary[predicted]
    digital = ~np.isin(true_names, ANALOG)
    root = detail['node_child_pred']['root']
    hybrid = detail['hybrid']['digital_qam']
    amp = np.asarray(hybrid['branch']) == 'amplitude'
    iq_names = np.asarray(hybrid['iq_names'])
    scores = {
        **accuracy(correct),
        'by_class': {str(name): accuracy(correct[true_names == name])
                     for name in np.unique(true_names)},
        'false_digital': int(np.count_nonzero((root == 1) & ~digital)),
        'false_analog': int(np.count_nonzero((root == 0) & digital)),
        'qam_amplitude_routed': int(amp.sum()),
        'qam_amplitude_corrected': int(np.count_nonzero(amp & correct & (iq_names != true_names))),
        'qam_amplitude_new_errors': int(np.count_nonzero(amp & ~correct & (iq_names == true_names))),
    }
    if digital.any():
        scores['digital'] = accuracy(correct[digital])
    condition = np.array([row.get('condition', '') for row in rows])
    if condition[0]:
        scores['by_condition'] = {str(name): accuracy(correct[condition == name])
                                  for name in np.unique(condition)}
    for i, row in enumerate(rows):
        row.update(class_name=true_names[i], pred_name=pred_names[i], correct=bool(correct[i]),
                   root_digital=bool(root[i]), qam_branch=hybrid['branch'][i],
                   qam_iq_name=iq_names[i], input_sha256=array_hash(frames[i]))
    csv_path = output_dir / f'{kind}_per_window.csv'
    write_csv(csv_path, rows, list(rows[0]))
    scores['csv'] = {'path': str(csv_path), 'sha256': sha256_file(csv_path)}

    if int16 is not None:
        path = output_dir / f'{kind}_vectors.npz'
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as file:
            np.savez(file, iq_int16=int16, class_name=true_names, pred_name=pred_names,
                     q15_full_scale=Q15_FULL_SCALE, valid=np.ones(len(truth), dtype=bool))
        temp.replace(path)
        scores['vectors'] = {'path': str(path), 'sha256': sha256_file(path), 'n': len(truth),
                             'is_control': not bool(digital.any())}
    return scores


def rml_dataset(split, vocabulary, data_path, smoke):
    with np.load(SPLIT, allow_pickle=False) as manifest:
        classes = manifest['modulation_types']
        labels = np.array([vocabulary.index(name) for name in classes])
        indexes = manifest[split + '_row_ids']
        truth = labels[manifest[split + '_y13']]
        snr = manifest[split + '_snr']
    if smoke:
        picks = np.sort(np.unique(truth, return_index=True)[1])
        indexes, truth, snr = indexes[picks], truth[picks], snr[picks]
    frames = load_rows_as_iq(str(data_path), indexes)
    raw_digest = array_hash(frames.transpose(0, 2, 1))
    if not smoke:
        expected = read_json(FINGERPRINTS)['all13'][split]
        if raw_digest != expected['x_raw_sha256'] or array_hash(indexes) != expected['row_ids_sha256']:
            raise ValueError(f'RadioML {split} 波形或行号与固定基准不符')
    rows = [{'row_id': int(row), 'snr_db': float(db)} for row, db in zip(indexes, snr)]
    return frames, truth, rows


def multirate_dataset(kind, vocabulary, mode):
    registry = read_json(REGISTRY)
    if mode == 'original':
        directions = read_json(ORIGINAL)['package_vectors'][kind]
        source = Path(directions['path'])
        if sha256_file(source) != directions['sha256']:
            raise ValueError('历史多速率验收向量哈希不匹配')
        with np.load(source, allow_pickle=False) as saved:
            if not saved['valid'].all() or int(saved['q15_full_scale']) != Q15_FULL_SCALE:
                raise ValueError('历史多速率向量不完整')
            int16 = saved['iq_int16']
            truth = np.array([vocabulary.index(name) for name in saved['class_name']])
            rows = [{'original_index': i} for i in range(len(truth))]
    else:
        int16, truth, rows = [], [], []
        plan = registry['recording_plan'][kind]
        if mode == 'smoke':
            plan = [plan[0], plan[-1]]
        for item in plan:
            condition = item['condition_id']
            class_name = item['class_name']
            snr_db = item['snr_db']
            if mode == 'smoke':
                recording_index = 970_000
                condition = C.DEV_CONDITIONS[0]
                parameters = C.RATE_CONDITIONS[condition]
            else:
                recording_index = item['recording_index'] + NEW_RECORDING_INDEX_OFFSET
                parameters = registry['condition_defs'][condition]
            recording = generate_recording(
                split='dev' if mode == 'smoke' else 'final', condition_id=condition,
                condition=parameters, class_name=class_name, snr_db=snr_db,
                recording_index=recording_index, allow_final=mode == 'fresh')
            quantized = quantize_q15(recording['x'])
            if quantized['stats']['clip_total'] or quantized['int16'].shape != (2, C.N_SAMPLES_PER_RECORDING):
                raise ValueError(f'合成录波 {item["recording_id"]} 存在削顶或采样数错误')
            windows = quantized['int16'].reshape(2, -1, C.FRAME_LEN).transpose(1, 0, 2)
            int16.extend(windows)
            truth.extend([vocabulary.index(class_name)] * len(windows))
            rows.extend({'condition': condition, 'snr_db': snr_db, 'recording_index': recording_index,
                         'symbol_seed': recording['meta']['seed_symbols'],
                         'impairment_seed': recording['meta']['seed_impairments'], 'window_index': i}
                        for i in range(len(windows)))
        int16, truth = np.asarray(int16), np.asarray(truth)
    if (int16.dtype != np.int16 or int16.shape != (len(truth), 2, C.FRAME_LEN)
            or (mode != 'smoke' and len(truth) != EXPECTED_COUNTS[kind])):
        raise ValueError(f'多速率 {kind} {mode} 输入形状或分母错误')
    return np.ascontiguousarray(int16), truth, rows


def score_job(job, args):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=1, user_api='blas'):
        entry = build_entry(model_dir=str(args.model_dir), device='cpu', frontend='raw',
                            require_manifest=not args.smoke, expected_checkpoint_sha256=args.model_sha256)
        vocabulary = entry.modulation_types
        print(f'正在评分 {job}', flush=True)
        if job.startswith('rml_'):
            split, encoding = job.split('_')[1:]
            frames, truth, rows = rml_dataset(split, vocabulary, args.data_path, args.smoke)
            int16 = None
            if encoding == 'q15':
                int16, gains = to_q15(frames)
                frames = int16.astype(np.float32) / Q15_FULL_SCALE
                for row, gain in zip(rows, gains):
                    row['q15_gain'] = float(gain)
            summary = score(entry, frames, truth, rows, args.output_dir, job, int16=int16)
        else:
            mode, kind = job.split('_')[1:]
            int16, truth, rows = multirate_dataset(kind, vocabulary, mode)
            frames = int16.astype(np.float32) / Q15_FULL_SCALE
            summary = score(entry, frames, truth, rows, args.output_dir, job, int16=int16)
        write_json(args.output_dir / f'{job}.json', summary)
        print(f'{job}: {summary["correct"]}/{summary["n"]} = {summary["accuracy"]:.4%}', flush=True)
        return summary


def frozen_sources():
    original = read_json(ORIGINAL)
    freeze = read_json(Path(original['freeze_manifest']['path']))
    paths = list(freeze['source_hashes']) + ['scripts/digital80_candidate_entry.py',
            'scripts/accept_digital80_package.py', str(Path(__file__).relative_to(ROOT))]
    return {name: sha256_file(ROOT / name) for name in sorted(set(paths))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true', help='只登记留出数据，不读验收波形')
    parser.add_argument('--smoke', action='store_true', help='少量验证窗和开发波形冒烟')
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--model-sha256')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--data-path', type=Path, default=RML_DATA)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    protocol = register_protocol()
    if args.register:
        if not PREREGISTRATION.exists():
            write_json(PREREGISTRATION, protocol)
        if read_json(PREREGISTRATION) != protocol:
            raise ValueError('既有预登记数据与当前基准不一致')
        print(PREREGISTRATION)
        return 0
    if not args.model_dir or not args.model_sha256 or not args.output_dir:
        parser.error('需要模型目录、冻结 checkpoint SHA256 及新输出目录')
    if not args.smoke and read_json(PREREGISTRATION) != protocol:
        raise ValueError('预登记数据与当前基准不一致')
    if min(args.workers, args.threads) < 1:
        parser.error('进程与线程数量必须为正数')

    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    entry = build_entry(model_dir=str(args.model_dir), device='cpu', frontend='raw',
                        expected_checkpoint_sha256=args.model_sha256, require_manifest=not args.smoke)
    describe = entry.describe()
    model_files = (Path(describe['checkpoint_path']), Path(describe['config_path']),
                   Path(describe['qam_gate_path']))
    if describe['manifest_path']:
        model_files += (Path(describe['manifest_path']),)
    model = {
        'path': describe['checkpoint_path'], 'sha256': describe['checkpoint_sha256'],
        'artifact_hashes': {path.name: {'path': str(path), 'sha256': sha256_file(path)}
                            for path in model_files},
        'frontend': describe['frontend'], 'device': describe['device'],
        'cache_enabled': describe['cache_enabled'], 'classes': entry.modulation_types,
    }
    if describe['predict_params'] != ['X'] or describe['predict_detailed_params'] != ['X']:
        raise ValueError('正式推理只能接收 IQ')
    del entry

    freeze = {'source_hashes': frozen_sources(), 'protocol': protocol,
              'selected_artifacts': {'model': model}}
    freeze_path = args.output_dir / 'freeze_manifest.json'
    write_json(freeze_path, freeze)
    freeze_sha = sha256_file(freeze_path)
    if args.smoke:
        jobs = ['rml_val_float', 'rml_val_q15', 'mr_smoke_digital', 'mr_smoke_controls']
    else:
        jobs = ['rml_test_q15', 'mr_fresh_digital', 'mr_original_digital', 'rml_val_float',
                'rml_val_q15', 'mr_fresh_controls', 'mr_original_controls']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(score_job, job, args): job for job in jobs}
        reports = {tasks[task]: task.result() for task in as_completed(tasks)}
    if sha256_file(freeze_path) != freeze_sha or frozen_sources() != freeze['source_hashes']:
        raise ValueError('验收期间源码或清单有变化')
    if any(sha256_file(Path(item['path'])) != item['sha256'] for item in model['artifact_hashes'].values()):
        raise ValueError('验收期间冻结权重或配置有变化')
    vectors = {key: value['vectors'] for key, value in reports.items() if 'vectors' in value}
    gates = {} if args.smoke else {
        'rml_val_float': reports['rml_val_float']['accuracy'] >= 0.8,
        'rml_val_q15': reports['rml_val_q15']['accuracy'] >= 0.8,
        'rml_test_q15': reports['rml_test_q15']['accuracy'] >= 0.8,
        'mr_fresh_digital': reports['mr_fresh_digital']['accuracy'] > 0.8,
        'mr_original_digital': reports['mr_original_digital']['accuracy'] > 0.8,
    }
    passed = all(gates.values())
    summary = {'schema': 'digital_dual_domain.acceptance.v1', 'smoke': args.smoke,
               'passed': passed, 'gates': gates, 'model': model, 'reports': reports,
               'freeze_manifest': {'path': str(freeze_path), 'sha256': freeze_sha},
               'package_vectors': vectors}
    write_json(args.output_dir / ('smoke_summary.json' if args.smoke else 'formal_summary.json'), summary)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
