"""
评估指标模块

提供分类评估的完整指标计算和可视化：
  - 混淆矩阵（含热力图）
  - 各类别的精度、召回、F1 分数
  - 准确率
  - 按 SNR 分层的评估
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互后端，避免 GUI 依赖
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


class Evaluator:
    """
    分类评估器

    封装标准评估指标和可视化功能。
    """

    def __init__(
        self,
        class_names: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (10, 8),
        dpi: int = 150,
    ):
        """
        初始化评估器

        参数
        ----------
        class_names : list[str] or None
            类别名称列表
        figsize : tuple, default=(10, 8)
            图表尺寸
        dpi : int, default=150
            图表分辨率
        """
        self.class_names = class_names
        self.figsize = figsize
        self.dpi = dpi

        # 设置 matplotlib 中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict:
        """
        计算所有评估指标

        参数
        ----------
        y_true : np.ndarray
            真实标签
        y_pred : np.ndarray
            预测标签

        返回
        -------
        metrics : dict
            包含以下键：'accuracy', 'precision', 'recall', 'f1',
            'precision_per_class', 'recall_per_class', 'f1_per_class',
            'confusion_matrix', 'classification_report'
        """
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        # 各类别指标
        precision_per_class = precision_score(
            y_true, y_pred, average=None, zero_division=0
        )
        recall_per_class = recall_score(
            y_true, y_pred, average=None, zero_division=0
        )
        f1_per_class = f1_score(
            y_true, y_pred, average=None, zero_division=0
        )

        cm = confusion_matrix(y_true, y_pred)

        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            zero_division=0,
        )

        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'precision_per_class': precision_per_class.tolist(),
            'recall_per_class': recall_per_class.tolist(),
            'f1_per_class': f1_per_class.tolist(),
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
        }

        return metrics

    def print_metrics(self, metrics: Dict):
        """
        打印评估指标

        参数
        ----------
        metrics : dict
            compute_metrics 的返回结果
        """
        print("=" * 60)
        print("分类评估结果")
        print("=" * 60)
        print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f}")
        print(f"精度 (Precision):   {metrics['precision']:.4f}")
        print(f"召回 (Recall):      {metrics['recall']:.4f}")
        print(f"F1 分数:            {metrics['f1']:.4f}")
        print("-" * 60)
        print("各类别 F1 分数：")
        if self.class_names:
            for i, (name, f1) in enumerate(zip(self.class_names, metrics['f1_per_class'])):
                print(f"  {name:>8s}: {f1:.4f}")
        print("-" * 60)
        print("\n详细分类报告：")
        print(metrics['classification_report'])

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None,
        normalize: bool = True,
        title: str = '混淆矩阵',
    ) -> plt.Figure:
        """
        绘制混淆矩阵热力图

        参数
        ----------
        y_true : np.ndarray
            真实标签
        y_pred : np.ndarray
            预测标签
        save_path : str or None
            图片保存路径
        normalize : bool, default=True
            是否归一化为百分比
        title : str, default='混淆矩阵'
            图表标题

        返回
        -------
        fig : matplotlib.Figure
            图表对象
        """
        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm_normalized = cm.astype('float') / (
                cm.sum(axis=1, keepdims=True) + 1e-12
            )
            fmt = '.2f'
            cmap = 'Blues'
            annot_kws = {'fontsize': 8}
        else:
            cm_normalized = cm
            fmt = 'd'
            cmap = 'Blues'
            annot_kws = {'fontsize': 8}

        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax,
            cbar_kws={'shrink': 0.8},
            annot_kws=annot_kws,
        )

        ax.set_xlabel('预测标签', fontsize=12)
        ax.set_ylabel('真实标签', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # 旋转标签
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, bbox_inches='tight', dpi=self.dpi)
            print(f"[评估] 混淆矩阵已保存至：{save_path}")

        return fig

    def plot_accuracy_vs_snr(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        snrs: np.ndarray,
        save_path: Optional[str] = None,
        title: str = '不同信噪比下的分类准确率',
    ) -> plt.Figure:
        """
        绘制准确率随 SNR 变化的曲线

        参数
        ----------
        y_true : np.ndarray
            真实标签
        y_pred : np.ndarray
            预测标签
        snrs : np.ndarray
            每个样本对应的 SNR 值
        save_path : str or None
            图片保存路径
        title : str, default='不同信噪比下的分类准确率'
            图表标题

        返回
        -------
        fig : matplotlib.Figure
            图表对象
        """
        unique_snrs = np.sort(np.unique(snrs))
        accuracies = []

        for snr in unique_snrs:
            mask = (np.abs(snrs - snr) < 0.5)
            if np.sum(mask) > 0:
                acc = accuracy_score(y_true[mask], y_pred[mask])
                accuracies.append(acc)
            else:
                accuracies.append(0.0)

        fig, ax = plt.subplots(figsize=(10, 6), dpi=self.dpi)

        ax.plot(unique_snrs, accuracies, 'o-', linewidth=2, markersize=6, color='#2196F3')
        ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.5, label='80% 基准线')
        ax.axhline(y=0.9, color='green', linestyle='--', alpha=0.5, label='90% 基准线')

        ax.set_xlabel('信噪比 (dB)', fontsize=12)
        ax.set_ylabel('准确率', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, bbox_inches='tight', dpi=self.dpi)
            print(f"[评估] SNR 准确率曲线已保存至：{save_path}")

        return fig

    def evaluate_at_snr(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        snrs: np.ndarray,
        target_snr: int,
    ) -> Dict:
        """
        评估特定 SNR 下的分类性能

        参数
        ----------
        y_true : np.ndarray
            真实标签
        y_pred : np.ndarray
            预测标签
        snrs : np.ndarray
            每个样本对应的 SNR 值
        target_snr : int
            目标 SNR

        返回
        -------
        metrics : dict
            该 SNR 下的评估指标
        """
        mask = (np.abs(snrs - target_snr) < 0.5)
        if np.sum(mask) == 0:
            print(f"[评估] 警告：SNR={target_snr}dB 下无样本")
            return {'accuracy': 0.0}

        return self.compute_metrics(y_true[mask], y_pred[mask])
