"""
SVM 分类器封装模块

基于 scikit-learn 的 SVC 实现，支持：
  - RBF 核 SVM 训练
  - GridSearchCV 自动超参数搜索
  - 模型保存/加载（joblib）
  - 训练/预测/评估一体化接口
"""

import os

import joblib
import numpy as np
from typing import Dict, List, Optional, Tuple, Union

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class SVMClassifier:
    """
    SVM 分类器封装

    使用 RBF 核的 SVC，自动做特征标准化。
    支持 GridSearchCV 自动调参。
    """

    def __init__(
        self,
        kernel: str = 'rbf',
        C: float = 1.0,
        gamma: Union[str, float] = 'scale',
        class_weight: Optional[str] = 'balanced',
        random_state: int = 42,
        verbose: bool = True,
    ):
        """
        初始化 SVM 分类器

        参数
        ----------
        kernel : str, default='rbf'
            SVM 核函数类型
        C : float, default=1.0
            正则化参数
        gamma : str or float, default='scale'
            RBF 核的 gamma 参数
        class_weight : str or None, default='balanced'
            类别权重，'balanced' 自动平衡样本量
        random_state : int, default=42
            随机种子
        verbose : bool, default=True
            是否打印训练过程信息
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight
        self.random_state = random_state
        self.verbose = verbose

        self.scaler = StandardScaler()
        self.svm = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            class_weight=class_weight,
            random_state=random_state,
            probability=False,
            verbose=verbose,
        )
        self.classes_: Optional[np.ndarray] = None
        self.is_trained = False
        self.best_params_: Optional[Dict] = None
        self.cv_results_: Optional[Dict] = None

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        do_grid_search: bool = False,
        param_grid: Optional[Dict] = None,
        cv_folds: int = 5,
    ) -> 'SVMClassifier':
        """
        训练 SVM 模型

        参数
        ----------
        X_train : np.ndarray, shape (n_samples, n_features)
            训练样本特征
        y_train : np.ndarray, shape (n_samples,)
            训练标签
        do_grid_search : bool, default=False
            是否执行 GridSearchCV 自动调参
        param_grid : dict or None, default=None
            超参数搜索空间，为 None 时使用默认搜索空间
        cv_folds : int, default=5
            交叉验证折数

        返回
        -------
        self : SVMClassifier
            训练后的分类器
        """
        if X_train.ndim != 2:
            raise ValueError(f"X_train 应为 2 维数组，当前形状：{X_train.shape}")

        n_samples, n_features = X_train.shape
        if self.verbose:
            print(f"[SVM] 训练样本数：{n_samples}，特征维度：{n_features}")
            print(f"[SVM] 类别数：{len(np.unique(y_train))}")
            print(f"[SVM] 类别分布：{dict(zip(*np.unique(y_train, return_counts=True)))}")

        # 特征标准化
        X_train_scaled = self.scaler.fit_transform(X_train)

        if do_grid_search:
            self._grid_search(X_train_scaled, y_train, param_grid, cv_folds)
        else:
            self.svm.fit(X_train_scaled, y_train)

        self.classes_ = self.svm.classes_
        self.is_trained = True

        if self.verbose:
            train_acc = self.svm.score(X_train_scaled, y_train)
            print(f"[SVM] 训练集准确率：{train_acc:.4f}")

        return self

    def _grid_search(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        param_grid: Optional[Dict] = None,
        cv_folds: int = 5,
    ):
        """
        执行 GridSearchCV 自动调参

        参数
        ----------
        X_train : np.ndarray
            标准化后的训练特征
        y_train : np.ndarray
            训练标签
        param_grid : dict or None
            超参数搜索空间
        cv_folds : int
            交叉验证折数
        """
        if param_grid is None:
            # 默认搜索空间（覆盖常用范围）
            param_grid = {
                'C': [0.1, 1.0, 10, 100],
                'gamma': ['scale', 'auto', 0.01, 0.1, 1.0],
            }

        # n_jobs 只影响并行度，不影响数据/网格/CV/seed。默认保持旧行为 -1；
        # 资源不足时可用 SVM_GRID_N_JOBS 限制 loky worker 数。
        n_jobs = int(os.environ.get('SVM_GRID_N_JOBS', '-1'))
        if self.verbose:
            print(f"[SVM] 开始 GridSearchCV，参数空间：{param_grid}")
            print(f"[SVM] 交叉验证折数：{cv_folds}, n_jobs={n_jobs}")

        # 用 StratifiedKFold 保证各类别比例一致
        cv = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=self.random_state,
        )

        grid_search = GridSearchCV(
            estimator=SVC(
                kernel=self.kernel,
                class_weight=self.class_weight,
                random_state=self.random_state,
            ),
            param_grid=param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=n_jobs,
            verbose=1 if self.verbose else 0,
        )

        grid_search.fit(X_train, y_train)

        self.svm = grid_search.best_estimator_
        self.best_params_ = grid_search.best_params_
        self.cv_results_ = grid_search.cv_results_

        if self.verbose:
            print(f"[SVM] 最优参数：{self.best_params_}")
            print(f"[SVM] 最优交叉验证分数：{grid_search.best_score_:.4f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测类别

        参数
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            待预测样本特征

        返回
        -------
        y_pred : np.ndarray, shape (n_samples,)
            预测标签
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train()")

        X_scaled = self.scaler.transform(X)
        return self.svm.predict(X_scaled)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, float]:
        """
        评估模型在测试集上的性能

        参数
        ----------
        X_test : np.ndarray, shape (n_samples, n_features)
            测试样本特征
        y_test : np.ndarray, shape (n_samples,)
            测试标签

        返回
        -------
        metrics : dict
            包含准确率的评估结果字典
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train()")

        X_test_scaled = self.scaler.transform(X_test)
        accuracy = self.svm.score(X_test_scaled, y_test)

        metrics = {
            'accuracy': float(accuracy),
            'test_samples': len(y_test),
        }

        if self.verbose:
            print(f"[SVM] 测试准确率：{accuracy:.4f}")

        return metrics

    def save(self, filepath: str) -> str:
        """
        保存模型到文件

        参数
        ----------
        filepath : str
            保存路径（建议 .joblib 格式）

        返回
        -------
        filepath : str
            实际保存的路径
        """
        if not filepath.endswith('.joblib'):
            filepath += '.joblib'

        model_data = {
            'scaler': self.scaler,
            'svm': self.svm,
            'classes_': self.classes_,
            'is_trained': self.is_trained,
            'best_params_': self.best_params_,
            'kernel': self.kernel,
            'C': self.C,
            'gamma': self.gamma,
        }

        joblib.dump(model_data, filepath)
        if self.verbose:
            print(f"[SVM] 模型已保存至：{filepath}")

        return filepath

    @classmethod
    def load(cls, filepath: str) -> 'SVMClassifier':
        """
        从文件加载模型

        参数
        ----------
        filepath : str
            模型文件路径（.joblib）

        返回
        -------
        classifier : SVMClassifier
            加载后的分类器
        """
        model_data = joblib.load(filepath)

        classifier = cls(
            kernel=model_data.get('kernel', 'rbf'),
            C=model_data.get('C', 1.0),
            gamma=model_data.get('gamma', 'scale'),
            verbose=False,
        )
        classifier.scaler = model_data['scaler']
        classifier.svm = model_data['svm']
        classifier.classes_ = model_data.get('classes_')
        classifier.is_trained = model_data.get('is_trained', True)
        classifier.best_params_ = model_data.get('best_params_')

        print(f"[SVM] 模型已从 {filepath} 加载")

        return classifier
