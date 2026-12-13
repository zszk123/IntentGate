"""ch10 推理纯函数:阈值应用与空标签兜底。evaluate 与 serve 共用,行为不许分叉。
轻依赖(仅 numpy 与纯 Python 术语表),serve 的 ONNX 轻运行时可安全 import。"""
import numpy as np

from app.core.taxonomy import TOPIC_NAMES


def resolve_threshold(config: dict) -> float | np.ndarray:
    """读取全局阈值与可选逐类覆盖;无覆盖时保留标量配置和原有行为。"""
    base = float(config["threshold"])
    overrides = config.get("class_thresholds", {})
    unknown = set(overrides).difference(TOPIC_NAMES)
    if unknown:
        raise ValueError(f"未知类目阈值: {sorted(unknown)}")
    if not overrides:
        return base
    return np.array([float(overrides.get(name, base)) for name in TOPIC_NAMES], dtype=float)


def apply_threshold(probs: np.ndarray, threshold: float | np.ndarray) -> np.ndarray:
    """sigmoid 概率 → 0/1 多标签矩阵:过线即命中;某行全不过线取最高分兜底,不产出空标签。"""
    preds = (probs >= threshold).astype(int)
    for r in range(len(preds)):
        if preds[r].sum() == 0:
            preds[r][probs[r].argmax()] = 1
    return preds
