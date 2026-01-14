"""
多式联运优化配置模块

从 JSON 配置文件加载参数和数据，替代原来的 parameters.py 和 network.py。
"""
import json
from pathlib import Path
from typing import Final

import numpy as np


# ==================== 配置文件路径 ====================
CONFIG_PATH = Path(__file__).resolve().parent.parent.parent.parent / "resources" / "config.json"


# ==================== 加载配置 ====================
def _load_config():
    """加载配置文件"""
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


_config = _load_config()


# ==================== 成本参数 ====================
# 单位: €/hour

ROAD_TRAVERSE_COST: Final[float] = _config["cost"]["road_traverse"]
RAILWAY_TRAVERSE_COST: Final[float] = _config["cost"]["railway_traverse"]
ITT_TRUCK_COST: Final[float] = _config["cost"]["truck"]


# ==================== 时间价值参数 ====================
# 单位: 无量纲

VALUE_TIME_OF_CONTAINER: Final[float] = _config["time_value"]["container"]
DELTA: Final[float] = _config["time_value"]["delay_penalty"]


# ==================== 铁路运营参数 ====================
# 单位: 无量纲/百分比

BETA: Final[float] = _config["railway"]["capacity_penalty"]
ETA: Final[float] = _config["railway"]["min_load_ratio"]


# ==================== 规划参数 ====================
# 单位: 分钟

planning_horizon: Final[int] = _config["planning"]["horizon"]


# ==================== 环境变化参数 ====================
# 单位: 无量纲

sigma: Final[float] = _config["environment"]["sigma"]
lb: Final[float] = _config["environment"]["lower_bound"]
ub: Final[float] = _config["environment"]["upper_bound"]


# ==================== 码头配置 ====================
TERMINALS: Final[tuple] = tuple(_config["terminals"]["all"])
MARITIME_TERMINALS: Final[tuple] = tuple(_config["terminals"]["maritime"])
RAILWAY_TERMINALS: Final[tuple] = tuple(_config["terminals"]["railway"])


# ==================== 运输时间矩阵 ====================
# 单位: 分钟

_transport_time_matrix = None


def get_transport_time_matrix() -> np.ndarray:
    """
    获取运输时间矩阵。

    Returns:
        运输时间矩阵 (n x n)
    """
    global _transport_time_matrix

    if _transport_time_matrix is None:
        # 获取项目根目录
        project_root = Path(__file__).resolve().parent.parent.parent.parent
        matrix_path = project_root / _config["data"]["transport_time_matrix"]
        _transport_time_matrix = np.loadtxt(
            matrix_path,
            delimiter=",",
            dtype=np.float64
        )

    return _transport_time_matrix


# 向后兼容：暴露为模块级变量
transport_time = get_transport_time_matrix()


# ==================== 运输时间查询函数 ====================

def travel_time(origin: int, destination: int) -> int:
    """
    获取两个码头之间的运输时间。

    Args:
        origin: 起始码头编号
        destination: 目的码头编号

    Returns:
        运输时间（分钟）
    """
    matrix = get_transport_time_matrix()
    return matrix[origin][destination]


# 向后兼容：别名
time = travel_time


# ==================== 适应度权重配置 ====================
# 单位: 无量纲

FITNESS_WEIGHTS_SMALL: Final[dict] = _config["fitness_weights"]["small"]
FITNESS_WEIGHTS_LARGE: Final[dict] = _config["fitness_weights"]["large"]


def get_fitness_weights(has_railway: bool) -> dict:
    """
    根据是否有铁路返回适应度权重

    Args:
        has_railway: 是否有铁路运输

    Returns:
        权重字典，包含 F1, F2, F3, F4, offset
    """
    return FITNESS_WEIGHTS_LARGE if has_railway else FITNESS_WEIGHTS_SMALL
