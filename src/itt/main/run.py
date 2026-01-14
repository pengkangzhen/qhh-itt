#!/usr/bin/env python3
"""
统一运行脚本 - 支持遗传算法(GA)和Q学习超启发算法(QHH)
"""
import argparse
import datetime
import os
from typing import Dict, Any, Type, List

from itt.algorithm.ga import GeneticAlgorithm
from itt.algorithm.qhh import QHH
from itt.algorithm.algo import Algo
from itt.instance.instance import Instance
from itt.result import figure_plot, result_save
from itt.result.result import Result


# 路径常量
OUTPUT_BASE_DIR = "output"
PROJECT_NAME = "itt"

# 实例文件定义
C11 = "resources/small/30_4_0_tasks.xlsx"
C12 = "resources/small/40_4_0_tasks.xlsx"
C13 = "resources/small/50_4_0_tasks.xlsx"
C14 = "resources/small/70_4_0_tasks.xlsx"
C15 = "resources/small/100_4_0_tasks.xlsx"
C21 = "resources/large/500_20_4_tasks.xlsx"
C22 = "resources/large/700_40_6_tasks.xlsx"
C23 = "resources/large/900_60_8_tasks.xlsx"
C24 = "resources/large/1500_100_12_tasks.xlsx"
C25 = "resources/large/2000_100_12_tasks.xlsx"

# 实例分组
SMALL_INSTANCES: List[str] = [C11, C12, C13, C14, C15]
LARGE_INSTANCES: List[str] = [C21, C22, C23, C24, C25]

# 实例文件映射
INSTANCE_FILES = {
    "c11": C11, "c12": C12, "c13": C13, "c14": C14, "c15": C15,
    "c21": C21, "c22": C22, "c23": C23, "c24": C24, "c25": C25,
    "small": SMALL_INSTANCES,
    "large": LARGE_INSTANCES,
}

# 算法类映射
ALGORITHMS: Dict[str, Type[Algo]] = {
    "ga": GeneticAlgorithm,
    "qhh": QHH,
}

# 遗传算法默认配置
GA_DEFAULT_CONFIG: Dict[str, Any] = {
    "max_generations": 5000,
    "env_change_freq": 0,
    "crossover_prob": 0.8,
    "mutation_prob": 0.2,
    "population_size": 100
}

# QHH算法默认配置
QHH_DEFAULT_CONFIG: Dict[str, Any] = {
    "max_generations": 10000,
    "env_change_freq": 0,
    "EP": 2,
    "gamma": 0.8,
    "alpha": 0.7,
    "epsilon": 0.7,
}


def get_output_path(instance: Instance, algorithm: str) -> str:
    """获取输出路径"""
    current_time = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
    path = f"{OUTPUT_BASE_DIR}/{PROJECT_NAME}/{algorithm}/{instance.numOfTasks}/{current_time}/"
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def get_algorithm_config(algorithm: str, custom_config: Dict[str, Any] = None) -> Dict[str, Any]:
    """获取算法配置"""
    if algorithm == "ga":
        config = GA_DEFAULT_CONFIG.copy()
    elif algorithm == "qhh":
        config = QHH_DEFAULT_CONFIG.copy()
    else:
        raise ValueError(f"未知算法: {algorithm}")

    if custom_config:
        config.update(custom_config)
    return config


def run_algorithm(instance_file: str, algorithm: str, custom_config: Dict[str, Any] = None) -> None:
    """运行算法"""
    try:
        # 创建实例
        instance = Instance(instance_file)
        print(f"运行实例: {instance_file}, 任务数: {instance.numOfTasks}")
        print(f"算法: {algorithm.upper()}")

        # 自动检测并显示运输模式
        if instance.number_of_trains > 0:
            print(f"运输模式: 多式联运 (铁路 + 公路)")
            print(f"列车数量: {instance.number_of_trains}")
        else:
            print(f"运输模式: 纯公路运输")

        # 获取配置（默认 + 自定义）
        config = get_algorithm_config(algorithm, custom_config)

        # 打印配置
        print(f"配置: {config}")

        # 获取输出路径
        path = get_output_path(instance, algorithm)

        # 运行算法
        algo_class = ALGORITHMS[algorithm]
        algo: Algo = algo_class(instance, config)
        result: Result = algo.run()

        # 保存结果
        figure_plot.plot(instance, path, result)
        result_save.save(result, path)
        print(f"结果已保存到: {path}")
        print("完成!")

    except Exception as e:
        print(f"运行出错: {e}")
        raise


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="多式联运优化算法统一运行脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 运行遗传算法
  python run.py --algorithm ga --instance c11

  # 运行QHH算法
  python run.py --algorithm qhh --instance c11

  # 指定迭代次数
  python run.py --algorithm ga --instance c11 --max-generations 5000

  # 运行所有小规模实例
  python run.py --algorithm ga --instance small

  # 查看可用实例
  python run.py --list-instances
        """
    )

    parser.add_argument(
        "--algorithm", "-a",
        type=str,
        choices=["ga", "qhh"],
        default="ga",
        help="选择算法 (默认: ga)"
    )

    parser.add_argument(
        "--instance", "-i",
        type=str,
        default="c11",
        help="实例文件名 (c11-c15 或 small, 默认: c11)"
    )

    parser.add_argument(
        "--max-generations",
        type=int,
        help="最大迭代次数"
    )

    parser.add_argument(
        "--population-size",
        type=int,
        help="种群大小 (仅GA)"
    )

    parser.add_argument(
        "--crossover-prob",
        type=float,
        help="交叉概率 (仅GA)"
    )

    parser.add_argument(
        "--mutation-prob",
        type=float,
        help="变异概率 (仅GA)"
    )

    parser.add_argument(
        "--env-change-freq",
        type=int,
        help="环境变化频率"
    )

    parser.add_argument(
        "--list-instances",
        action="store_true",
        help="列出所有可用实例"
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 列出可用实例
    if args.list_instances:
        print("可用实例:")
        print("\n小规模实例:")
        for name in ["c11", "c12", "c13", "c14", "c15"]:
            print(f"  {name}: {INSTANCE_FILES[name]}")
        print("\n大规模实例:")
        for name in ["c21", "c22", "c23", "c24", "c25"]:
            print(f"  {name}: {INSTANCE_FILES[name]}")
        print("\n批量运行:")
        print(f"  small: {len(SMALL_INSTANCES)} 个小规模实例")
        print(f"  large: {len(LARGE_INSTANCES)} 个大规模实例")
        return

    # 获取实例文件
    instance_key = args.instance
    if instance_key in INSTANCE_FILES:
        instance_file = INSTANCE_FILES[instance_key]
    else:
        print(f"错误: 未知实例 '{instance_key}'")
        print("使用 --list-instances 查看可用实例")
        return

    # 构建自定义配置
    custom_config = {}
    if args.max_generations is not None:
        custom_config["max_generations"] = args.max_generations
    if args.population_size is not None:
        custom_config["population_size"] = args.population_size
    if args.crossover_prob is not None:
        custom_config["crossover_prob"] = args.crossover_prob
    if args.mutation_prob is not None:
        custom_config["mutation_prob"] = args.mutation_prob
    if args.env_change_freq is not None:
        custom_config["env_change_freq"] = args.env_change_freq

    # 运行算法
    algorithm = args.algorithm

    # 如果是 small，运行所有小规模实例
    if instance_key == "small":
        print(f"运行所有小规模实例...\n")
        for i, file in enumerate(instance_file, 1):
            print(f"[{i}/{len(instance_file)}] ", end="")
            run_algorithm(file, algorithm, custom_config if custom_config else None)
            print()
    else:
        run_algorithm(instance_file, algorithm, custom_config if custom_config else None)


if __name__ == "__main__":
    main()
