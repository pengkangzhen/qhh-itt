
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from functools import partial


# 记录染色体，每一代，fitness, 是否违反时间窗
from itt.algorithm import solution
from itt.instance import config
from itt.instance.instance import Task


# 并行计算阈值
_PARALLEL_TASK_THRESHOLD = 100  # 任务数阈值
_PARALLEL_POP_THRESHOLD = 50    # 种群大小阈值


def _calc_fitness_worker(chromo, tasks, trains):
    """
    工作进程函数：计算单个染色体的适应度

    注意：必须是全局函数以支持pickle序列化
    """
    return calc_fitness(chromo, tasks, trains)


def calculate_population_fitness(population: np.ndarray, tasks: [], trains=None) -> []:
    """
    统一的种群适应度计算（自动选择串行/并行）

    根据算例规模自动选择最优计算方式：
    - 大规模算例（任务数>100且种群>50）：使用并行计算
    - 小规模算例：使用串行计算（避免进程开销）
    """
    num_tasks = len(tasks)
    pop_size = population.shape[0]

    # 条件判断：只对大规模算例使用并行
    if num_tasks > _PARALLEL_TASK_THRESHOLD and pop_size > _PARALLEL_POP_THRESHOLD:
        return _calculate_population_fitness_parallel(population, tasks, trains)
    else:
        return _calculate_population_fitness_serial(population, tasks, trains)


def _calculate_population_fitness_serial(population: np.ndarray, tasks: [], trains=None) -> []:
    """串行计算种群适应度"""
    pop_size = population.shape[0]
    f = [calc_fitness(population[i], tasks, trains) for i in range(pop_size)]
    return f


def _calculate_population_fitness_parallel(population: np.ndarray, tasks: [], trains=None) -> []:
    """
    并行计算种群适应度

    使用多进程并行计算种群中所有个体的适应度

    预期加速：4-10倍（取决于CPU核心数）
    """
    pop_size = population.shape[0]

    # 确定工作进程数
    num_workers = min(os.cpu_count(), pop_size)

    # 准备参数列表
    args_list = [(population[i], tasks, trains) for i in range(pop_size)]

    # 并行执行
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        fitness = list(executor.map(_calc_fitness_worker, args_list))

    return fitness


def calc_empty_movement(chromo, tasks):
    paths: [[]] = solution.decode(chromo, len(tasks))
    total_em = 0
    for path in paths:
        if not path: continue
        t = 0
        for i in range(len(path) - 1):
            prev: Task = tasks[path[i]]
            next: Task = tasks[path[i + 1]]
            t = prev.release_time if t < prev.release_time else t
            t += config.time(prev.origin, prev.destination)
            em = config.time(prev.destination, next.origin)
            total_em += em
    return total_em


def calc_numof_tw(chromo, tasks):
    paths: [[]] = solution.decode(chromo, len(tasks))
    num = 0
    for path in paths:
        if not path: continue
        for i in range(len(path) - 1):
            prev: Task = tasks[path[i]]
            next: Task = tasks[path[i + 1]]
            if prev.release_time > next.due_time:
                num += len(path) - 1
    return num


def calc_delay_time(chromo, tasks):
    paths: [[]] = solution.decode(chromo, len(tasks))
    total_delay_time = 0
    for path in paths:
        if not path: continue
        t = 0
        for i in range(len(path) - 1):
            prev: Task = tasks[path[i]]
            next: Task = tasks[path[i + 1]]

            t = prev.release_time if t < prev.release_time else t
            t += config.time(prev.origin, prev.destination)
            delay_time = t - prev.due_time
            if delay_time > 0:
                total_delay_time += delay_time
            t += config.time(prev.destination, next.origin)
        last = tasks[path[len(path) - 1]]

        t = last.release_time if t < last.release_time else t
        t += config.time(last.origin, last.destination)
        delay_time = t - last.due_time
        if delay_time > 0:
            total_delay_time += delay_time
    return total_delay_time


def calc_unbalanced_truck(chromo, tasks):
    paths: [[]] = solution.decode(chromo, len(tasks))
    sizeof_path = [len(path) for path in paths]
    max_len = np.max(sizeof_path)
    min_len = np.min(sizeof_path)
    truck_unbalanced_num = max_len - min_len
    return truck_unbalanced_num


def _helper(path, tasks):
    delay_cost = 0
    t = 0
    for i in range(len(path) - 1):
        prev: Task = tasks[path[i]]
        next: Task = tasks[path[i + 1]]

        if t < prev.release_time:
            t = prev.release_time
        t += config.time(prev.origin, prev.destination)
        delay_time = t - prev.due_time
        if delay_time > 0:
            delay_cost += delay_time * prev.container_num
        t += config.time(prev.destination, next.origin)
    last = tasks[path[len(path) - 1]]
    if t < last.release_time:
        t = last.release_time
    t += config.time(last.origin, last.destination)
    delay_time = t - last.due_time
    if delay_time > 0:
        delay_cost += (delay_time * last.container_num)
    return delay_cost


def delay_cost(chromosome, tasks):
    paths = solution.decode(chromosome, len(tasks))
    delay_cost = 0
    for path in paths:
        if not path: continue
        delay_cost += _helper(path, tasks)
    return delay_cost * config.DELTA


def truck_transport_cost(chromosome, tasks):
    paths = solution.decode(chromosome, len(tasks))
    truck_transport_time = 0
    t = 0
    for path in paths:
        if not path: continue  # path==[]?
        for i in range(len(path) - 1):
            prev: Task = tasks[path[i]]
            next: Task = tasks[path[i + 1]]
            t = prev.release_time if t < prev.release_time else t
            t += config.time(prev.origin,
                              prev.destination) + config.time(prev.destination,
                                                               next.origin)
        last: Task = tasks[path[len(path) - 1]]
        t += config.time(last.origin, last.destination)
    truck_transport_time = t
    return truck_transport_time * config.ITT_TRUCK_COST


def calc_fitness(chromo, tasks, trains=None):
    """
    统一的适应度计算函数

    自动检测是否有铁路，使用不同的权重：
    - 无铁路 (small 算例): 0.8*F2 + 0.2*F1 + 1
    - 有铁路 (large 算例): 0.2*F1 + 0.3*F2 + 0.1*F3 + 0.4*F4

    Args:
        chromo: 染色体
        tasks: 任务列表
        trains: 列车字典（可选，无铁路时为 None 或空字典）

    Returns:
        fitness: 适应度值
    """
    from itt.algorithm import objective

    num = calc_numof_tw(chromo, tasks)
    if num != 0:
        return 1e-5  # 时间窗违反，给予极低适应度

    # 检测是否有铁路
    has_railway = trains is not None and len(trains) > 0

    if has_railway:
        # 有铁路情况：使用 Objective 统一计算（避免重复解码）
        obj = objective.Objective(tasks, trains)
        F1, F2, F3, F4, OBJ = obj.calculate_obj(chromo)
        val = 0.2 * F1 + 0.3 * F2 + 0.1 * F3 + 0.4 * F4
    else:
        # 无铁路情况：只计算 F1, F2
        expr1 = truck_transport_cost(chromo, tasks)
        expr2 = delay_cost(chromo, tasks)
        val = 0.8 * expr2 + 0.2 * expr1 + 1

    fit = 1 / val
    return fit
