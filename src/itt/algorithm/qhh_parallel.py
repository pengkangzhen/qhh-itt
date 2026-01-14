"""
并行化QHH算法实现
使用多进程替代多线程，避免GIL限制
"""
import copy
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from itt.algorithm import solution, eval_func, response_mechanism
from itt.algorithm.algo import Algo
from itt.algorithm.q_learning import Q_Learning
from itt.instance.instance import Instance
from itt.result.result import Result


# 全局函数（用于多进程）
def execute_heuristic_worker(args):
    """
    工作进程：执行启发式算法的邻域搜索

    Args:
        args: (heuristic_class, tasks, solution)

    Returns:
        新解
    """
    heuristic_class, tasks, current_solution = args
    heuristic = heuristic_class(tasks)
    return heuristic.neighborhood_search(current_solution)


class ParallelQHH(Algo):
    """并行Q学习超启发式算法"""

    def __init__(self, instance: Instance, config, num_workers=None):
        super().__init__(instance, config)

        self.G = config["max_generations"]
        self.f = config["env_change_freq"]
        self.EP = config.get("EP", os.cpu_count())  # 默认使用所有CPU核心
        self.gamma = config["gamma"]
        self.alpha = config["alpha"]
        self.epsilon = config["epsilon"]
        self.qlearning = Q_Learning(config)

        # 确定工作进程数
        if num_workers is None:
            self.num_workers = min(os.cpu_count(), self.EP)
        else:
            self.num_workers = min(num_workers, self.EP)

        print(f"并行QHH: 使用 {self.num_workers} 个工作进程，EP={self.EP}")

    def run(self) -> Result:
        """运行并行QHH"""
        midRes = []

        # Print header
        if self.number_of_trains == 0:
            print(f"{'Iter':>6} {'Fitness':>10} {'F1':>11} {'F2':>11}")
        else:
            print(f"{'Iter':>6} {'Fitness':>10} {'F1':>11} {'F2':>11} {'F3':>11} {'F4':>11}")

        cur_solution = solution.initialize_chrom(self.tasks, self.number_of_trucks)
        f_cur_solution = eval_func.calc_fitness(cur_solution, self.tasks, self.trains)
        gbest = copy.deepcopy(cur_solution)
        gbestFitness = eval_func.calc_fitness(gbest, self.tasks, self.trains)
        state = 0
        selection_times = np.zeros(len(self.qlearning.action_space), dtype=np.int64)

        for g in range(self.G):

            if self.f != 0 and g % self.f == 0:
                response_mechanism.update_model_params(self.trains)
                cur_solution = response_mechanism.reinitialize(self.tasks, self.number_of_tasks)
                cur_solution = solution.initialize_chrom(self.tasks, self.number_of_trucks)
                f_cur_solution = eval_func.calc_fitness(cur_solution, self.tasks, self.trains)

                gbest = copy.deepcopy(cur_solution)
                gbestFitness = eval_func.calc_fitness(gbest, self.tasks, self.trains)
                state = 0

            action = self.qlearning.select_action(state)
            selection_times[action] += 1

            # 并行执行选中的启发式算法
            f_new_avg = 0.
            newSolution = None
            newSolutionFitness = None
            f_temp = copy.deepcopy(f_cur_solution)
            solution_temp = copy.deepcopy(cur_solution)

            # 准备并行任务
            heuristic_class = self.qlearning.action_space[action]
            tasks_list = [(heuristic_class, self.tasks, cur_solution) for _ in range(self.EP)]

            # 并行执行
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                results = list(executor.map(execute_heuristic_worker, tasks_list))

            # 评估结果
            for new_sol in results:
                newSolutionFitness = eval_func.calc_fitness(new_sol, self.tasks, self.trains)
                f_new_avg += newSolutionFitness
                if newSolutionFitness > f_temp:
                    solution_temp = copy.deepcopy(new_sol)
                    f_temp = newSolutionFitness

            f_new_avg = f_new_avg / self.EP
            propagation = f_cur_solution / f_new_avg

            cur_solution = solution_temp
            f_cur_solution = f_temp

            if f_cur_solution > gbestFitness:
                gbest = copy.deepcopy(cur_solution)
                gbestFitness = f_cur_solution

            nextState = self.getState(propagation)
            reward = self.getReward(self.epsilon, propagation)

            self.qlearning.update_q_table(state, action, reward, nextState)
            state = nextState
            F1, F2, F3, F4, OBJ = self.objective.calculate_obj(gbest)

            midRes.append([gbest, F1, F2, F3, F4, OBJ, state, action, reward])

            # 每 100 代或最后一代打印一次
            if g % 100 == 0 or g == self.G - 1:
                if self.number_of_trains == 0:
                    print(f"{g:>6} {gbestFitness:>10.3f} {F1:>11.3f} {F2:>11.3f}")
                else:
                    print(f"{g:>6} {gbestFitness:>10.3f} {F1:>11.3f} {F2:>11.3f} {F3:>11.3f} {F4:>11.3f}")

        return Result(type(self).__name__, midRes, self.instance, self.config)

    def getState(self, propagation):
        """根据传播比确定状态"""
        if 0 <= propagation < .67:
            next_state = 0
        elif .67 <= propagation < 1.33:
            next_state = 1
        elif propagation >= 1.33:
            next_state = 2
        else:
            raise RuntimeError(propagation, "abnormal state!")
        return next_state

    def getReward(self, epsilon, propagation):
        """计算奖励（简化版）"""
        if propagation <= 1:
            reward = -1
        else:
            reward = 1
        return reward


# 使用示例
if __name__ == "__main__":
    print("并行QHH模块已加载")
    print(f"系统CPU核心数: {os.cpu_count()}")
