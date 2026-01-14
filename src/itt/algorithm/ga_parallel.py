"""
并行化遗传算法实现
使用多进程加速适应度计算和交叉变异操作
"""
import copy
import numpy as np
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

from itt.algorithm import eval_func, solution, algo, heuristics
from itt.algorithm.algo import Algo
from itt.instance.instance import Task
from itt.result.result import Result


# 全局函数（用于多进程）
def calc_fitness_worker(chromo, tasks, trains):
    """工作进程：计算单个染色体的适应度"""
    return eval_func.calc_fitness(chromo, tasks, trains)


def neighborhood_search_worker(individual, tasks, heuristic_id):
    """工作进程：对单个个体执行邻域搜索"""
    return heuristics.LLHs[heuristic_id](tasks).neighborhood_search(individual)


class ParallelGeneticAlgorithm(Algo):
    """并行遗传算法"""

    def __init__(self, instance, config, num_workers=None):
        super().__init__(instance, config)
        self.pop_size = config["population_size"]
        self.pc = config["crossover_prob"]
        self.pm = config["mutation_prob"]

        # 确定工作进程数
        if num_workers is None:
            self.num_workers = min(os.cpu_count(), self.pop_size)
        else:
            self.num_workers = min(num_workers, self.pop_size)

        print(f"并行GA: 使用 {self.num_workers} 个工作进程")

    def calculate_population_fitness(self, population, tasks, trains=None):
        """
        并行计算种群适应度

        预期加速: 4-8倍 (取决于CPU核心数)
        """
        # 准备参数
        args_list = [(population[i], tasks, trains) for i in range(self.pop_size)]

        # 并行计算
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            fitness = list(executor.map(calc_fitness_worker, args_list))

        return fitness

    def crossover_parallel(self, pop):
        """并行交叉操作"""
        # 保留最优个体
        elite = pop[0].copy()

        # 准备参数
        heuristic_id = 4  # Shaking
        individuals = pop[1:]
        tasks = self.tasks

        # 并行执行邻域搜索
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            func = partial(neighborhood_search_worker, tasks=tasks, heuristic_id=heuristic_id)
            results = list(executor.map(func, individuals))

        # 重组种群
        pop[0] = elite
        pop[1:] = results

        return pop

    def mutation_parallel(self, pop):
        """并行变异操作"""
        return self.crossover_parallel(pop)

    def selectiveProbability(self, f):
        return [f[i] / np.sum(f) for i in range(self.pop_size)]

    def cumulativeProbability(self, sp):
        cp = np.empty(shape=self.pop_size, dtype=np.float64)
        for i in range(self.pop_size):
            res = 0.0
            for j in range(0, i + 1):
                res += sp[j]
            cp[i] = res
        return cp

    def select(self, f, pop):
        pop_ = copy.deepcopy(pop)
        self.elite_select(f, pop, pop_)
        self.roulette_select(f, pop, pop_)
        return pop_

    def elite_select(self, f, pop, newPop):
        elite = np.argmax(f)
        newPop[0] = copy.deepcopy(pop[elite])

    def roulette_select(self, f, pop, newPop):
        sp = self.selectiveProbability(f)
        cp = self.cumulativeProbability(sp)

        for i in range(1, self.pop_size):
            r = np.random.rand()
            selected = 0
            for j in range(len(cp)):
                if r < cp[j]:
                    selected = j
                    break
            newPop[i] = copy.deepcopy(pop[selected])

    def run(self) -> Result:
        """运行并行GA"""
        midRes = []

        population = solution.initialize_pop(self.tasks, self.number_of_trucks, self.pop_size)

        # 使用并行适应度计算
        fitness = self.calculate_population_fitness(population, self.tasks)

        gbest = population[0]
        print(self.objective.calculate_obj(gbest))
        fbest = eval_func.calc_fitness(gbest, self.tasks, self.trains)

        # Print header
        if self.number_of_trains == 0:
            print(f"{'Iter':>6} {'Fitness':>10} {'F1':>11} {'F2':>11}")
        else:
            print(f"{'Iter':>6} {'Fitness':>10} {'F1':>11} {'F2':>11} {'F3':>11} {'F4':>11}")

        for g in range(self.G):
            # 并行计算适应度
            fitness = self.calculate_population_fitness(population, self.tasks)
            offspring = self.select(fitness, population)

            # 并行交叉和变异
            self.crossover_parallel(offspring)
            self.mutation_parallel(offspring)

            if fbest < eval_func.calc_fitness(offspring[0], self.tasks, self.trains):
                gbest = copy.deepcopy(offspring[0])
                fbest = eval_func.calc_fitness(gbest, self.tasks, self.trains)

            population = copy.deepcopy(offspring)

            F1, F2, F3, F4, OBJ = self.objective.calculate_obj(gbest)

            midRes.append([gbest, F1, F2, F3, F4, OBJ])

            # 每 100 代或最后一代打印一次
            if g % 100 == 0 or g == self.G - 1:
                if self.number_of_trains == 0:
                    print(f"{g:>6} {fbest:>10.3f} {F1:>11.3f} {F2:>11.3f}")
                else:
                    print(f"{g:>6} {fbest:>10.3f} {F1:>11.3f} {F2:>11.3f} {F3:>11.3f} {F4:>11.3f}")

        return Result(type(self).__name__, midRes, self.instance, self.config)


# 使用示例
if __name__ == "__main__":
    print("并行GA模块已加载")
    print(f"系统CPU核心数: {os.cpu_count()}")
