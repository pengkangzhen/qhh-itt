import copy
import numpy as np
from itt.algorithm import eval_func, solution, algo, heuristics
from itt.algorithm.algo import Algo, Res
from itt.instance.instance import Task
from itt.result.result import Result


class GeneticAlgorithm(Algo):
    tasks: [Task] = None
    number_of_trucks = None
    number_of_trains = None
    number_of_tasks = None

    def __init__(self, instance, config):
        super().__init__(instance, config)
        self.pop_size = config["population_size"]
        self.pc = config["crossover_prob"]
        self.pm = config["mutation_prob"]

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

    def crossover(self, pop):
        for k in range(1, self.pop_size):
            pop[k] = heuristics.LLHs[4](self.tasks).neighborhood_search(pop[k])

    def mutation(self, pop):
        for k in range(1, self.pop_size):
            pop[k] = heuristics.LLHs[4](self.tasks).neighborhood_search(pop[k])

    def calculate_population_fitness(self, population: np.ndarray, tasks: []) -> []:
        f = [eval_func.calc_fitness(population[i], tasks, self.trains) for i in range(self.pop_size)]
        return f

    def run(self) -> Result:
        midRes = []

        population = solution.initialize_pop(self.tasks, self.number_of_trucks, self.pop_size)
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

            fitness = self.calculate_population_fitness(population, self.tasks)
            offspring = self.select(fitness, population)

            self.crossover(offspring)
            self.mutation(offspring)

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
