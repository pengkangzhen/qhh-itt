import copy
from threading import Thread

import numpy as np
from itt.algorithm import solution, eval_func, response_mechanism
from itt.algorithm.algo import Algo
from itt.algorithm.q_learning import Q_Learning
from itt.instance.instance import Instance
from itt.result.result import Result

np.set_printoptions(linewidth=400)


class QHH(Algo):

    def __init__(self, instance: Instance, config):
        super().__init__(instance, config)

        self.G = config["max_generations"]
        self.f = config["env_change_freq"]
        self.EP = config["EP"]  # 动作执行次数
        self.gamma = config["gamma"]
        self.alpha = config["alpha"]
        self.epsilon = config["epsilon"]
        self.qlearning = Q_Learning(config)

    def run(self) -> Result:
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
            # newSolution = copy.deepcopy(cur_solution)

            f_new_avg = 0.
            newSolution = None
            newSolutionFitness = None
            f_temp = copy.deepcopy(f_cur_solution)
            solution_temp = copy.deepcopy(cur_solution)

            class MyThread(Thread):
                def __init__(self, func, args):
                    '''
                    :param func: 可调用的对象
                    :param args: 可调用对象的参数
                    '''
                    Thread.__init__(self)
                    self.func = func
                    self.args = args
                    self.result = None

                def run(self):
                    self.result = self.func(*self.args)

                def getResult(self):
                    return self.result

            threads = [MyThread(None, args=(None,))] * self.EP

            for episode in range(self.EP):
                threads[episode] = MyThread(func=self.qlearning.action_space[action](self.tasks).neighborhood_search,
                                          args=(cur_solution,))
            [threads[episode].start() for episode in range(self.EP)]
            [threads[episode].join() for episode in range(self.EP)]

            for episode in range(self.EP):
                newSolution = threads[episode].getResult()
                newSolutionFitness = eval_func.calc_fitness(newSolution, self.tasks, self.trains)
                f_new_avg += newSolutionFitness
                if newSolutionFitness > f_temp:
                    solution_temp = copy.deepcopy(newSolution)
                    f_temp = newSolutionFitness

            # for episode in range(self.EP):
            #
            #     newSolution = self.qlearning.action_space[action](self.tasks).neighborhood_search(cur_solution)
            #     newSolutionFitness = eval_func.calc_fitness(newSolution, self.tasks, self.trains)
            #
            #     f_new_avg += newSolutionFitness
            #
            #     if newSolutionFitness > f_temp:
            #         solution_temp = copy.deepcopy(newSolution)
            #         f_temp = newSolutionFitness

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
        # if 0 <= propagation < .85:
        #     next_state = 0
        # elif .85 <= propagation < 1.:
        #     next_state = 1
        # elif propagation >= 1.:
        #     next_state = 2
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
        # u = np.random.uniform()
        #
        # if (u < epsilon and .85 <= propagation < 1.) or (u > epsilon and 0 <= propagation < .85):
        #     reward = 1
        # elif (u < epsilon and 0 <= propagation < .85) or (u > epsilon and .85 <= propagation < 1.):
        #     reward = 2
        # else:
        #     reward = 0
        u = np.random.uniform()
        # //0.85
        # if (0 <= propagation < .67):
        #     reward = 0
        # elif (.67 <= propagation < 1.):
        #     reward = 1
        # else:
        #     reward = 2

        # u = np.random.uniform()
        #
        # if (u < epsilon and .67 <= propagation < 1.33) or (u > epsilon and 0 <= propagation < .67):
        #     reward = 1
        # elif (u < epsilon and 0 <= propagation < .67) or (u > epsilon and .67 <= propagation < 1.33):
        #     reward = 2
        # else:
        #     reward = 0

        if propagation <= 1:
            reward = -1
        else:
            reward = 1
        return reward
