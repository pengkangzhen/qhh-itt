import copy
import numpy as np

from itt.algorithm import solution
from itt.instance import config
from itt.instance.instance import Task


class Heuristic:
    tasks = None

    def __init__(self, tasks):
        self.tasks = tasks
        self.num_of_tasks = len(tasks)

        self.selection_times = 0

    def neighborhood_search(self, chromo: np.ndarray) -> np.ndarray:
        pass

    @staticmethod
    def step(time, cur_task, next_task):
        if time < cur_task.release_time:
            time = cur_task.release_time

        fm = config.time(cur_task.origin, cur_task.destination)
        em = config.time(cur_task.destination, next_task.origin)
        time += fm + em
        return time

    def is_feasible(self, task1: Task, task2: Task) -> bool:
        if task1 is None or task2 is None: return True
        return task1.release_time < task2.due_time

    def is_real_feasible(self, truck, task0, task1, task2: Task):
        t = self.real_start_time(truck, task0)
        t += config.time(task0.destination, task2.origin)
        t = step(t, task2, task1)
        return False if t > task1.due_time else True

    def is_absolute_feasible(self, truck):
        t = 0
        for b in range(len(truck) - 1):
            cur_task = self.tasks[truck[b]]
            next_task = self.tasks[truck[b + 1]]
            if t > cur_task.due_time:
                return False
            t = self.step(t, cur_task, next_task)
        last_task = self.tasks[truck[len(truck) - 1]]
        if t > last_task.due_time:
            return False

    def is_absolute_feasible2(self, truck) -> bool:
        for b in range(len(truck) - 1):
            cur_task = self.tasks[truck[b]]
            next_task = self.tasks[truck[b + 1]]
            if cur_task.release_time > next_task.due_time:
                return False
        return True

    def real_start_time(self, truck: [], task0) -> int:
        idx = truck.index(task0)
        t = 0
        for i in range(idx):
            cur_task = self.tasks[truck[i]]
            next_task = self.tasks[truck[i + 1]]
            if t < cur_task.release_time:
                t = cur_task.release_time
            fm = config.time(cur_task.origin, cur_task.destination)
            em = config.time(cur_task.destination, next_task.origin)
            t += fm + em
        task = self.tasks[truck[idx]]
        if task != task0: raise RuntimeError("ssss")
        if t < task.release_time:
            t = task.release_time
        t += config.time(task.origin, task.destination)
        return t


class AdjacentSwap(Heuristic):

    def __init__(self, tasks):
        super().__init__(tasks)

    def neighborhood_search(self, chromo: np.ndarray) -> np.ndarray:
        # 随机选择位置i,交换i和i+1
        chromo = copy.deepcopy(chromo)
        num_of_tasks = len(self.tasks)

        trucks = solution.decode(chromo, num_of_tasks)
        num_of_trucks = len(trucks)
        k = np.random.randint(low=0, high=num_of_trucks)
        truck = trucks[k]
        if len(truck) < 2: return chromo

        i = np.random.randint(low=0, high=len(truck) - 1)
        j = i + 1
        truck[i], truck[j] = truck[j], truck[i]
        if self.is_absolute_feasible2(truck):
            return solution.to_chromo(trucks, self.num_of_tasks, len(trucks))
        else:
            return chromo


class TwoPointSwap(Heuristic):

    def __init__(self, tasks):
        super().__init__(tasks)

    def neighborhood_search(self, chromo: np.ndarray) -> np.ndarray:
        chromo = copy.deepcopy(chromo)
        self.selection_times += 1
        trucks = solution.decode(chromo, self.num_of_tasks)
        # 随机选择k2路径，从k2随机选任务t2
        k1, k2 = np.random.choice(np.arange(0, len(trucks)), size=2, replace=False)
        truck1, truck2 = trucks[k1], trucks[k2]

        if not truck2 or not truck1:  # ==[]
            return chromo
        else:
            i = np.random.randint(low=0, high=len(truck1))
            j = np.random.randint(low=0, high=len(truck2))
            truck1[i], truck2[j] = truck2[j], truck1[i]
            if self.is_absolute_feasible2(truck1) and self.is_absolute_feasible2(truck2):
                return solution.to_chromo(trucks, self.num_of_tasks, len(trucks))
            else:
                return chromo


class ForwardInsert(Heuristic):
    # 选k2任务插入k1前
    def __init__(self, tasks):
        super().__init__(tasks)

    def neighborhood_search(self, chromo: np.ndarray) -> np.ndarray:
        self.selection_times += 1
        chromo = copy.deepcopy(chromo)

        trucks = solution.decode(chromo, self.num_of_tasks)
        # 随机选择k2路径，从k2随机选任务t2
        k1, k2 = np.random.choice(np.arange(0, len(trucks)), size=2, replace=False)
        truck1, truck2 = trucks[k1], trucks[k2]
        if not truck2 or not truck1:  # ==[]
            return chromo
        else:
            a = np.random.randint(low=0, high=len(truck1))
            b = np.random.randint(low=0, high=len(truck2))
            truck1.insert(a, truck2[b])
            truck2.pop(b)

            if self.is_absolute_feasible2(truck1) and self.is_absolute_feasible2(truck2):
                return solution.to_chromo(trucks, self.num_of_tasks, len(trucks))
            else:
                return chromo


class BackwardInsert(Heuristic):
    def __init__(self, tasks):
        super().__init__(tasks)

    def neighborhood_search(self, chromo: np.ndarray) -> np.ndarray:
        self.selection_times += 1
        chromo = copy.deepcopy(chromo)

        trucks = solution.decode(chromo, self.num_of_tasks)
        chromo_ = copy.deepcopy(chromo)
        k1, k2 = np.random.choice(np.arange(0, len(trucks)), size=2, replace=False)
        truck1, truck2 = trucks[k1], trucks[k2]
        if not truck2 or not truck1:  # ==[]
            return chromo
        else:
            a = np.random.randint(low=0, high=len(truck1))
            b = np.random.randint(low=0, high=len(truck2))
            truck1.insert(a + 1, truck2[b])
            truck2.pop(b)

            if self.is_absolute_feasible2(truck1) and self.is_absolute_feasible2(truck2):
                for i in range(len(truck1)):
                    now_task = self.tasks[truck1[i]]
                    # print("%d=(%d,%d)" % (now_task.id, now_task.release_time, now_task.due_time))
                return solution.to_chromo(trucks, self.num_of_tasks, len(trucks))
            else:
                return chromo_


class Shaking(Heuristic):

    def __init__(self, tasks):
        super().__init__(tasks)

    def getLongestEmptyMove(self, truck, tasks):
        t = 0
        max_em = 0
        target_task = None
        for i in range(len(truck) - 1):
            cur_task = tasks[truck[i]]
            next_task = tasks[truck[i + 1]]
            if t < cur_task.release_time:
                t = cur_task.release_time
            fm = config.time(cur_task.origin, cur_task.destination)
            em = config.time(cur_task.destination, next_task.origin)
            if em > max_em:
                max_em = em
                target_task = next_task
            t += fm + em
        return target_task

    def neighborhood_search(self, chrom: np.ndarray) -> np.ndarray:
        chrom = copy.deepcopy(chrom)
        lenOfChrom = len(chrom)
        numOfTasks = len(self.tasks)
        numOfTrucks = lenOfChrom - numOfTasks + 1
        ch = copy.deepcopy(chrom)

        trucks = solution.decode(ch, numOfTasks)
        # 随机选路径k2中最大em的task
        k1, k2 = np.random.choice(np.arange(0, len(trucks)), size=2, replace=False)
        while not trucks[k1]:  # ==[]
            k1 = np.random.randint(low=0, high=numOfTrucks)
        t1 = np.random.choice(trucks[k1])# if trucks[k1] != [] else -1

        task1 = self.tasks[t1]

        truck1 = trucks[k1]
        truck2 = trucks[k2]

        target_task = self.getLongestEmptyMove(truck2, self.tasks)
        if target_task == None: return solution.to_chromo(trucks, numOfTasks, numOfTrucks)
        # 随机选路线k1，选能减少em的位置插入
        if self.is_absolute_feasible2(truck1) and self.is_absolute_feasible2(truck2):
            truck2.remove(target_task.id)
            if truck1.index(t1) < 0:
                print(t1)
                raise RuntimeError(truck1.index(t1))
            truck1.insert(truck1.index(t1) + 1, target_task.id)
        return solution.to_chromo(trucks, numOfTasks, numOfTrucks)

#
LLHs = {
    0: AdjacentSwap,
    1: TwoPointSwap,
    2: ForwardInsert,
    3: BackwardInsert,
    4: Shaking
}

# LLHs = {
#     0: AdjacentSwap,
#     1: AdjacentSwap,
#     2: AdjacentSwap,
#     3: AdjacentSwap,
#     4: AdjacentSwap
# }


