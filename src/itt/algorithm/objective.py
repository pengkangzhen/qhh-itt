import collections
from itt.algorithm import solution
from itt.instance import config
from itt.instance.instance import Task, Train


class Objective:

    def __init__(self, tasks: [Task], trains: [Train]):
        self.paths = None
        self.tasks = tasks
        self.trains = trains

    def calculate_obj(self, chromosome):
        self.paths = solution.decode(chromosome, len(self.tasks))
        z1 = self.truck_transport_cost()
        z2 = self.delay_cost()
        z3, z4 = self.railway_operation_cost()
        return z1, z2, z3, z4, (z1 + z2 + z3 + z4)

    def truck_transport_cost(self):
        truck_transport_time = 0
        t = 0
        for path in self.paths:
            if not path: continue  # path==[]?
            for i in range(len(path) - 1):
                prev: Task = self.tasks[path[i]]
                next: Task = self.tasks[path[i + 1]]
                t = prev.release_time if t < prev.release_time else t
                t += config.time(prev.origin,
                                  prev.destination) + config.time(prev.destination,
                                                                   next.origin)
            last: Task = self.tasks[path[len(path) - 1]]
            t += config.time(last.origin, last.destination)
        truck_transport_time = t
        return truck_transport_time * config.ITT_TRUCK_COST

    def delay_cost(self):
        delay_cost = 0
        for path in self.paths:
            if not path: continue
            t = 0
            for i in range(len(path) - 1):
                prev: Task = self.tasks[path[i]]
                next: Task = self.tasks[path[i + 1]]
                if t < prev.release_time:
                    t = prev.release_time
                t += config.time(prev.origin, prev.destination)
                delay_time = t - prev.due_time
                if delay_time > 0:
                    delay_cost += delay_time * prev.container_num
                t += config.time(prev.destination, next.origin)
            last = self.tasks[path[len(path) - 1]]
            if t < last.release_time:
                t = last.release_time
            t += config.time(last.origin, last.destination)
            delay_time = t - last.due_time
            if delay_time > 0:
                delay_cost += (delay_time * last.container_num)
        return delay_cost * config.DELTA

    def railway_operation_cost(self):
        loadedCap, roadCost = self.getRailOrientedTask()
        lossCost = 0  # penalty cost of the train capacity loss
        # extra road transport cost
        for id, train in self.trains.items():
            if loadedCap[train.id] <= train.capacity * config.ETA:
                # 未达最低装载率，取消发车，额外公路运输成本
                roadCost += loadedCap[train.id] * (
                        config.ROAD_TRAVERSE_COST - config.RAILWAY_TRAVERSE_COST) * train.distance
            elif loadedCap[train.id] > train.capacity:
                # 列车发车，超列车容量，额外公路运输成本
                roadCost += (loadedCap[train.id] - train.capacity) * (
                        config.ROAD_TRAVERSE_COST - config.RAILWAY_TRAVERSE_COST) * train.distance
            else:
                # 列车发车，有未满载惩罚成本
                lossCost += (train.capacity - loadedCap[train.id]) / train.capacity * config.BETA
        return lossCost, roadCost

    def getRailOrientedTask(self):
        loadedCap: {int: int} = collections.defaultdict(int)
        roadTransportCost = 0
        for path in self.paths:
            if not path: continue
            t = 0
            for i in range(len(path) - 1):
                prev: Task = self.tasks[path[i]]
                next: Task = self.tasks[path[i + 1]]
                if t < prev.release_time:
                    t = prev.release_time
                t += config.time(prev.origin, prev.destination)
                if prev.loadedTrain != 0:
                    if t <= self.trains[prev.loadedTrain].departureTime:
                        loadedCap[prev.loadedTrain] += prev.container_num
                    else:
                        roadTransportCost += prev.container_num * self.trains[prev.loadedTrain].distance * (
                                config.ROAD_TRAVERSE_COST - config.RAILWAY_TRAVERSE_COST)
                t += config.time(prev.destination, next.origin)
            last = self.tasks[path[len(path) - 1]]
            if t < last.release_time:
                t = last.release_time
            t += config.time(last.origin, last.destination)
            if last.loadedTrain != 0:
                if t <= self.trains[last.loadedTrain].departureTime:
                    loadedCap[last.loadedTrain] += last.container_num
                else:
                    roadTransportCost += last.container_num * self.trains[last.loadedTrain].distance * (
                            config.ROAD_TRAVERSE_COST - config.RAILWAY_TRAVERSE_COST)
        return loadedCap, roadTransportCost

