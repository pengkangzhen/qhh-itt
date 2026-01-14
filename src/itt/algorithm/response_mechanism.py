import math
import numpy as np

from itt.algorithm import solution
from itt.instance import config
from itt.instance.instance import Train


def update_model_params(trains: [Train]):
    config.transport_time = change_params(config.transport_time)
    number_of_trains = len(trains)
    for i in range(number_of_trains):
        trains[i].capacity = math.ceil(change_train_params(trains[i].capacity))
        trains[i].departureTime = math.ceil(change_train_params(trains[i].departureTime))


def reinitialize(tasks, number_of_trucks) -> []:
    return solution.initialize_chrom(tasks, number_of_trucks)


def change_params(x):
    x_ = x * (1 + np.random.normal(0, config.sigma))
    if np.all(x * config.lb <= x_) and np.all(x_ <= x * config.ub):
        return x_
    return x


def change_train_params(x):
    x_ = x * (1 + np.random.normal(0, config.sigma))
    return x_ if x * config.lb <= x_ <= x * config.ub else x


if __name__ == "__main__":
    o = np.arange(0, 9, 1).reshape((3, 3))
    o = change_params(o)
    print(o)
