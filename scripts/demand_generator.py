import numpy as np
import pandas as pd
from typing import List
from itt.instance import network
from itt.instance.instance import Task, Train

t_c = 60 * 2


def readRailwayFormation(numOfTrains):
    filepath = "../resources/" + str(numOfTrains) + "_railway_formation.xlsx"
    df = pd.read_excel(io=filepath)
    trains: [Train] = []
    for i in range(len(df.index)):
        id = int(df.iloc[i, 0])
        o = int(df.iloc[i, 1])
        d = int(df.iloc[i, 2])
        n = int(df.iloc[i, 3])
        rt = int(df.iloc[i, 4])
        train = Train(id, o, d, n, rt)
        trains.append(train)
    return trains


def generateInstance(name, *args):
    """

    :param name:
    :param args:
    :return:
    """
    arg1 = num_of_tasks = args[0]
    arg2 = num_of_trucks = args[1]
    arg3 = num_of_trains = args[2]
    arg4 = num_of_containers = args[3]
    arg5 = num_of_rail_oriented_containers = args[4]
    arg6 = deadline_of_the_last_task = args[5]
    t_max = deadline_of_the_last_task - t_c

    o = np.empty(shape=num_of_tasks, dtype=np.int64)
    d = np.empty(shape=num_of_tasks, dtype=np.int64)
    rt = np.empty(shape=num_of_tasks, dtype=np.int64)
    dt = np.empty(shape=num_of_tasks, dtype=np.int64)
    n = np.ones(shape=num_of_tasks, dtype=np.int64)
    n[0:num_of_containers - num_of_tasks] = 2

    for i in range(num_of_tasks):
        o[i], d[i] = ori_des()
        rt[i], dt[i] = time_win(o[i], d[i], t_max)

    h = np.zeros(shape=num_of_tasks, dtype=np.int64)
    if num_of_rail_oriented_containers != 0:
        div, mod = divmod(num_of_rail_oriented_containers, 3)
        delta = num_of_containers - num_of_tasks
        if mod == 2:
            single_task = np.random.randint(0, delta, size=div + 1)
            double_task = np.random.randint(delta, num_of_tasks, div)
        else:
            single_task = np.random.randint(0, delta, size=div)
            double_task = np.random.randint(delta, num_of_tasks, div + 1)
        for i in single_task:
            h[i] = 1
        for i in double_task:
            h[i] = 1

    trains = readRailwayFormation(num_of_trains)

    for i in range(len(h)):
        if h[i] == 1:
            d[i] = 9 if i % 2 == 0 else 10
            for train in trains:
                if d[i] == train.departure_terminal and rt[i] <= train.departureTime:
                    h[i] = train.id
                    break
    tasks = []
    for i in range(num_of_tasks):
        tasks.append(Task(i, o[i], d[i], n[i], rt[i], dt[i], h[i]))

    writeExcel(name, tasks, num_of_trucks, num_of_trains)
    print("generate " + name + " successfully")


def time_win(a, b, t_max):
    time = network.time(a, b)
    ub = t_max - 2 * time
    rt = np.random.randint(0, t_max / 10) if ub < 0 else np.random.randint(0, ub)
    dt = np.random.randint(rt + time, t_max)
    return rt, dt


def ori_des():
    return np.random.choice(network.terminals, size=2, replace=False)


def writeExcel(name: str, tasks: List[Task], numOfTrucks, numOfTrains):
    scale = ("large", "small")[name[0:2] == "LR"]
    num_of_tasks = len(tasks)
    col = ["ID", "ORIGIN", "DESTINATION", "NUM OF CONTAINERS", "RELEASE TIME", "DUE TIME", "TRAIN"]
    row = ["task" + str(i) for i in range(num_of_tasks)]

    df = pd.DataFrame(data=np.zeros((len(row), len(col))), index=row, columns=col)
    for i in range(num_of_tasks):
        df.iloc[i, 0] = tasks[i].id
        df.iloc[i, 1] = tasks[i].origin
        df.iloc[i, 2] = tasks[i].destination
        df.iloc[i, 3] = tasks[i].container_num
        df.iloc[i, 4] = tasks[i].release_time
        df.iloc[i, 5] = tasks[i].due_time
        df.iloc[i, 6] = tasks[i].loadedTrain
        writer = pd.ExcelWriter(
            "../resources/" + scale + "/" + str(num_of_tasks) + "_" + str(numOfTrucks) + "_" + str(
                numOfTrains) + "_tasks.xlsx")
        df.to_excel(writer, index=False)
        writer.close()


# generate_case("LR1", 10, 4, 0, 15, 0, 889)
# generate_case("LR2", 20, 10, 0, 34, 0, 895)
# generate_case("LR3", 30, 4, 0, 52, 0, 895)
# generate_case("LR4", 40, 4, 0, 69, 0, 889)
# generate_case("LR5", 50, 4, 0, 86, 0, 911)
# generateInstance("LR7", 70, 4, 0, 119, 0, 911)
# generate_case("LR6", 100, 4, 0, 168, 0, 911)

# generate_case("WR1", 500, 20, 4, 837, 161, 1440)
# generate_case("WR2", 700, 40, 6, 1166, 227, 1440)
# generate_case("WR3", 900, 60, 8, 1783, 348, 1440)
# generate_case("WR4", 1500, 100, 12, 2746, 536, 1440)
# generate_case("WR5", 2000, 100, 12, 3819, 747, 1440)

if __name__ == "__main__":
    generateInstance("WR1", 500, 20, 4, 837, 161, 1440)
    generateInstance("WR2", 700, 40, 6, 1166, 227, 1440)
    generateInstance("WR3", 900, 60, 8, 1783, 348, 1440)
    generateInstance("WR4", 1500, 100, 12, 2746, 536, 1440)
    generateInstance("WR5", 2000, 100, 12, 3819, 747, 1440)
