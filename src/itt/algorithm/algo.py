import datetime
import os
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from itt.algorithm.objective import Objective


class Res:
    def __init__(self, algoName, midRes: [], instance, config):
        self.algoName = algoName
        self.midRes = midRes
        self.instance = instance
        self.config = config
        self.path = self.getOutputPath()

    def getOutputPath(self):
        currentTime = datetime.datetime.strftime(datetime.datetime.now(), '%Y%m%d%H%M%S')
        path = "../output/" + str(self.instance.numOfTasks) + "/" + str(currentTime) + "/"
        if not os.path.exists(path): os.makedirs(path)
        return path


class Algo:

    def __init__(self, instance, config):
        self.instance = instance
        self.config = config

        self.tasks = instance.tasks
        self.trains = instance.trains
        self.number_of_trucks = instance.numOfTrucks
        self.number_of_trains = instance.number_of_trains
        self.number_of_tasks = len(self.tasks)
        if type(self).__name__ == "QHH":
            self.algoName = "Q学习超启发算法"
        else:
            self.algoName = "遗传算法"
        self.G = config["max_generations"]  # 最大迭代次数
        # self.pop_size = params.pop_size  # 种群规模
        # self.f = params.f  # 环境变化频率
        self.objective = Objective(self.tasks, self.trains)

    def run(self) -> Res:
        pass

    def saveResult(self, res, path):
        col = ["SOLUTION", "F1", "F2", "F3", "F4", "OBJ"]
        row = [str(g) for g in range(self.config["max_generations"])]
        df = pd.DataFrame(data=np.zeros((len(row), len(col))), index=row, columns=col)

        for g in range(self.config["max_generations"]):
            df.iloc[g, 0] = str(res.midRes[g][0])
            df.iloc[g, 1] = res.midRes[g][1]  # F1
            df.iloc[g, 2] = res.midRes[g][2]  # F2
            df.iloc[g, 3] = res.midRes[g][3]  # F3
            df.iloc[g, 4] = res.midRes[g][4]  # F4
            df.iloc[g, 5] = res.midRes[g][5]  # OBJ

        writer = pd.ExcelWriter(res.path + "result_" + self.algoName + ".xlsx")
        df.to_excel(writer, index=False)
        writer.close()
