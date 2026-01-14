import numpy as np
import pandas as pd
from itt.result.result import Result


def save(res: Result, path):
    col = ["SOLUTION", "F1", "F2", "F3", "F4", "OBJ"]
    row = [str(g) for g in range(res.config["max_generations"])]
    df = pd.DataFrame(data=np.zeros((len(row), len(col))), index=row, columns=col)

    for g in range(res.config["max_generations"]):
        df.iloc[g, 0] = str(res.midRes[g][0])
        df.iloc[g, 1] = res.midRes[g][1]  # F1
        df.iloc[g, 2] = res.midRes[g][2]  # F2
        df.iloc[g, 3] = res.midRes[g][3]  # F3
        df.iloc[g, 4] = res.midRes[g][4]  # F4
        df.iloc[g, 5] = res.midRes[g][5]  # OBJ

    writer = pd.ExcelWriter(path + "result_" + res.algoName + ".xlsx")
    df.to_excel(writer, index=False)
    writer.close()


def saveResult(self, res, path):
    col = ["SOLUTION", "F1", "F2", "F3", "F4", "OBJ", "STATE", "ACTION", "REWARD"]
    row = [str(g) for g in range(self.params.G)]
    df = pd.DataFrame(data=np.zeros((len(row), len(col))), index=row, columns=col)
    for g in range(self.params.G):
        df.iloc[g, 0] = str(res.midRes[g][0])
        df.iloc[g, 1] = res.midRes[g][1]  # F1
        df.iloc[g, 2] = res.midRes[g][2]  # F2
        df.iloc[g, 3] = res.midRes[g][3]  # F3
        df.iloc[g, 4] = res.midRes[g][4]  # F4
        df.iloc[g, 5] = res.midRes[g][5]  # OBJ
        df.iloc[g, 6] = res.midRes[g][6]  # STATE
        df.iloc[g, 7] = res.midRes[g][7]  # ACTION
        df.iloc[g, 8] = res.midRes[g][8]  # REWARD
    writer = pd.ExcelWriter(path + "result_" + self.algoName + ".xlsx")
    df.to_excel(writer, index=False)
    writer.close()
