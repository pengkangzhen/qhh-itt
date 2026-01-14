import datetime, os


class Result:
    def __init__(self, algoName, midRes: [], instance, config):
        self.algoName = algoName
        self.midRes = midRes
        self.instance = instance
        self.config = config
        # self.path = self.getOutputPath()

    # def getOutputPath(self):
    #     currentTime = datetime.datetime.strftime(datetime.datetime.now(), '%Y%m%d%H%M%S')
    #     path = "../output/" + str(self.instance.num_of_tasks) + "/" + str(currentTime) + "/"
    #     if not os.path.exists(path): os.makedirs(path)
    #     return path

    def plotCG(self):
        pass
