import os

import pandas as pd
import numpy as np


class Task:
    def __init__(self, id, o, d, n, rt, dt, h):
        self.id = id
        self.origin = o
        self.destination = d
        self.container_num = n
        self.release_time = rt
        self.due_time = dt
        self.loadedTrain = h


class Train:
    def __init__(self, id, departure_terminal, departure_time, capacity, distance):
        self.id = id
        self.departure_terminal = departure_terminal
        self.departureTime = departure_time
        self.capacity = capacity
        self.distance = distance

    def __repr__(self):
        return "id={} departureTerminal={} departure_time={} capacity={} distance={}".format(self.id,
                                                                                             self.departure_terminal,
                                                                                             self.departureTime,
                                                                                             self.capacity,
                                                                                             self.distance)


class Instance:
    tasks: [] = None
    numOfTrucks: int = None
    number_of_trains: int = None

    def __init__(self, filename):
        print("read file: ", os.path.basename(filename))
        fileinfo = os.path.basename(filename).split("_")

        self.tasks = self.read_tasks(filename)
        self.numOfTasks = len(self.tasks)

        self.numOfTrucks = int(fileinfo[1])
        self.trucks = [[] for _ in range(self.numOfTrucks)]

        self.number_of_trains = int(fileinfo[2])
        self.trains = {}
        if self.number_of_trains != 0:
            railway_formation = "resources/" + fileinfo[2] + "_railway_formation.csv"
            self.trains = self.read_railway_formation(railway_formation)

    @staticmethod
    def read_tasks(filename):
        print(filename)
        df = pd.read_csv(filename)
        tasks = []
        for i in range(len(df.index)):
            id = int(df.iloc[i, 0])
            o = int(df.iloc[i, 1])
            d = int(df.iloc[i, 2])
            n = int(df.iloc[i, 3])
            rt = int(df.iloc[i, 4])
            dt = int(df.iloc[i, 5])
            h = int(df.iloc[i, 6])
            task = Task(id, o, d, n, rt, dt, h)
            tasks.append(task)
        return tasks

    @staticmethod
    def read_railway_formation(filename):
        df = pd.read_csv(filename)
        trains = {}
        for i in range(len(df.index)):
            id = int(df.iloc[i, 0])
            o = int(df.iloc[i, 1])
            d = int(df.iloc[i, 2])
            n = int(df.iloc[i, 3])
            rt = int(df.iloc[i, 4])
            train = Train(id, o, d, n, rt)
            trains[id] = train
        return trains
