import numpy as np
import pandas as pd

from itt.algorithm import heuristics

pd.set_option('display.float_format', lambda x: '%.4f' % x)


class Q_Learning:
    def __init__(self, config):
        self.state_space = [0, 1, 2]
        self.action_space = heuristics.LLHs
        self.q_table = pd.DataFrame(
            np.zeros((len(self.state_space), len(self.action_space))),
            index=self.state_space,
            columns=[i for i in range(len(self.action_space))],
            dtype=np.float64
        )
        self.gamma = config["gamma"]
        self.__alpha = config["alpha"]
        self.__epsilon = config["epsilon"]

    def select_action(self, state):
        if np.random.uniform() < 1 - self.__epsilon:
            state_action = self.q_table.iloc[state, :]
            action = np.random.choice(state_action[state_action == np.max(state_action)].index)
        else:
            action = np.random.choice(list(self.action_space.keys()))
        return action

    def update_q_table(self, state, action, reward, next_state):

        q_predict = self.q_table.iloc[state, action]
        q_target = reward + self.gamma * self.q_table.iloc[next_state, :].max()
        self.q_table.iloc[state, action] += self.__alpha * (q_target - q_predict)
        return self.q_table
