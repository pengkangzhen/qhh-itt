import numpy as np
from itt.algorithm import heuristics
from itt.instance.instance import Task


def decode(chromosome, number_of_tasks, number_of_trucks=0):
    idx = []
    for i in range(len(chromosome)):
        if chromosome[i] >= number_of_tasks:
            idx.append(i)
    out = np.array_split(chromosome, idx, axis=0)
    for i in range(len(out)):
        out[i] = out[i].tolist()
        if out[i] != [] and out[i][0] >= number_of_tasks:
            out[i].pop(0)
    return out


def print_solution(chromosome, task_num):
    trucks = decode(chromosome, task_num)
    for truck in trucks:
        print(truck)


def to_chromo(trucks: list[list], num_of_tasks, num_of_trucks):
    chromo_len = num_of_tasks + num_of_trucks - 1
    chromo = np.empty(shape=chromo_len, dtype=np.int64)

    sep = np.arange(num_of_tasks, chromo_len)

    p, q = 0, 0
    for t, truck in enumerate(trucks):
        for task in truck:
            chromo[p] = task
            p += 1
        if q == num_of_trucks - 1: break
        chromo[p] = sep[q]
        p += 1
        q += 1

    return chromo


def initialize_chrom(tasks: [Task], num_of_trucks):
    """
    asdsdf a
    :param tasks:
    :param num_of_trucks:
    :return:
    """
    num_of_tasks = len(tasks)
    sorted_tasks = sorted(tasks, key=lambda t: (t.release_time, t.due_time), reverse=False)
    trucks = [[] for _ in range(num_of_trucks)]

    for i in range(num_of_tasks):
        k = i % num_of_trucks # 轮询选择卡车
        trucks[k].append(sorted_tasks[i])

    lenOfChrom = num_of_tasks + num_of_trucks - 1 # 染色体总长度
    sep = [i for i in range(num_of_tasks, lenOfChrom)] # 分隔符列表
    chrom = np.empty(shape=lenOfChrom, dtype=np.int64)

    p, q = 0, 0 # p: chrom当前位置; q: 当前分隔符索引
    for truck in trucks: 
        for i in range(len(truck)):
            chrom[p] = truck[i].id
            p += 1
        if q == num_of_trucks - 1: break
        chrom[p] = sep[q]
        p += 1
        q += 1
    return chrom


def initialize_pop(tasks, num_of_trucks, pop_size):
    solution = initialize_chrom(tasks, num_of_trucks)
    population = []
    for i in range(pop_size):
        population.append(heuristics.LLHs[i % len(heuristics.LLHs)](tasks).neighborhood_search(solution))
    return population
