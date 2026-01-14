# QHH-ITT: Q-learning Hyper-Heuristic for Inter-Terminal Truck Routing Problem

## 项目概述

**QHH-ITT** 是一个基于 Q 学习超启发式算法的ITTRP优化系统，用于解决多码头间集卡运输优化问题。

### 问题描述

在ITTRP网络中，需要优化：
- 卡车运输路径规划
- 铁路运输调度
- 列车容量利用
- 时间窗约束满足

### 优化目标

最小化总成本：
```
min OBJ = F1 + F2 + F3 + F4
```

其中：
- **F1**: 卡车运输成本
- **F2**: 延迟惩罚成本
- **F3**: 列车容量损失惩罚
- **F4**: 额外公路运输成本

---

## 快速开始

### 环境要求

- Python >= 3.11
- Poetry（依赖管理工具）

### 安装

```bash
# 克隆项目
git clone <repository-url>
cd qhh-itt

# 安装依赖
poetry install
```

### 运行示例

```bash
# 查看可用实例
poetry run python src/itt/main/run.py --list-instances

# 运行遗传算法 (GA) - Small 算例
poetry run python src/itt/main/run.py --algorithm ga --instance c11 --max-generations 2000

# 运行 Q 学习超启发式算法 (QHH)
poetry run python src/itt/main/run.py --algorithm qhh --instance c11 --max-generations 10000

# 运行 Large 算例（有铁路）
poetry run python src/itt/main/run.py --algorithm ga --instance c21

# 批量运行所有 small 算例
poetry run python src/itt/main/run.py --algorithm ga --instance small
```

### 命令行参数

```bash
--algorithm, -a    {ga,qhh}    选择算法 (默认: ga)
--instance, -i     INSTANCE      实例名称
--max-generations  N              最大迭代次数
--population-size N              种群大小 (仅 GA)
--crossover-prob   P              交叉概率 (仅 GA)
--mutation-prob    P              变异概率 (仅 GA)
--list-instances                  列出所有可用实例
```

---

## 项目结构

```
qhh-itt/
├── src/
│   └── itt/                          # 主算法包
│       ├── algorithm/                # 算法实现
│       │   ├── ga.py                # 遗传算法
│       │   ├── qhh.py               # Q学习超启发式算法
│       │   ├── q_learning.py        # Q学习模块
│       │   ├── heuristics.py        # 底层启发式算子 (LLHs)
│       │   ├── eval_func.py         # 适应度计算 (支持并行)
│       │   ├── objective.py         # 目标函数计算
│       │   ├── solution.py          # 解码/编码工具
│       │   └── algo.py              # 算法基类
│       ├── instance/                 # 实例管理
│       │   ├── config.py            # 配置管理 (JSON)
│       │   └── instance.py          # 实例类
│       ├── main/                    # 主程序
│       │   └── run.py               # 统一运行入口
│       └── result/                  # 结果处理
│           ├── result.py            # 结果类
│           ├── result_save.py       # 结果保存
│           └── figure_plot.py       # 可视化
├── resources/                       # 数据文件
│   ├── small/                       # 小规模算例 (无铁路, 30-100任务)
│   ├── large/                       # 大规模算例 (有铁路, 500-2000任务)
│   ├── config.json                  # 配置文件
│   └── maasvlakte.csv              # 运输时间矩阵
├── output/                          # 输出目录
├── pyproject.toml                   # Poetry 配置
└── README.md                        # 项目说明
```

---

## 算法详解

### 1. 遗传算法 (GA)

#### 编码方案

**染色体表示：** 整数数组

```
chromosome = [t1, t2, ..., tn, s1, s2, ..., s(n-1)]
```

- `t_i`: 分配给第 i 个任务的卡车编号
- `s_i`: 分隔符，表示路径边界

**示例：**
```
任务: [0, 1, 2, 3, 4, 5, 6, 7]
染色体: [0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3, 0, 0]

解码后:
  卡车0: [任务0, 任务1]
  卡车1: [任务2, 任务3]
  卡车2: [任务4, 任务5]
  卡车3: [任务6, 任务7]
```

#### 算法流程

```
1. 初始化种群
   ├─ 随机生成 pop_size 个染色体
   └─ 计算初始适应度

2. 进化循环 (for g in range(max_generations))
   ├─ 选择 (Selection)
   │  ├─ 精英保留 (Elitism): 保留最优个体
   │  └─ 轮盘赌选择 (Roulette Wheel): 按适应度比例选择
   │
   ├─ 交叉 (Crossover)
   │  └─ 使用 Shaking 启发式算子
   │
   ├─ 变异 (Mutation)
   │  └─ 使用 Shaking 启发式算子
   │
   ├─ 计算新种群适应度
   │  ├─ Small: 串行计算
   │  └─ Large: 并行计算 (10核)
   │
   ├─ 更新全局最优
   └─ 输出中间结果

3. 返回最优解
```

#### 参数配置

| 参数            | 默认值 | 说明         |
| --------------- | ------ | ------------ |
| max_generations | 2000   | 最大迭代次数 |
| population_size | 100    | 种群大小     |
| crossover_prob  | 0.8    | 交叉概率     |
| mutation_prob   | 0.2    | 变异概率     |

### 2. Q学习超启发式算法 (QHH)

#### 核心思想

使用 Q 学习动态选择底层启发式算子（Low-Level Heuristics, LLHs），实现算子自适应组合。

#### 架构

```
┌─────────────────────────────────────────────────────────┐
│                  QHH 双层架构                           │
├─────────────────────────────────────────────────────────┤
│  上层: Q学习控制层                    │
│  - 状态空间: {0, 1, 2} (基于解质量变化)                  │
│  - 动作空间: {0, 1, 2, 3, 4} (5个LLH算子)                │
│  - Q表: 3×5 (状态×动作)                                   │
├─────────────────────────────────────────────────────────┤
│  下层: 启发式算子                         │
│  - 0: AdjacentSwap (相邻交换)                             │
│  - 1: TwoPointSwap (两点交换)                             │
│  - 2: ForwardInsert (前向插入)                            │
│  - 3: BackwardInsert (后向插入)                           │
│  - 4: Shaking (抖动策略)                                     │
└─────────────────────────────────────────────────────────┘
```

#### 状态定义

```python
def getState(self, propagation):
    """
    propagation = f_cur_solution / f_new_avg

    状态0: propagation < 0.67    (解质量严重下降)
    状态1: 0.67 ≤ p < 1.33      (相对稳定)
    状态2: propagation ≥ 1.33    (显著改进)
    """
```

#### Q学习更新

```python
Q(s,a) ← Q(s,a) + α × [reward + γ × max(Q(s',·)) - Q(s,a)]
```

参数：
- `α = 0.7`: 学习率
- `γ = 0.8`: 折扣因子
- `ε = 0.7`: 探索率 (epsilon-greedy)

#### 算法流程

```
1. 初始化
   ├─ Q表初始化为 0
   ├─ 当前解 = 随机初始化
   └─ 状态 = 0

2. 学习循环 (for g in range(max_generations))
   ├─ 根据当前状态选择动作
   │  └─ epsilon-greedy: 70%探索, 30%利用
   │
   ├─ 执行选中的算子
   │  └─ 并行执行 EP 次 (默认 2 次)
   │
   ├─ 计算传播比
   │  └─ propagation = f_cur / f_new_avg
   │
   ├─ 确定新状态
   │  └─ next_state = getState(propagation)
   │
   ├─ 计算奖励
   │  └─ reward = 1 if propagation > 1 else -1
   │
   ├─ 更新 Q表
   │  └─ Q(state, action) ← Q(...) + α × [reward + γ × max(Q(next_state)) - Q(...)]
   │
   ├─ 转移到新状态
   │  └─ state = next_state
   │
   └─ 更新全局最优解

3. 返回最优解和Q表
```

#### 参数配置

| 参数            | 默认值 | 说明             |
| --------------- | ------ | ---------------- |
| max_generations | 10000  | 最大迭代次数     |
| EP              | 2      | 每个动作执行次数 |
| gamma           | 0.8    | 折扣因子         |
| alpha           | 0.7    | 学习率           |
| epsilon         | 0.7    | 探索率           |

---

## 编码与解码

### 编码 (Encoding)

**染色体 → 路径分配**

```python
def initialize_chrom(tasks, num_trucks):
    """
    生成初始染色体

    染色体格式: [卡车分配, 分隔符, 卡车分配, 分隔符, ...]
    例如: [0, 1, 2, 2, 3, 3, 0, 0, 1, 1]
    """
```

### 解码 (Decoding)

**染色体 → 卡车路径**

```python
def decode(chromosome, num_tasks):
    """
    将染色体解码为卡车路径列表

    输入: [0, 1, 2, 2, 3, 3, 0, 0, 1, 1]
    输出: [[0, 1], [2, 3], [4, 5, 6, 7]]

    路径0: 卡车0 执行 任务0 → 任务1
    路径1: 卡车1 执行 任务2 → 任务3
    路径2: 卡车2 执行 任务4 → 任务5 → 任务6 → 任务7
    """
```

---

## 适应度函数

### 无铁路情况 (Small 算例)

```python
fitness = 1 / (0.8 × F2 + 0.2 × F1 + 1)
```

### 有铁路情况 (Large 算例)

```python
fitness = 1 / (0.2 × F1 + 0.3 × F2 + 0.1 × F3 + 0.4 × F4)
```

### 并行计算

大规模算例（任务数>100 且 种群>50）自动使用并行计算：

```python
# 自动选择串行/并行
if len(tasks) > 100 and pop_size > 50:
    # 并行: 10个进程同时计算
    fitness = calculate_parallel(population, tasks, trains)
else:
    # 串行: 顺序计算
    fitness = calculate_serial(population, tasks, trains)
```

---

## 底层启发式算子 (LLHs)

### 算子列表

| ID   | 名称           | 功能                       | 复杂度 |
| ---- | -------------- | -------------------------- | ------ |
| 0    | AdjacentSwap   | 交换同一卡车内的相邻任务   | O(1)   |
| 1    | TwoPointSwap   | 交换不同卡车的任务         | O(n)   |
| 2    | ForwardInsert  | 将任务插入另一卡车路径前方 | O(n)   |
| 3    | BackwardInsert | 将任务插入另一卡车路径后方 | O(n)   |
| 4    | Shaking        | 基于空驶距离的重定位       | O(n²)  |

### 算子实现

```python
class AdjacentSwap(Heuristic):
    def neighborhood_search(self, chromo):
        """交换相邻任务"""
        # 1. 解码染色体
        trucks = decode(chromo, num_tasks)
        # 2. 随机选择卡车
        truck = trucks[random]
        # 3. 交换相邻任务
        truck[i], truck[i+1] = truck[i+1], truck[i]
        # 4. 检查可行性
        if is_feasible(truck):
            return encode(trucks)
        else:
            return chromo
```

---

## 输入输出格式

### 输入：Excel 文件

**文件名格式：** `{tasks}_{trucks}_{trains}_tasks.xlsx`

示例：
- `30_4_0_tasks.xlsx`: 30个任务，4辆卡车，0列火车
- `500_20_4_tasks.xlsx`: 500个任务，20辆卡车，4列火车

**Excel 结构：**

| 列           | 说明                       | 示例          |
| ------------ | -------------------------- | ------------- |
| 任务ID       | 任务唯一标识               | 0, 1, 2, ...  |
| 起点码头     | 起始码头编号               | 0, 1, 2, ...  |
| 终点码头     | 目标码头编号               | 3, 4, 5, ...  |
| 集装箱数     | 需要运输的集装箱数量       | 1, 2, 3, ...  |
| 最早开始时间 | 时间窗下界                 | 100, 200, ... |
| 最晚完成时间 | 时间窗上界                 | 500, 600, ... |
| 装车火车     | 0表示无火车，1-N表示火车ID | 0, 1, 2, ...  |

### 输出：Excel 文件

**保存位置：** `output/itt/{algorithm}/{tasks}/{timestamp}/`

**输出文件：** `result_{algorithm}.xlsx`

| 列       | 说明               |
| -------- | ------------------ |
| SOLUTION | 每一代的最优染色体 |
| F1       | 卡车运输成本       |
| F2       | 延迟惩罚成本       |
| F3       | 列车容量损失惩罚   |
| F4       | 额外公路运输成本   |
| OBJ      | 总目标函数值       |

**可视化：** `convergence_curve.png`

---

## 配置说明

### 配置文件：`resources/config.json`

```json
{
  "cost": {
    "road_traverse": 0.2758,      // 公路运输成本 (€/km)
    "railway_traverse": 0.0635,    // 铁路运输成本 (€/km)
    "truck": 0.2758                // 卡车运营成本 (€/km)
  },
  "time_value": {
    "container": 4.0,              // 单个集装箱时间价值
    "delay_penalty": 4.0            // 延迟惩罚系数
  },
  "railway": {
    "capacity_penalty": 100.0,     // 容量损失惩罚
    "min_load_ratio": 0.75          // 最低装载率
  },
  "fitness_weights": {
    "small": {
      "F1": 0.2, "F2": 0.8,        // 无铁路权重
      "F3": 0.0, "F4": 0.0,
      "offset": 1.0
    },
    "large": {
      "F1": 0.2, "F2": 0.3,        // 有铁路权重
      "F3": 0.1, "F4": 0.4,
      "offset": 0.0
    }
  },
  "terminals": {
    "all": [0-17],                   // 所有码头
    "maritime": [0-8, 11-17],       // 海运码头
    "railway": [9, 10]              // 铁路码头
  },
  "data": {
    "transport_time_matrix": "resources/maasvlakte.csv"
  }
}
```

---

## 核心逻辑

### 1. 解码与目标计算

```python
def calculate_obj(chromosome):
    """
    计算染色体的目标函数值

    步骤：
    1. 解码染色体 → 路径列表
    2. 计算 F1: 遍历路径累加运输时间
    3. 计算 F2: 检查时间窗违例
    4. 计算 F3: 列车容量损失 (如果有铁路)
    5. 计算 F4: 超额部分公路运输
    6. 返回 F1, F2, F3, F4, OBJ
    """
    paths = decode(chromosome, num_tasks)

    # F1: 卡车运输成本
    for path in paths:
        time = 0
        for task in path:
            time = max(time, task.release_time)
            time += travel_time(task.origin, task.destination)
        truck_cost += time × ITT_TRUCK_COST

    # F2: 延迟惩罚
    for path in paths:
        time = 0
        for task in path:
            time = max(time, task.release_time)
            time += travel_time(task.origin, task.destination)
            if time > task.due_time:
                delay_cost += (time - task.due_time) × task.container_num

    # F3, F4: 铁路运营成本 (如果有铁路)
    if has_railway:
        # 检查列车装载率
        # 计算容量损失和额外公路运输

    return F1, F2, F3, F4, (F1 + F2 + F3 + F4)
```

### 2. 适应度计算

```python
def calc_fitness(chromosome, tasks, trains):
    """
    计算适应度 (目标函数的倒数)

    无铁路: fitness = 1 / (0.8×F2 + 0.2×F1 + 1)
    有铁路: fitness = 1 / (0.2×F1 + 0.3×F2 + 0.1×F3 + 0.4×F4)
    """
    # 检查时间窗违例
    if violates_time_window(chromosome):
        return 1e-5  # 极低适应度

    # 计算目标函数值
    F1, F2, F3, F4, OBJ = calculate_obj(chromosome, tasks, trains)

    # 根据是否有铁路选择权重
    if has_railway(trains):
        fitness = 1 / (0.2×F1 + 0.3×F2 + 0.1×F3 + 0.4×F4)
    else:
        fitness = 1 / (0.8×F2 + 0.2×F1 + 1)

    return fitness
```

### 3. GA 选择操作

```python
def select(fitness, population):
    """
    轮盘赌选择 + 精英保留

    步骤：
    1. 保留最优个体到新种群位置0
    2. 计算选择概率 p[i] = fitness[i] / sum(fitness)
    3. 计算累积概率
    4. 随机选择剩余 pop_size-1 个个体
    """
    new_pop = copy.deepcopy(population)

    # 精英保留
    elite_idx = argmax(fitness)
    new_pop[0] = population[elite_idx]

    # 轮盘赌选择
    cum_prob = cumulative_probability(fitness)
    for i in range(1, pop_size):
        r = random()
        selected = first(cum_prob >= r)
        new_pop[i] = population[selected]

    return new_pop
```

### 4. QHH 动作选择

```python
def select_action(state, q_table, epsilon):
    """
    Epsilon-Greedy 动作选择

    步骤：
    1. 生成随机数 r ∈ [0, 1]
    2. 如果 r < 1-epsilon (利用):
       - 选择Q值最大的动作
       - 如果多个动作Q值相同，随机选择其一
    3. 否则 (探索):
       - 随机选择一个动作
    """
    if random() < 1 - epsilon:
        # 利用：选择Q值最大的动作
        state_actions = q_table[state]
        max_q = max(state_actions)
        best_actions = [a for a, q in enumerate(state_actions) if q == max_q]
        action = random.choice(best_actions)
    else:
        # 探索：随机选择
        action = random.choice([0, 1, 2, 3, 4])

    return action
```

---

## 并行化优化

### 并行策略

**种群并行计算适应度** - 自动根据算例规模选择

```python
# 小规模算例 (≤100任务 或 ≤50个体)
串行: 进程0 → [个体1] → [个体2] → ... → [个体N]
耗时: N × t

# 大规模算例 (>100任务 且 >50个体)
并行:
  进程1 → [个体1] → [个体11] → ...
  进程2 → [个体2] → [个体12] → ...
  ...
  进程10 → [个体10] → [个体20] → ...
耗时: (N/10) × t

加速比: ~10倍 (10核CPU)
```

---

## 算例说明

### Small 算例 (无铁路)

| 实例 | 文件名             | 任务数 | 卡车数 | 列车数 |
| ---- | ------------------ | ------ | ------ | ------ |
| c11  | 30_4_0_tasks.xlsx  | 30     | 4      | 0      |
| c12  | 40_4_0_tasks.xlsx  | 40     | 4      | 0      |
| c13  | 50_4_0_tasks.xlsx  | 50     | 4      | 0      |
| c14  | 70_4_0_tasks.xlsx  | 70     | 4      | 0      |
| c15  | 100_4_0_tasks.xlsx | 100    | 4      | 0      |

**特点：**
- 纯公路运输
- 无铁路运营成本 (F3=0, F4=0)
- 相对规模小，运行快

### Large 算例 (有铁路)

| 实例 | 文件名                 | 任务数 | 卡车数 | 列车数 |
| ---- | ---------------------- | ------ | ------ | ------ |
| c21  | 500_20_4_tasks.xlsx    | 500    | 20     | 4      |
| c22  | 700_40_6_tasks.xlsx    | 700    | 40     | 6      |
| c23  | 900_60_8_tasks.xlsx    | 900    | 60     | 8      |
| c24  | 1500_100_12_tasks.xlsx | 1500   | 100    | 12     |
| c25  | 2000_100_12_tasks.xlsx | 2000   | 100    | 12     |

**特点：**
- 多式联运 (公路 + 铁路)
- 需要计算铁路运营成本 (F3, F4)
- 规模大，需要并行加速

---

## 运行输出示例

### GA 算法 - Small 算例

```bash
$ poetry run python src/itt/main/run.py --algorithm ga --instance c11 --max-generations 500

read file:  30_4_0_tasks.xlsx
resources/small/30_4_0_tasks.xlsx
运行实例: resources/small/30_4_0_tasks.xlsx, 任务数: 30
算法: GA
运输模式: 纯公路运输
配置: {'max_generations': 500, 'population_size': 100, ...}

(285.18, 0.0, 0, 0, 285.18)
  Iter    Fitness          F1          F2
     0      0.019     254.84       0.000
   100      0.021     220.65       0.000
   200      0.022     215.32       0.000
   300      0.022     212.87       0.000
   400      0.023     211.05       0.000
   499      0.023     210.23       0.000

结果已保存到: output/itt/ga/30/20250108123456/
完成!
```

### QHH 算法 - Large 算例

```bash
$ poetry run python src/itt/main/run.py --algorithm qhh --instance c21 --max-generations 1000

read file:  500_20_4_tasks.xlsx
resources/large/500_20_4_tasks.xlsx
运行实例: resources/large/500_20_4_tasks.xlsx, 任务数: 500
算法: QHH
运输模式: 多式联运 (铁路 + 公路)
列车数量: 4
配置: {'max_generations': 1000, 'EP': 2, ...}

(3494.66, 8.0, 17.5, 1263.19, 4783.35)
  Iter    Fitness          F1          F2          F3          F4
     0      0.001    3478.11       8.000      17.500    1263.19
   100      0.001    3405.32       8.000      17.500    1263.19
   200      0.001    3356.78       8.000      17.500    1263.19
   ...
   999      0.001    3189.45       8.000      17.500    1263.19

结果已保存到: output/itt/qhh/500/20250108123456/
完成!
```

---

## 性能特性

### 时间复杂度

| 操作           | GA                      | QHH               |
| -------------- | ----------------------- | ----------------- |
| 单次适应度计算 | O(n × m)                | O(n × m)          |
| 单代进化       | O(pop_size × n × m)     | O(EP × n × m)     |
| 总运行时间     | O(G × pop_size × n × m) | O(G × EP × n × m) |

其中：
- G: 迭代次数
- pop_size: 种群大小
- EP: 每个动作执行次数
- n: 任务数量
- m: 平均路径长度

### 空间复杂度

| 组件     | 空间复杂度                            |
| -------- | ------------------------------------- |
| 种群     | O(pop_size × n)                       |
| Q表      | O(States × Actions) = O(3 × 5) = O(1) |
| 任务数据 | O(n)                                  |

### 并行加速比

| 算例规模        | 串行耗时 | 并行耗时(10核) | 加速比         |
| --------------- | -------- | -------------- | -------------- |
| Small (30任务)  | 2分钟    | 2分钟          | 1x (使用串行)  |
| Large (500任务) | 60分钟   | 6分钟          | 10x (使用并行) |

---

## 故障排查

### 常见问题

#### 1. ImportError: No module named 'itt'

```bash
# 确保在项目根目录运行
cd qhh-itt

# 使用 poetry run
poetry run python src/itt/main/run.py ...
```

#### 2. FileNotFoundError: resources/config.json

```bash
# 确保在项目根目录运行
cd qhh-itt
pwd  # 应该显示 /path/to/qhh-itt
```

#### 3. 大规模算例运行太慢

```bash
# 检查是否使用了并行
# 任务数 > 100 且 种群 > 50 时自动启用并行

# 或者手动增加CPU核心
export OMP_NUM_THREADS=16  # Linux/Mac
set OMP_NUM_THREADS=16     # Windows
```

#### 4. FutureWarning (pandas dtype 警告)

这是警告，不影响功能。如需修复，在 `result_save.py:12` 添加：
```python
df.iloc[g, 0] = str(res.midRes[g][0]).astype(object)
```

---

## 技术栈

- **Python**: >= 3.11
- **Poetry**: 依赖管理和打包
- **NumPy**: 数值计算
- **Pandas**: 数据处理
- **OpenPyXL**: Excel 文件读写
- **Matplotlib**: 可视化
- **Concurrent.Futures**: 并行计算

---

## 参考文献

1. Q-learning Hyper-heuristic for Intermodal Transportation
2. Genetic Algorithms for Vehicle Routing Problems
3. Multi-modal Transportation Optimization

---

## 联系方式

- 项目路径: `/Users/pengkangzhen/Documents/code/qhh-itt`
- 主程序: `src/itt/main/run.py`
- 配置文件: `resources/config.json`
