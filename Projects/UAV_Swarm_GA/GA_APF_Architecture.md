# GA-APF 架构设计文档

> **项目**：2025全国集群智能技术挑战赛·空间赛道
> **模块**：遗传算法优化的人工势场法（GA-APF）
> **状态**：`实现完成`

---

## 1. 系统概述

本模块将 [[人工势场法]] 的 4 个核心控制参数抽象为 [[遗传算法]] 的"基因"，通过进化搜索，在仿真环境中自动找到使无人机集群**高效、安全地穿越禁飞区并命中目标**的最优参数组合。

```
┌─────────────────────────────────────────────────┐
│                  train.py (CLI)                 │
│   GA 进化循环  →  best_params.json              │
└────────────┬────────────────────────────────────┘
             │ 调用
   ┌──────────▼──────────┐    ┌────────────────┐
   │    ga_engine.py     │    │   fitness.py   │
   │  种群 / 选择 / 交叉  │───▶│  适应度函数    │
   │  变异 / 精英保留     │    └───────┬────────┘
   └─────────────────────┘            │ 调用
                                ┌─────▼────────┐
                                │ uav_model.py │
                                │ DroneSwarm   │
                                │ Env(headless)│
                                └─────────────┘
             demo.py 读取 best_params.json → PyVista 3D 渲染
```

---

## 2. 模块详解

### 2.1 `uav_model.py` — 仿真物理环境

**核心类**：`DroneSwarmEnv`

| 参数 | 说明 |
|------|------|
| `params` | APF 控制参数字典 |
| `headless=True` | **无头模式**，完全禁用 PyVista，供 GA 高频调用 |
| `no_fly_zones` | 圆柱禁飞区列表，可固定场景 |
| `target` | 目标位置与半径 |
| `seed` | 随机种子，支持场景复现 |

**Early Stopping 机制**：

满足以下任一条件，当前回合立即终止：
1. 所有无人机均已**到达目标**（`arrived_mask` 全为 True）
2. 所有无人机均已**碰撞禁飞区**（`collided_mask` 全为 True）
3. 仿真步数达到 `MAX_STEPS = 2500`

> [!info]- 物理与数学推导：APF 合力计算
>
> 对第 $i$ 架无人机，位置为 $\mathbf{p}_i \in \mathbb{R}^3$，目标为 $\mathbf{g}$，禁飞区集合为 $\{(\mathbf{o}_k, r_k)\}$。
>
> **引力**（线性势场）：
>
> $$\mathbf{F}_{att} = K_{ATT} \cdot (\mathbf{g} - \mathbf{p}_i)$$
>
> **斥力**（反比势场，仅作用于 XY 平面）：
>
> 对每个禁飞区 $k$，令 $d_k = \|\mathbf{p}_i^{xy} - \mathbf{o}_k^{xy}\|_2 - r_k$（到圆柱边缘的距离），则：
>
> $$\mathbf{F}_{rep,k} = \begin{cases} K_{REP}\left(\dfrac{1}{d_k} - \dfrac{1}{d_{range}}\right) \dfrac{1}{d_k^2} \cdot \hat{\mathbf{n}}_k & 0.1 < d_k < d_{range} \\ \mathbf{0} & \text{otherwise} \end{cases}$$
>
> 其中 $\hat{\mathbf{n}}_k$ 为从障碍圆心指向无人机的单位向量（XY 平面内）。
>
> **随机扰动力**（打破局部最小值）：
>
> $$\mathbf{F}_{rand} \sim \mathcal{N}(\mathbf{0},\ \sigma_{rand}^2 \mathbf{I})$$
>
> **合力归一化（速度方向）**：
>
> $$\hat{\mathbf{v}}_i = \frac{\mathbf{F}_{att} + \sum_k \mathbf{F}_{rep,k} + \mathbf{F}_{rand}}{\|\mathbf{F}_{att} + \sum_k \mathbf{F}_{rep,k} + \mathbf{F}_{rand}\|}$$
>
> **位置更新**：
>
> $$\mathbf{p}_i(t+\Delta t) = \mathbf{p}_i(t) + \hat{\mathbf{v}}_i \cdot v_{flight} \cdot \Delta t$$

---

### 2.2 `fitness.py` — [[适应度函数]]

> [!info]- 物理与数学推导：适应度公式
>
> 设一回合结束后，$N_{arr}$ 架无人机到达目标，$N_{col}$ 架碰撞禁飞区，总步数为 $T$，最大步数为 $T_{max}$。
>
> $$\boxed{F = W_{arrive} \cdot N_{arr} - W_{collide} \cdot N_{col} - W_{time} \cdot \frac{T}{T_{max}}}$$
>
> | 权重 | 取值 | 设计意图 |
> |------|------|----------|
> | $W_{arrive}$ | 100 | 鼓励无人机到达目标（最高优先级）|
> | $W_{collide}$ | 80 | 严厉惩罚碰撞禁飞区（仅次于到达）|
> | $W_{time}$ | 30 | 惩罚冗余时间步，鼓励高效路径 |
>
> **多场景平均**：为降低单场景随机性带来的评估噪声，每组参数在 $N_{scenes} = 3$ 个不同随机场景上独立评估，取平均值作为最终适应度：
>
> $$\bar{F} = \frac{1}{N_{scenes}} \sum_{s=1}^{N_{scenes}} F_s$$

---

### 2.3 `ga_engine.py` — [[遗传算法]]引擎

#### 基因编码

基因为 4 维浮点向量，对应 4 个 APF 控制参数：

$$\text{gene} = [K_{ATT},\ K_{REP},\ d_{range},\ \sigma_{rand}] \in \mathbb{R}^4$$

**参数物理边界（`np.clip` 严格约束，防止数值爆炸）**：

| 参数 | 下限 | 上限 | 物理含义 |
|------|------|------|----------|
| $K_{ATT}$ | 0.05 | 5.0 | 引力系数：过弱导致停滞，过强导致冲撞障碍 |
| $K_{REP}$ | 500 | 50000 | 斥力系数：过弱导致碰撞，过强导致绕路低效 |
| $d_{range}$ | 50 m | 500 m | 斥力感知范围，影响避障提前量 |
| $\sigma_{rand}$ | 0.01 | 1.0 | 随机力大小，打破 APF 局部死锁 |

#### 选择算子：锦标赛选择（Tournament Selection）

每次从种群随机采样 $k=3$ 个个体，选择其中适应度最高者为父本，重复 $N_{pop}$ 次构成父本池。

**物理直觉**：锦标赛规模 $k$ 控制"选择压力"。$k$ 越大，精英越容易被选中，但种群多样性降低，易引发 [[早熟收敛]]。$k=3$ 在探索与开发之间取得平衡。

#### 交叉算子：均匀交叉（Uniform Crossover）

对父本对 $(\mathbf{g}_1, \mathbf{g}_2)$，每个基因位 $j$ 以 50% 概率交换：

$$c_{1,j} = \begin{cases} g_{1,j} & \text{以概率 } 0.5 \\ g_{2,j} & \text{以概率 } 0.5 \end{cases}$$

**物理直觉**：交叉算子将不同个体各自探索到的"优良局部参数"进行混合重组，相当于将一架无人机的高效引力配置与另一架的安全斥力配置融合，系统地探索参数空间中的协同区域。

#### 变异算子：高斯变异（Gaussian Mutation）

对每个参数维度 $j$，以该维度范围的 $\sigma_{frac}$ 倍为标准差添加高斯噪声，并用 `np.clip` 裁剪：

$$g_j' = \text{clip}\!\left(g_j + \mathcal{N}(0,\ [\sigma_{frac} \cdot (u_j - l_j)]^2),\ l_j,\ u_j\right)$$

**物理直觉**：变异算子代表了无人机集群探索新空域、打破 APF 局部死锁的能力。当整个种群都收敛到同一个次优参数区域时，变异提供额外的随机扰动，使集群有机会跳出死锁并发现更优路径。这与 APF 中的 $\mathbf{F}_{rand}$（随机力）在物理意义上完全对应——二者都是"主动注入随机性"来对抗确定性系统的局部最小值问题。

#### 精英保留（Elitism）

每代将适应度最高的前 $N_{elite}=2$ 个个体直接复制到下一代，确保最优解不被随机算子破坏，保证单调收敛性。

---

### 2.4 `train.py` — 训练主脚本

```bash
# 快速训练（默认配置）
python train.py

# 自定义配置
python train.py --pop_size 50 --generations 60 --scenes 5 --seed 42
```

输出 `best_params.json`，格式：

```json
{
  "params": { "K_ATT": ..., "K_REP": ..., "REP_RANGE": ..., "RANDOM_FORCE": ... },
  "meta":   { "best_fitness": ..., "generations": ..., "elapsed_seconds": ... },
  "history": { "best_fitness": [...], "mean_fitness": [...] }
}
```

---

### 2.5 `demo.py` — 3D 可视化演示

```bash
python demo.py                          # 使用 best_params.json
python demo.py --params best_params.json --seed 7  # 指定种子
```

读取最优参数后，以 `headless=False` 模式初始化 `DroneSwarmEnv`，开启 PyVista 窗口实时渲染无人机轨迹。

---

## 3. 工作流总览

```
1. python train.py          # GA 进化 → best_params.json
2. python demo.py           # 读取最优参数 → PyVista 3D 演示
```

---

## 4. 关联概念

- [[人工势场法]] — 引力 + 斥力 + 随机力的速度场规划方法
- [[遗传算法]] — 模拟自然选择的元启发式优化框架
- [[适应度函数]] — 量化个体"优良程度"的评价指标
- [[早熟收敛]] — 种群多样性过早丧失，陷入局部最优的现象
