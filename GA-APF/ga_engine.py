"""
ga_engine.py
============
遗传算法（GA）引擎模块

优化目标
--------
自动搜索使适应度最大的 APF 控制参数组合：
    基因 = [K_ATT, K_REP, REP_RANGE, RANDOM_FORCE]

参数物理边界
------------
| 参数           | 下限    | 上限      | 物理含义                     |
|----------------|---------|-----------|------------------------------|
| K_ATT          | 0.05    | 5.0       | 引力过弱→停滞；过强→冲撞     |
| K_REP          | 500.0   | 50000.0   | 斥力过弱→碰撞；过强→绕路     |
| REP_RANGE      | 50.0    | 500.0     | 感知范围，m                  |
| RANDOM_FORCE   | 0.01    | 1.0       | 随机扰动，打破局部死锁        |

GA 算子设计
-----------
- 初始化：在参数空间均匀采样
- 选择  ：锦标赛选择（Tournament Selection），抗噪性强
- 交叉  ：均匀交叉（每个基因位独立 50% 概率交换）
- 变异  ：高斯变异（以参数范围的 σ_frac 为标准差），配合 np.clip 防爆炸
"""

import numpy as np

# ========================= 参数边界 =========================
PARAM_NAMES = ['K_ATT', 'K_REP', 'REP_RANGE', 'RANDOM_FORCE']

PARAM_BOUNDS = {
    'K_ATT':        (0.05,    15.0),
    'K_REP':        (500.0,   50000.0),
    'REP_RANGE':    (50.0,    500.0),
    'RANDOM_FORCE': (0.01,    1.0),
}

# ========================= 默认 GA 超参数 =========================
DEFAULT_POP_SIZE      = 200     # 种群大小
DEFAULT_N_GENERATIONS = 500    # 进化代数
DEFAULT_TOURNAMENT_K  = 3      # 锦标赛参与人数
DEFAULT_CROSSOVER_P   = 0.9    # 交叉概率
DEFAULT_MUTATION_P    = 0.6    # 每个个体的变异概率
DEFAULT_SIGMA_FRAC    = 0.1    # 高斯变异标准差 = σ_frac × (upper - lower)


# ========================= 基因编解码 =========================

def encode(params: dict) -> np.ndarray:
    """dict → 基因向量（float64 数组）。"""
    return np.array([params[k] for k in PARAM_NAMES], dtype=np.float64)


def decode(gene: np.ndarray) -> dict:
    """基因向量 → dict。"""
    return {k: float(v) for k, v in zip(PARAM_NAMES, gene)}


def clip_gene(gene: np.ndarray) -> np.ndarray:
    """严格裁剪基因到物理边界，防止数值爆炸。"""
    low  = np.array([PARAM_BOUNDS[k][0] for k in PARAM_NAMES])
    high = np.array([PARAM_BOUNDS[k][1] for k in PARAM_NAMES])
    return np.clip(gene, low, high)


# ========================= 种群初始化 =========================

def init_population(pop_size=200, seed=42):
    # 固定配置：20段，每段10个个体 → 总种群200
    SEGMENT_COUNT = 20
    NUM_PER_SEGMENT = 10
    # 校验种群数量必须是 20*10=200
    assert pop_size == SEGMENT_COUNT * NUM_PER_SEGMENT, "种群大小必须固定为200（20段×10个）"

    np.random.seed(seed)
    population = []

    def generate_param_values(param_name):
        """单个参数：均分20段 → 每段生成10个随机值"""
        low, high = PARAM_BOUNDS[param_name]
        # 生成20个等宽分段（21个端点 = 20段）
        segment_points = np.linspace(low, high, SEGMENT_COUNT + 1)
        param_values = []
        # 遍历每一段，段内随机生成10个值
        for i in range(SEGMENT_COUNT):
            left = segment_points[i]
            right = segment_points[i + 1]
            # 分段内随机生成10个个体
            values = np.random.uniform(left, right, NUM_PER_SEGMENT)
            param_values.extend(values)
        return param_values

    # 为4个参数分别生成 20段×10个 的值
    k_att_vals = generate_param_values("K_ATT")
    k_rep_vals = generate_param_values("K_REP")
    rep_range_vals = generate_param_values("REP_RANGE")
    rand_force_vals = generate_param_values("RANDOM_FORCE")

    # 组合成完整种群
    for i in range(pop_size):
        gene = [
            k_att_vals[i],
            k_rep_vals[i],
            rep_range_vals[i],
            rand_force_vals[i]
        ]
        population.append(gene)

    return np.array(population)


# ========================= 选择算子 =========================

def tournament_selection(population: np.ndarray,
                          fitness_scores: np.ndarray,
                          k: int = DEFAULT_TOURNAMENT_K) -> np.ndarray:
    """
    锦标赛选择（Tournament Selection）。

    从种群中随机抽取 k 个个体，选出适应度最高者作为父本。
    重复 pop_size 次，构成新的父本池。

    物理直觉：锦标赛规模 k 控制"选择压力"——k 越大，精英越容易被选中，
    但多样性降低，易引发[[早熟收敛]]。

    Parameters
    ----------
    population      : (N, 4)
    fitness_scores  : (N,)
    k               : 锦标赛规模

    Returns
    -------
    selected : (N, 4)  — 父本池
    """
    pop_size = len(population)
    selected = np.empty_like(population)
    for i in range(pop_size):
        contestants_idx = np.random.choice(pop_size, k, replace=False)
        best_idx        = contestants_idx[np.argmax(fitness_scores[contestants_idx])]
        selected[i]     = population[best_idx]
    return selected


# ========================= 交叉算子 =========================

def uniform_crossover(parent1: np.ndarray,
                       parent2: np.ndarray,
                       crossover_p: float = DEFAULT_CROSSOVER_P) -> tuple:
    """
    均匀交叉（Uniform Crossover）。

    每个基因位独立以 50% 概率从两个父本之一继承。

    物理直觉：交叉算子将不同个体各自发现的"优良局部参数"组合，
    相当于将一架无人机的引力配置与另一架的斥力配置融合，探索协同参数空间。

    Parameters
    ----------
    parent1, parent2 : (4,) 基因向量
    crossover_p      : 触发交叉的概率

    Returns
    -------
    child1, child2 : (4,) 两个子代
    """
    if np.random.rand() > crossover_p:
        return parent1.copy(), parent2.copy()

    mask   = np.random.rand(len(parent1)) < 0.5
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)
    return child1.copy(), child2.copy()


# ========================= 变异算子 =========================

def gaussian_mutation(gene: np.ndarray,
                       mutation_p: float   = DEFAULT_MUTATION_P,
                       sigma_frac: float   = DEFAULT_SIGMA_FRAC) -> np.ndarray:
    """
    高斯变异（Gaussian Mutation）。

    对每个参数维度，以 (upper - lower) × sigma_frac 为标准差添加高斯噪声，
    然后用 np.clip 严格裁剪到物理边界。

    物理直觉：变异算子代表了无人机集群探索新空域、打破 APF 局部死锁的能力。
    当整个种群都收敛到同一个次优参数区域（局部最小值）时，
    变异提供额外的随机扰动，使集群有机会跳出死锁并发现更优路径。
    这与 APF 中的 RANDOM_FORCE 在物理意义上完全对应。

    Parameters
    ----------
    gene       : (4,) 基因向量
    mutation_p : 该个体发生变异的概率
    sigma_frac : 高斯噪声标准差 = sigma_frac × (upper - lower)

    Returns
    -------
    mutated_gene : (4,) 裁剪后的基因向量
    """
    if np.random.rand() > mutation_p:
        return gene.copy()

    low    = np.array([PARAM_BOUNDS[k][0] for k in PARAM_NAMES])
    high   = np.array([PARAM_BOUNDS[k][1] for k in PARAM_NAMES])
    sigma  = (high - low) * sigma_frac
    noise  = np.random.randn(len(gene)) * sigma
    mutated = gene + noise
    return np.clip(mutated, low, high)   # 严格限制物理边界，防止数值爆炸


# ========================= 精英保留 =========================

def elitism(population: np.ndarray,
            fitness_scores: np.ndarray,
            n_elite: int = 2) -> tuple:
    """
    精英保留策略：提取适应度最高的前 n_elite 个个体，直接传入下一代。

    Returns
    -------
    elite_genes   : (n_elite, 4)
    elite_fitness : (n_elite,)
    """
    elite_idx    = np.argsort(fitness_scores)[-n_elite:][::-1]
    elite_genes  = population[elite_idx].copy()
    elite_fit    = fitness_scores[elite_idx].copy()
    return elite_genes, elite_fit


# ========================= 遗传算法主引擎类 =========================

class GeneticAlgorithm:
    """
    遗传算法引擎。

    Parameters
    ----------
    fitness_fn   : callable(params: dict) -> float
        适应度评估函数（接受参数字典，返回标量）
    pop_size     : int
    n_generations: int
    tournament_k : int
    crossover_p  : float
    mutation_p   : float
    sigma_frac   : float
    n_elite      : int   — 精英个体数（直接保留到下一代）
    seed         : int or None
    verbose      : bool  — 是否打印进化过程
    """

    def __init__(self,
                 fitness_fn,
                 pop_size      = DEFAULT_POP_SIZE,
                 n_generations = DEFAULT_N_GENERATIONS,
                 tournament_k  = DEFAULT_TOURNAMENT_K,
                 crossover_p   = DEFAULT_CROSSOVER_P,
                 mutation_p    = DEFAULT_MUTATION_P,
                 sigma_frac    = DEFAULT_SIGMA_FRAC,
                 n_elite       = 2,
                 seed          = None,
                 verbose       = True):
        self.fitness_fn    = fitness_fn
        self.pop_size      = pop_size
        self.n_generations = n_generations
        self.tournament_k  = tournament_k
        self.crossover_p   = crossover_p
        self.mutation_p    = mutation_p
        self.sigma_frac    = sigma_frac
        self.n_elite       = n_elite
        self.verbose       = verbose
        self.seed          = seed

        # 进化记录
        self.best_gene_history   = []   # 每代最优基因
        self.best_fit_history    = []   # 每代最优适应度
        self.mean_fit_history    = []   # 每代平均适应度

    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        """
        运行完整 GA 进化流程。

        Returns
        -------
        best_params : dict — 进化后的最优参数字典
        """
        # 1. 初始化种群
        population = init_population(self.pop_size, seed=self.seed)

        best_gene    = None
        best_fitness = -np.inf

        for gen in range(self.n_generations):
            # 2. 适应度评估
            params_list = [decode(gene) for gene in population]
            # 调用批量评估函数
            fitness_scores = self.fitness_fn(params_list)
            # 3. 更新全局最优
            gen_best_idx = int(np.argmax(fitness_scores))
            if fitness_scores[gen_best_idx] > best_fitness:
                best_fitness = fitness_scores[gen_best_idx]
                best_gene    = population[gen_best_idx].copy()

            # 4. 记录统计量
            self.best_gene_history.append(best_gene.copy())
            self.best_fit_history.append(best_fitness)
            self.mean_fit_history.append(float(np.mean(fitness_scores)))

            if self.verbose:
                print(
                    f"[GA] Gen {gen+1:3d}/{self.n_generations} | "
                    f"Best={best_fitness:8.2f} | "
                    f"Mean={np.mean(fitness_scores):8.2f} | "
                    f"Params: K_ATT={best_gene[0]:.3f}  "
                    f"K_REP={best_gene[1]:.1f}  "
                    f"REP_RANGE={best_gene[2]:.1f}  "
                    f"RANDOM_FORCE={best_gene[3]:.4f}"
                )

            # 5. 精英保留
            elite_genes, elite_fit = elitism(population, fitness_scores, self.n_elite)

            # 6. 锦标赛选择
            parents = tournament_selection(population, fitness_scores, self.tournament_k)

            # 7. 交叉 + 变异 → 新种群
            new_pop = []
            idx = 0
            while len(new_pop) < self.pop_size - self.n_elite:
                p1 = parents[idx % len(parents)]
                p2 = parents[(idx + 1) % len(parents)]
                c1, c2 = uniform_crossover(p1, p2, self.crossover_p)
                c1 = gaussian_mutation(c1, self.mutation_p, self.sigma_frac)
                c2 = gaussian_mutation(c2, self.mutation_p, self.sigma_frac)
                new_pop.append(c1)
                if len(new_pop) < self.pop_size - self.n_elite:
                    new_pop.append(c2)
                idx += 2

            # 8. 精英直接注入
            population = np.vstack([elite_genes, np.array(new_pop)])

        if self.verbose:
            print(f"\n[OK] GA 进化完成！最优适应度 = {best_fitness:.2f}")
            best_params = decode(best_gene)
            for k, v in best_params.items():
                print(f"   {k:15s} = {v}")

        return decode(best_gene)
