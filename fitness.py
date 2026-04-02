"""
fitness.py
==========
适应度函数模块（GA-APF 优化目标）

适应度设计原则
--------------
1. **到达奖励**：每架无人机成功到达目标区，给予正奖励（最高权重）。
2. **碰撞惩罚**：每架无人机进入禁飞区，给予严厉负惩罚（鼓励安全路径）。
3. **时间步惩罚**：消耗的总时间步越多，惩罚越大（鼓励高效路径）。

适应度公式
----------
    fitness = W_ARRIVE  × n_arrived
            - W_COLLIDE × n_collided
            - W_TIME    × (step_count / MAX_STEPS)

取值越高代表性能越好。
"""

import numpy as np
from uav_model import DroneSwarmEnv, MAX_STEPS

# ========================= 适应度权重 =========================
W_ARRIVE  = 100.0   # 每架到达目标的奖励
W_COLLIDE = 80.0    # 每架碰撞禁飞区的惩罚
W_TIME    = 30.0    # 归一化时间步的惩罚系数（满步扣满分）

# ========================= 场景重用（减少随机方差）==============
N_EVAL_SCENES = 3   # 对每组参数运行多少个不同场景取平均


def evaluate_params(params, no_fly_zones=None, target=None, seed=None, debug=False):
    import numpy as np
    env  = DroneSwarmEnv(params, headless=True,
                         no_fly_zones=no_fly_zones, target=target, seed=seed)

    # 1. 记录起飞前的初始总距离
    init_dists = np.linalg.norm(env.target_pos - env.positions, axis=1)
    init_dist_sum = init_dists.sum()

    if debug:
        print(f"    [DEBUG] 初始总距离之和 = {init_dist_sum:.1f} m")

    # 2. 运行物理仿真
    info = env.run_episode()

    # 3. 记录坠毁/结束时的最终总距离
    final_dists = np.linalg.norm(env.target_pos - env.positions, axis=1)
    final_dist_sum = final_dists.sum()

    n_arrived  = info['n_arrived']
    n_collided = info['n_collided']
    step_count = info['step']

    if debug:
        print(f"    [DEBUG] 最终总距离之和 = {final_dist_sum:.1f} m  "
              f"steps={step_count}  到达={n_arrived}  碰撞={n_collided}")

    # ==========================================
    # 核心修复：加入连续的距离奖励！(满分1000分)
    # 飞得越近，得分越高。这给了 GA 进化的方向（梯度）
    # ==========================================
    distance_reward = 1000.0 * (1.0 - (final_dist_sum / init_dist_sum))

    fitness = (
        distance_reward
        + W_ARRIVE  * n_arrived
        - W_COLLIDE * n_collided
        - W_TIME    * (step_count / MAX_STEPS)
    )
    return float(fitness)


def evaluate_params_multi_scene(params, n_scenes=N_EVAL_SCENES, base_seed=0, debug=False):
    """
    在 n_scenes 个不同随机场景上评估参数，返回平均适应度。
    通过多场景平均降低场景随机性带来的噪声，使 GA 收敛更稳定。

    Parameters
    ----------
    params : dict
    n_scenes : int   — 评估的场景数量
    base_seed : int  — 基础随机种子
    debug : bool     — 是否打印 debug 信息

    Returns
    -------
    mean_fitness : float
    """
    scores = []
    for s in range(n_scenes):
        seed = base_seed + s * 1000   # 每场景用不同种子
        scores.append(evaluate_params(params, seed=seed, debug=(debug and s == 0)))
    return float(np.mean(scores))
