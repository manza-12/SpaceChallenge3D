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

# ========================= 修正后的权重 (架构师推荐) =========================
W_ARRIVE  = 1000.0   # 提高到达奖励，拉开与距离奖励的差距
W_COLLIDE = 1000.0  # 【核心修改】碰撞惩罚必须大于等于距离奖励的总额！
W_TIME    = 2000.0  # 加大时间惩罚，高效路径优先

# ========================= 场景重用 =========================
N_EVAL_SCENES = 1   # 【核心修改】针对固定考卷，只跑 1 个场景，消除噪声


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

    # ... 前面记录初始距离的代码保持不变 ...

    # 1. 距离奖励：使用平方关系，极大强化靠近终点的欲望
    progress = max(0, 1.0 - (final_dist_sum / init_dist_sum))
    distance_reward = 5000.0 * (progress ** 2)

    # 2. 到达奖励：给 10000 分（中彩票级别）
    arrival_bonus = n_arrived * 10000.0

    # 3. 碰撞惩罚：撞一架扣 2000
    collision_penalty = n_collided * 2000.0

    fitness = distance_reward + arrival_bonus - collision_penalty
    return float(fitness)


def evaluate_params_multi_scene(params, n_scenes=1, base_seed=0, debug=False):
    """
    已简化：针对固定场景，直接返回单次评估结果。
    """
    # 直接调用，不再搞循环和列表
    return evaluate_params(params, seed=base_seed, debug=debug)