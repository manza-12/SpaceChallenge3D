"""
fitness.py
==========
适应度函数模块（GA-APF 优化目标）
- 包含旧版评估函数（保留作为备份）
- 包含新版归一化评估函数（符合老师要求）
- 包含多进程并行适配函数
"""
import numpy as np
from uav_model import DroneSwarmEnv, MAX_STEPS

# ===================== 旧版权重常量（保留作为备份）=====================
W_ARRIVE = 1000.0
W_COLLIDE = 1000.0
W_TIME = 2000.0

# ===================== 场景重用常量（保留作为备份）=====================
N_EVAL_SCENES = 1


# ===================== 【旧版】单场景评估函数（保留作为备份）=====================
def evaluate_params(params, no_fly_zones=None, target=None, seed=None, debug=False):
    """
    旧版评估函数（保留作为备份，随时可以切回）
    """
    env = DroneSwarmEnv(
        params,
        headless=True,
        no_fly_zones=no_fly_zones,
        target=target,
        seed=seed,
        record_trajectory=False
    )

    init_dists = np.linalg.norm(env.target_pos - env.positions, axis=1)
    init_dist_sum = init_dists.sum()
    if debug:
        print(f"    [DEBUG] 初始总距离之和 = {init_dist_sum:.1f} m")

    info = env.run_episode()

    final_dists = np.linalg.norm(env.target_pos - env.positions, axis=1)
    final_dist_sum = final_dists.sum()
    n_arrived = info['n_arrived']
    n_collided = info['n_collided']
    step_count = info['step']
    if debug:
        print(f"    [DEBUG] 最终总距离之和 = {final_dist_sum:.1f} m  "
              f"steps={step_count}  到达={n_arrived}  碰撞={n_collided}")

    progress = max(0, 1.0 - (final_dist_sum / init_dist_sum))
    distance_reward = 5000.0 * (progress ** 2)
    arrival_bonus = n_arrived * 10000.0
    collision_penalty = n_collided * 2000.0
    fitness = distance_reward + arrival_bonus - collision_penalty
    return float(fitness)


# ===================== 【旧版】多场景评估函数（保留作为备份）=====================
def evaluate_params_multi_scene(params, n_scenes=1, base_seed=0, debug=False):
    """
    旧版多场景评估函数（保留作为备份）
    """
    return evaluate_params(params, seed=base_seed, debug=debug)


# ===================== 【新版】归一化适应度评估函数（老师要求的方案）=====================
def evaluate_params_normalized(params, no_fly_zones=None, target=None, seed=None, debug=False):
    """
    归一化适应度评估函数
    核心特点：
    1. 所有指标统一映射到 [0, 1] 区间，无量纲化
    2. 所有指标转为正向指标（值越大越好）
    3. 权重总和为1，物理意义100%清晰
    4. 对安全和任务完成加平方项，放大硬约束优势
    """
    # 1. 初始化环境（和原来完全一致，保证逻辑不变）
    env = DroneSwarmEnv(
        params,
        headless=True,
        no_fly_zones=no_fly_zones,
        target=target,
        seed=seed,
        record_trajectory=False  # 训练时强制关闭轨迹，提升效率
    )

    # 2. 记录起飞前的初始总距离（用于路径效率计算）
    init_dists = np.linalg.norm(env.target_pos - env.positions, axis=1)
    init_dist_sum = init_dists.sum()
    if debug:
        print(f"    [DEBUG] 初始总距离之和 = {init_dist_sum:.1f} m")

    # 3. 运行物理仿真（和原来完全一致）
    info = env.run_episode()

    # 4. 提取仿真结束后的核心数据
    final_dists = np.linalg.norm(env.target_pos - env.positions, axis=1)
    final_dist_sum = final_dists.sum()
    n_arrived = info['n_arrived']
    n_collided = info['n_collided']
    step_count = info['step']
    n_total = len(env.positions)  # 总无人机数（固定10架）

    if debug:
        print(f"    [DEBUG] 最终总距离之和 = {final_dist_sum:.1f} m  "
              f"steps={step_count}  到达={n_arrived}/{n_total}  碰撞={n_collided}/{n_total}")

    # ===================== 5. 四个指标的归一化计算 =====================
    # 指标1：安全合规率
    safety_rate = (n_total - n_collided) / n_total
    safety_score = (safety_rate ** 2) * 0.35

    # 指标2：任务完成率
    completion_rate = n_arrived / n_total
    completion_score = (completion_rate ** 2) * 0.35

    # 指标3：路径趋近效率
    if init_dist_sum > 1e-6:
        path_efficiency = max(0.0, min(1.0, (init_dist_sum - final_dist_sum) / init_dist_sum))
    else:
        path_efficiency = 0.0
    path_score = path_efficiency * 0.20

    # 指标4：时间效率
    if MAX_STEPS > 0:
        time_efficiency = max(0.0, min(1.0, (MAX_STEPS - step_count) / MAX_STEPS))
    else:
        time_efficiency = 0.0
    time_score = time_efficiency * 0.10

    fitness = safety_score + completion_score + path_score + time_score

    # ===================== 7. 工程化兜底规则（强化硬约束）=====================
    # 如果全机碰撞 或 全机未到达，适应度直接置0
    if n_collided == n_total or n_arrived == 0:
        fitness = 0.0
        if debug:
            print(f"    [DEBUG] 触发兜底规则：全机碰撞或全机未到达，适应度置0")

    if debug:
        print(f"    [DEBUG] 归一化指标：安全={safety_rate:.3f}  完成={completion_rate:.3f}  "
              f"路径={path_efficiency:.3f}  时间={time_efficiency:.3f}")
        print(f"    [DEBUG] 加权得分：安全={safety_score:.3f}  完成={completion_score:.3f}  "
              f"路径={path_score:.3f}  时间={time_score:.3f}")
        print(f"    [DEBUG] 最终适应度 = {fitness:.6f}")

    return float(fitness)


# ===================== 【新版】多场景归一化评估函数（适配GA引擎）=====================
def evaluate_params_normalized_multi(params, n_scenes=1, base_seed=42, debug=False):
    """
    多场景归一化评估（适配GA引擎的批量评估）
    对同一组参数，在n_scenes个不同场景下评估，取平均适应度
    """
    fitness_list = []
    for i in range(n_scenes):
        scene_seed = base_seed + i
        fit = evaluate_params_normalized(
            params,
            seed=scene_seed,
            debug=(debug and i == 0)  # 仅对第一个场景打印debug
        )
        fitness_list.append(fit)
    return float(np.mean(fitness_list))


# ===================== 【核心】多进程并行适配函数（必须保留）=====================
def _single_eval_wrapper(params_tuple):

    import numpy as np
    from uav_model import DroneSwarmEnv  # 函数内部导入，避免进程启动时的全局依赖问题
    params, base_seed, debug = params_tuple


    # 导入我们写好的归一化评估函数
    from fitness import evaluate_params_normalized
    params, base_seed, debug = params_tuple

    # 直接调用归一化函数，逻辑完全统一，不会重复
    fitness = evaluate_params_normalized(
        params,
        seed=base_seed,
        debug=debug
    )

    return float(fitness)