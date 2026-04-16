import numpy as np

# ===================== 核心参数 =====================
K_ATT = 4.059339924559931
K_REP = 49128.90978015748
REP_RANGE = 500.0
RANDOM_FORCE = 0.01

# ===================== 【核心：引力和斥力逻辑完全对称，都是欧氏距离】 =====================
def calc_apf_force(ac_pos, target_pos, no_fly_zones, k_att=K_ATT, k_rep=K_REP, rep_range=REP_RANGE, random_force=RANDOM_FORCE):

    dx_goal = target_pos[0] - ac_pos[0]
    dy_goal = target_pos[1] - ac_pos[1]
    dz_goal = target_pos[2] - ac_pos[2]
    dist_to_goal = np.sqrt(dx_goal ** 2 + dy_goal ** 2 + dz_goal ** 2)
    if dist_to_goal > 1e-6:
        att_force = k_att * np.array([dx_goal, dy_goal, dz_goal])
    else:
        att_force = np.zeros(3)


    rep_force = np.zeros(3)
    for (obs_pos, obs_r) in no_fly_zones:
        dx = ac_pos[0] - obs_pos[0]
        dy = ac_pos[1] - obs_pos[1]
        dist_center = np.sqrt(dx ** 2 + dy ** 2)
        dist_edge = dist_center - obs_r

        if dist_edge < rep_range and dist_edge > 0.1:
            rep = k_rep * (1 / dist_edge - 1 / rep_range) / (dist_edge ** 2)
            rep_force += np.array([rep * dx, rep * dy, 0.0])

    # 3. 随机力和归一化
    random_force = np.random.randn(3) * random_force
    total_force = att_force + rep_force + random_force
    norm = np.linalg.norm(total_force)
    return total_force / norm if norm > 1e-6 else np.zeros(3)
