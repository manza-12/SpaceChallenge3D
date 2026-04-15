"""
人工势场法.py
============
APF 核心逻辑：calc_apf_force(ac_pos, target_pos, no_fly_zones, params)
其余代码（可视化/轨迹）已迁移至 simulation_3d.py，演示入口移至 demo.py。
"""

import numpy as np


# ===================== 核心参数（默认值） =====================
PARAMS = {
    'K_ATT':        0.5,
    'K_REP':    15000.0,
    'REP_RANGE':   250.0,
    'RANDOM_FORCE':   0.15,
}


# ===================== 辅助函数 =====================
def check_cylinder_overlap(pos1, r1, pos2, r2):
    dist = np.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)
    return dist < (r1 + r2)


# ===================== APF 核心 =====================
def calc_apf_force(ac_pos, target_pos, no_fly_zones, params):
    """
    计算单架飞行器受到的人工势场合力（归一化）。
    params 键名：K_ATT / K_REP / REP_RANGE / RANDOM_FORCE
    """
    dx_goal = target_pos[0] - ac_pos[0]
    dy_goal = target_pos[1] - ac_pos[1]
    dz_goal = target_pos[2] - ac_pos[2]
    dist_to_goal = np.sqrt(dx_goal ** 2 + dy_goal ** 2 + dz_goal ** 2)
    if dist_to_goal > 1e-6:
        att_force = params['K_ATT'] * np.array([dx_goal, dy_goal, dz_goal])
    else:
        att_force = np.zeros(3)

    rep_force = np.zeros(3)
    for (obs_pos, obs_r) in no_fly_zones:
        dx = ac_pos[0] - obs_pos[0]
        dy = ac_pos[1] - obs_pos[1]
        dist_center = np.sqrt(dx ** 2 + dy ** 2)
        dist_edge   = dist_center - obs_r

        if dist_edge < params['REP_RANGE'] and dist_edge > 0.1:
            rep = params['K_REP'] * (1 / dist_edge - 1 / params['REP_RANGE']) / (dist_edge ** 2)
            rep_force += np.array([rep * dx, rep * dy, 0.0])

    random_force = np.random.randn(3) * params['RANDOM_FORCE']
    total_force  = att_force + rep_force + random_force
    norm = np.linalg.norm(total_force)
    return total_force / norm if norm > 1e-6 else np.zeros(3)
