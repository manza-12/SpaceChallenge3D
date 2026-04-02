"""
uav_model.py
============
DroneSwarmEnv: 无人机集群环境类
- 封装物理运动与人工势场法（APF）逻辑
- 支持 headless=True（无头模式），用于 GA 高频适应度评估
- 支持 Early Stopping：所有无人机到达目标或全部碰撞禁飞区时提前终止
"""

import numpy as np

# ========================= 场景常量 =========================
N_AIRCRAFT    = 10          # 无人机数量
FLIGHT_SPEED  = 40.0        # 飞行速度 (m/s)
DT            = 0.05        # 时间步长 (s)
MAX_STEPS     = 2500        # 最大仿真步数
ARRIVE_MARGIN = 20.0        # 到达判定额外余量 (m)

# 空域边界
BOUNDS_MIN = np.array([0.0,    0.0,   0.0])
BOUNDS_MAX = np.array([4000.0, 500.0, 500.0])

# 禁飞区生成范围
NFZ_X_RANGE = (1500.0, 3000.0)
NFZ_Y_RANGE = (0.0,    500.0)
NFZ_N       = 5
NFZ_R_MIN   = 50.0
NFZ_R_MAX   = 100.0

# 目标区生成范围
TARGET_X_RANGE = (3800.0, 3995.0)
TARGET_Y_RANGE = (0.0,    50.0)
TARGET_Z       = 250.0
TARGET_RADIUS  = 20.0

# 无人机初始生成范围（按照比赛规范）
INIT_X_RANGE = (0.0,  50.0)
INIT_Y_RANGE = (0.0,  10.0)
INIT_Z_RANGE = (55.0, 65.0)   # 初始高度 60±5 m


# ========================= 场景生成工具函数 =========================

def _check_cylinder_overlap(pos1, r1, pos2, r2):
    """检查两圆柱在 XY 平面上是否重叠。"""
    dist = np.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)
    return dist < (r1 + r2)


def generate_no_fly_zones(n=NFZ_N, x_range=NFZ_X_RANGE, y_range=NFZ_Y_RANGE, rng=None):
    """
    生成 n 个不重叠的圆柱形禁飞区。
    rng: np.random.RandomState — 局部随机生成器，不污染全局状态。
    返回：list of (center_pos[3], radius)
    """
    _rng = rng if rng is not None else np.random
    zones = []
    for _ in range(n):
        for _ in range(200):   # 最多尝试 200 次
            radius = _rng.uniform(NFZ_R_MIN, NFZ_R_MAX)
            pos = np.array([
                _rng.uniform(*x_range),
                _rng.uniform(*y_range),
                250.0
            ])
            overlap = any(_check_cylinder_overlap(pos, radius, z[0], z[1]) for z in zones)
            if not overlap:
                zones.append((pos, radius))
                break
    return zones


def generate_target(rng=None):
    """
    在规定范围内随机生成目标位置。
    rng: np.random.RandomState — 局部随机生成器。
    返回：(target_pos[3], target_radius)
    """
    _rng = rng if rng is not None else np.random
    pos = np.array([
        _rng.uniform(*TARGET_X_RANGE),
        _rng.uniform(*TARGET_Y_RANGE),
        TARGET_Z
    ])
    return pos, TARGET_RADIUS


# ========================= 核心环境类 =========================

class DroneSwarmEnv:
    """
    无人机集群仿真环境。

    Parameters
    ----------
    params : dict
        APF 控制参数，包含键：
        - 'K_ATT'       : 引力系数
        - 'K_REP'       : 斥力系数
        - 'REP_RANGE'   : 斥力作用范围 (m)
        - 'RANDOM_FORCE': 随机力大小
    headless : bool
        True = 无头模式（禁用 PyVista，用于 GA 评估）
        False = 开启 PyVista 3D 可视化
    no_fly_zones : list or None
        若 None 则自动随机生成；可由外部传入固定场景
    target : tuple or None
        (pos, radius)；None 则自动随机生成
    seed : int or None
        随机种子，用于复现
    """

    def __init__(self, params, headless=True, no_fly_zones=None, target=None, seed=None):
        # ------------------------------------------------------------------ #
        # Bug Fix 2: 使用独立 RandomState，彻底隔离全局 numpy 随机状态。
        # 原代码用 np.random.seed() 重置全局状态，导致同一代所有个体
        # 共享完全相同的随机扰动序列，使得得分无法区分。
        # ------------------------------------------------------------------ #
        rng_seed = seed if seed is not None else np.random.randint(0, 2**31)
        self.rng = np.random.RandomState(rng_seed)

        # -- APF 参数 --
        self.k_att        = float(params.get('K_ATT',        0.5))
        self.k_rep        = float(params.get('K_REP',    15000.0))
        self.rep_range    = float(params.get('REP_RANGE',   250.0))
        self.random_force = float(params.get('RANDOM_FORCE',  0.15))

        self.headless = headless

        # -- 场景初始化（使用局部 rng，不污染全局状态）--
        self.no_fly_zones = no_fly_zones if no_fly_zones is not None else generate_no_fly_zones(rng=self.rng)
        if target is not None:
            self.target_pos, self.target_radius = target
        else:
            self.target_pos, self.target_radius = generate_target(rng=self.rng)

        self.arrive_threshold = self.target_radius + ARRIVE_MARGIN

        # -- 无人机状态 --
        self._init_drones()

        # -- 统计量 --
        self.step_count    = 0
        self.arrived_mask  = np.zeros(N_AIRCRAFT, dtype=bool)   # 到达标志
        self.collided_mask = np.zeros(N_AIRCRAFT, dtype=bool)   # 碰撞标志
        self.done          = False

        # -- 可视化（仅非无头模式） --
        if not self.headless:
            self._init_render()

    # ------------------------------------------------------------------ #
    #  初始化                                                               #
    # ------------------------------------------------------------------ #

    def _init_drones(self):
        """按比赛规范随机初始化无人机位置（使用局部 rng）。"""
        self.positions = np.column_stack([
            self.rng.uniform(INIT_X_RANGE[0], INIT_X_RANGE[1], N_AIRCRAFT),
            self.rng.uniform(INIT_Y_RANGE[0], INIT_Y_RANGE[1], N_AIRCRAFT),
            self.rng.uniform(INIT_Z_RANGE[0], INIT_Z_RANGE[1], N_AIRCRAFT),
        ])

    def _init_render(self):
        """初始化 PyVista 渲染器（仅可视化模式）。"""
        import pyvista as pv
        import pyvista as pv
        pv.set_error_output_file('nul')

        self.plotter = pv.Plotter()
        self.plotter.set_background('white')

        # 空域边框
        bounds_box = pv.Box(bounds=[0, 4000, 0, 500, 0, 500])
        self.plotter.add_mesh(bounds_box, color='lightgray', opacity=0.1, style='surface')
        self.plotter.show_bounds(
            bounds=[0, 4000, 0, 500, 0, 500],
            grid='back', location='outer', ticks='outside',
            xtitle='航向 (m)', ytitle='横向 (m)', ztitle='高度 (m)',
            font_size=10, color='gray'
        )

        # 禁飞区
        for pos, radius in self.no_fly_zones:
            cyl = pv.Cylinder(center=pos, direction=[0, 0, 1], radius=radius, height=500)
            self.plotter.add_mesh(cyl, color='red', opacity=0.3)

        # 目标区
        tgt_cyl = pv.Cylinder(
            center=self.target_pos, direction=[0, 0, 1],
            radius=self.target_radius, height=500
        )
        self.plotter.add_mesh(tgt_cyl, color='yellow', opacity=0.5)

        # 飞行器点云
        import pyvista as pv
        self._pv_points = pv.PolyData(self.positions.copy())
        cmap_list = ['green'] * 2 + ['blue'] * 8
        self._aircraft_actor = self.plotter.add_points(
            self._pv_points,
            scalars=np.arange(N_AIRCRAFT),
            cmap=cmap_list,
            point_size=8,
            render_points_as_spheres=True,
            show_scalar_bar=False
        )

        # 轨迹
        MAX_TRAJ = 600
        self._traj_history  = [[] for _ in range(N_AIRCRAFT)]
        self._traj_actors   = [None] * N_AIRCRAFT
        self._max_traj      = MAX_TRAJ
        traj_colors = [
            [0,255,0],[0,180,0],[0,0,255],[0,100,255],[0,180,255],
            [30,0,255],[80,0,255],[0,220,220],[60,150,255],[100,100,255]
        ]
        self._traj_colors = traj_colors

        self.plotter.camera_position = 'iso'
        self.plotter.reset_camera()
        self.plotter.show(interactive_update=True, auto_close=False)

    # ------------------------------------------------------------------ #
    #  APF 核心                                                            #
    # ------------------------------------------------------------------ #

    def _calc_apf_force(self, ac_pos):
        """
        计算单架无人机在当前位置的合力方向（归一化）。
        严格还原队友《人工势场法.py》的原始数学模型：
          - 引力 = K_ATT × 位移向量（线性，有量纲）
          - 斥力方向 = (rep * dx, rep * dy)，未二次归一化

        Returns
        -------
        np.ndarray shape (3,) — 归一化速度方向向量
        """
        # 1. 引力：线性正比于到目标的位移向量（严格还原队友原始模型）
        dx_goal = self.target_pos[0] - ac_pos[0]
        dy_goal = self.target_pos[1] - ac_pos[1]
        dz_goal = self.target_pos[2] - ac_pos[2]
        dist_to_goal = np.sqrt(dx_goal ** 2 + dy_goal ** 2 + dz_goal ** 2)
        if dist_to_goal > 1e-6:
            att_force = self.k_att * np.array([dx_goal, dy_goal, dz_goal])
        else:
            att_force = np.zeros(3)

        # 2. 斥力：严格还原队友原始模型（rep_force 方向未归一化）
        rep_force = np.zeros(3)
        for (obs_pos, obs_r) in self.no_fly_zones:
            dx = ac_pos[0] - obs_pos[0]
            dy = ac_pos[1] - obs_pos[1]
            dist_center = np.sqrt(dx ** 2 + dy ** 2)
            dist_edge   = dist_center - obs_r

            if 0.1 < dist_edge < self.rep_range:
                rep = self.k_rep * (1 / dist_edge - 1 / self.rep_range) / (dist_edge ** 2)
                rep_force += np.array([rep * dx, rep * dy, 0.0])

        # 3. 随机扰动力（使用局部 rng，不污染全局状态）
        rand_f = self.rng.randn(3) * self.random_force

        total = att_force + rep_force + rand_f
        norm  = np.linalg.norm(total)
        return total / norm if norm > 1e-6 else np.zeros(3)

    # ------------------------------------------------------------------ #
    #  仿真步进                                                             #
    # ------------------------------------------------------------------ #

    def step(self):
        """
        推进仿真一步（DT 秒）。
        更新位置、检测碰撞与到达，触发 Early Stopping。

        Returns
        -------
        done : bool  — 是否提前终止
        info : dict  — 当前帧统计信息
        """
        if self.done:
            return True, self._build_info()

        # -- 位置更新（仅更新仍在飞行的无人机）--
        active_mask = ~self.arrived_mask & ~self.collided_mask
        for i in np.where(active_mask)[0]:
            direction = self._calc_apf_force(self.positions[i])
            self.positions[i] += direction * FLIGHT_SPEED * DT

        # -- 边界约束 --
        self.positions = np.clip(self.positions, BOUNDS_MIN, BOUNDS_MAX)

        self.step_count += 1

        # -- 碰撞检测（进入禁飞区圆柱 XY 范围即视为碰撞）--
        for i in np.where(active_mask)[0]:
            for (obs_pos, obs_r) in self.no_fly_zones:
                dist_xy = np.sqrt(
                    (self.positions[i, 0] - obs_pos[0]) ** 2 +
                    (self.positions[i, 1] - obs_pos[1]) ** 2
                )
                if dist_xy < obs_r:
                    self.collided_mask[i] = True
                    break

        # -- 到达检测 --
        dists = np.linalg.norm(self.target_pos - self.positions, axis=1)
        newly_arrived = (~self.arrived_mask) & (~self.collided_mask) & (dists < self.arrive_threshold)
        self.arrived_mask |= newly_arrived

        # -- Early Stopping 条件 --
        all_arrived  = np.all(self.arrived_mask | self.collided_mask)
        all_collided = np.all(self.collided_mask)
        max_reached  = self.step_count >= MAX_STEPS

        if all_arrived or all_collided or max_reached:
            self.done = True

        # -- 可视化更新（仅渲染模式）--
        if not self.headless:
            self._render_step()

        return self.done, self._build_info()

    def _build_info(self):
        """返回当前仿真状态字典。"""
        return {
            'step':          self.step_count,
            'n_arrived':     int(np.sum(self.arrived_mask)),
            'n_collided':    int(np.sum(self.collided_mask)),
            'n_active':      int(np.sum(~self.arrived_mask & ~self.collided_mask)),
            'done':          self.done,
        }

    # ------------------------------------------------------------------ #
    #  完整回合                                                             #
    # ------------------------------------------------------------------ #

    def run_episode(self):
        """
        运行完整一个回合，直到 done。
        适用于 GA 适应度评估（headless=True）。

        Returns
        -------
        info : dict — 回合终止时的统计信息
        """
        while not self.done:
            done, info = self.step()
        return info

    # ------------------------------------------------------------------ #
    #  可视化内部方法                                                        #
    # ------------------------------------------------------------------ #

    def _render_step(self):
        """更新 PyVista 渲染（点云 + 轨迹 + 刷新）。"""
        import pyvista as pv

        # 更新轨迹
        for i in range(N_AIRCRAFT):
            self._traj_history[i].append(self.positions[i].copy())
            if len(self._traj_history[i]) > self._max_traj:
                self._traj_history[i].pop(0)

            if len(self._traj_history[i]) >= 2:
                pts   = np.array(self._traj_history[i])
                n_pts = len(pts)
                traj_line        = pv.PolyData()
                traj_line.points = pts
                traj_line.lines  = np.hstack([[2, j, j+1] for j in range(n_pts - 1)])

                if self._traj_actors[i] is None:
                    self._traj_actors[i] = self.plotter.add_mesh(
                        traj_line,
                        color=self._traj_colors[i],
                        line_width=2, opacity=0.8
                    )
                else:
                    self._traj_actors[i].GetMapper().SetInputData(traj_line)

        # 更新点云（防闪烁）
        self._pv_points.points = self.positions
        self._pv_points.Modified()
        self.plotter.update()

    def close(self):
        """关闭渲染窗口（仅可视化模式）。"""
        if not self.headless:
            self.plotter.close()
