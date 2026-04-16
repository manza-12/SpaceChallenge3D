"""
多智能体一致性算法
用于集群智能飞行器的协同控制

算法包括：
1. 位置一致性：使飞行器保持聚集
2. 速度一致性：使飞行器速度对齐
3. 时间一致性：使集群落地时间差最小
4. 目标吸引：引导飞行器朝向目标区域
5. 避障：避免与禁飞区碰撞
6. 边界避让：避免飞出空域边界

未来将与MATLAB的RRT*算法结合，实现路径规划的仿真
"""

import numpy as np
from typing import List, Tuple, Optional
from apf_utils import calc_apf_force

# 数值稳定性常数
EPSILON = 1e-6

class ConsensusController:
    """
    多智能体一致性控制器

    采用分布式一致性协议，每个智能体根据邻居信息更新自身状态，
    最终实现位置、速度和时间的一致性，并朝向目标运动。
    """

    def __init__(self,
                 n_agents: int,
                 position_gain: float = 0.1,
                 velocity_gain: float = 0.05,
                 time_gain: float = 0.01,
                 target_gain: float = 0.2,
                 obstacle_gain: float = 0.5,
                 communication_range: float = 500.0,
                 desired_spacing: float = 50.0,
                 # 人工势场参数
                 k_att: float = 0.5,
                 k_rep: float = 15000.0,
                 rep_range: float = 250.0,
                 random_force: float = 0.15,
                 # 障碍物参数
                 cylinder_height: float = 500.0,
                 vertical_avoidance_range: float = 250.0,
                 vertical_repulsion_range: float = 50.0,
                 # 边界参数
                 boundary_buffer: float = 50.0):
        """
        初始化一致性控制器

        参数：
            n_agents: 智能体数量
            position_gain: 位置一致性增益
            velocity_gain: 速度一致性增益
            time_gain: 时间一致性增益
            target_gain: 目标吸引增益
            obstacle_gain: 障碍排斥增益
            communication_range: 通信范围（米），超过此距离的智能体无法通信
            desired_spacing: 期望的智能体间距离（米）
            k_att: 人工势场引力增益
            k_rep: 人工势场斥力增益
            rep_range: 斥力作用范围
            random_force: 随机力大小
            cylinder_height: 圆柱形障碍物高度（米）
            vertical_avoidance_range: 垂直避障范围（米）
            vertical_repulsion_range: 垂直排斥范围（米）
            boundary_buffer: 边界缓冲距离（米）
        """
        self.n_agents = n_agents
        self.position_gain = position_gain
        self.velocity_gain = velocity_gain
        self.time_gain = time_gain
        self.target_gain = target_gain
        self.obstacle_gain = obstacle_gain
        self.communication_range = communication_range
        self.desired_spacing = desired_spacing
        
        # 人工势场参数
        self.k_att = k_att
        self.k_rep = k_rep
        self.rep_range = rep_range
        self.random_force = random_force

        # 障碍物参数
        self.cylinder_height = cylinder_height
        self.vertical_avoidance_range = vertical_avoidance_range
        self.vertical_repulsion_range = vertical_repulsion_range

        # 边界参数
        self.boundary_buffer = boundary_buffer

        # 通信拓扑邻接矩阵（动态更新）
        self.adjacency_matrix = np.zeros((n_agents, n_agents))
        # 期望到达时间
        self.desired_times = np.zeros(n_agents)
        # 权重矩阵（用于加权一致性算法）
        self.weight_matrix = np.zeros((n_agents, n_agents))

    def update_communication_topology(self, positions: np.ndarray) -> None:
        """
        根据智能体位置更新通信拓扑

        基于距离的通信：如果两个智能体之间的距离小于通信范围，则可以通信
        邻接矩阵A[i,j] = 1 表示智能体i能接收智能体j的信息
        """
        # 计算所有智能体间的距离矩阵
        # positions形状为(n_agents, 3)
        diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]  # (n,n,3)
        distances = np.linalg.norm(diff, axis=2)  # (n,n)

        # 创建邻接矩阵（对称，无自环）
        self.adjacency_matrix = (distances < self.communication_range).astype(float)
        np.fill_diagonal(self.adjacency_matrix, 0)  # 移除自环

        # 计算权重矩阵（基于距离的权重）
        self.weight_matrix = np.zeros((self.n_agents, self.n_agents))
        for i in range(self.n_agents):
            neighbors = np.where(self.adjacency_matrix[i] > 0)[0]
            if len(neighbors) > 0:
                # 基于距离的权重，距离越近权重越大
                for j in neighbors:
                    dist = distances[i, j]
                    if dist > EPSILON:
                        self.weight_matrix[i, j] = 1.0 / dist
                # 归一化权重
                total_weight = np.sum(self.weight_matrix[i, neighbors])
                if total_weight > EPSILON:
                    self.weight_matrix[i, neighbors] /= total_weight

    def compute_consensus_force(self,
                               positions: np.ndarray,
                               velocities: np.ndarray) -> np.ndarray:
        """
        计算一致性控制力（速度增量）

        包含三个部分：
        1. 位置一致性：使智能体向邻居的平均位置移动
        2. 速度一致性：使智能体速度与邻居平均速度对齐
        3. 间距保持：避免智能体间距离过近

        返回：
            forces: 形状为(n_agents, 3)的控制力数组
        """
        n = self.n_agents
        forces = np.zeros((n, 3))

        # 如果没有邻居，则返回零力
        if np.sum(self.adjacency_matrix) == 0:
            return forces

        # 计算每个智能体的邻居数量（度）
        degrees = np.sum(self.adjacency_matrix, axis=1)

        for i in range(n):
            # 获取智能体i的邻居索引
            neighbors = np.where(self.adjacency_matrix[i] > 0)[0]

            if len(neighbors) == 0:
                continue

            # 位置一致性：向邻居的平均位置移动（加权平均）
            neighbor_positions = positions[neighbors]
            weights = self.weight_matrix[i, neighbors]
            weighted_pos = np.sum(neighbor_positions * weights[:, np.newaxis], axis=0)
            pos_consensus = weighted_pos - positions[i]

            # 速度一致性：与邻居平均速度对齐（加权平均）
            neighbor_velocities = velocities[neighbors]
            weighted_vel = np.sum(neighbor_velocities * weights[:, np.newaxis], axis=0)
            vel_consensus = weighted_vel - velocities[i]

            # 间距保持：避免与邻居距离过近
            spacing_force = np.zeros(3)
            for j in neighbors:
                diff = positions[i] - positions[j]
                dist = np.linalg.norm(diff)
                if dist < self.desired_spacing and dist > EPSILON:
                    # 排斥力，与距离成反比
                    spacing_force += (self.desired_spacing - dist) * diff / (dist**2)

            # 组合各项控制力
            forces[i] = (self.position_gain * pos_consensus +
                        self.velocity_gain * vel_consensus +
                        self.obstacle_gain * spacing_force)

        return forces

    def compute_time_consensus(self, current_times: np.ndarray) -> np.ndarray:
        """
        计算时间一致性（期望到达时间）

        使用加权一致性算法，使所有智能体的期望到达时间收敛到共同值
        目标是使集群落地时间差最小（s4最优）

        参数：
            current_times: 当前各智能体的期望到达时间

        返回：
            updated_times: 更新后的期望到达时间
        """
        n = self.n_agents
        updated_times = np.copy(current_times)

        for i in range(n):
            # 获取智能体i的邻居索引
            neighbors = np.where(self.adjacency_matrix[i] > 0)[0]

            if len(neighbors) == 0:
                continue

            # 使用加权一致性算法更新期望到达时间
            weights = self.weight_matrix[i, neighbors]
            neighbor_times = current_times[neighbors]
            weighted_time = np.sum(neighbor_times * weights)
            updated_times[i] = current_times[i] + self.time_gain * (weighted_time - current_times[i])

        return updated_times

    def compute_target_force(self,
                            positions: np.ndarray,
                            velocities: np.ndarray,
                            target_position: np.ndarray,
                            target_radius: float,
                            current_times: np.ndarray) -> np.ndarray:
        """
        计算目标吸引力

        当智能体距离目标较远时，受到朝向目标的吸引力；
        当进入目标区域后，吸引力减小。
        同时考虑时间一致性，调整速度以满足期望到达时间。

        返回：
            target_forces: 形状为(n_agents, 3)的目标吸引力数组
        """
        n = self.n_agents
        target_forces = np.zeros((n, 3))

        for i in range(n):
            # 计算指向目标的向量
            to_target = target_position - positions[i]
            dist_to_target = np.linalg.norm(to_target)

            if dist_to_target > EPSILON:
                # 归一化方向
                direction = to_target / dist_to_target

                # 吸引力强度：距离越远，吸引力越大，但进入目标区域后减小
                if dist_to_target > target_radius:
                    strength = self.target_gain
                else:
                    # 在目标区域内，吸引力线性减小到0
                    strength = self.target_gain * (dist_to_target / target_radius)

                # 基于期望到达时间调整速度
                # 简单计算：需要的速度 = 距离 / 剩余时间
                if current_times[i] > EPSILON:
                    required_speed = dist_to_target / current_times[i]
                    current_speed = np.linalg.norm(velocities[i])
                    # 如果当前速度不足，增加目标吸引力
                    if current_speed < required_speed:
                        strength *= (required_speed / current_speed)

                target_forces[i] = strength * direction

        return target_forces

    def compute_obstacle_avoidance_force(self,
                                        positions: np.ndarray,
                                        obstacles: List[Tuple[np.ndarray, float]]) -> np.ndarray:
        """
        计算障碍物排斥力

        对每个圆柱形禁飞区，计算排斥力，避免碰撞。

        参数：
            obstacles: 禁飞区列表，每个元素为(位置, 半径)的元组

        返回：
            obstacle_forces: 形状为(n_agents, 3)的障碍物排斥力数组
        """
        n = self.n_agents
        obstacle_forces = np.zeros((n, 3))

        for i in range(n):
            pos = positions[i]
            total_force = np.zeros(3)

            for obs_pos, obs_radius in obstacles:
                # 计算智能体到圆柱轴线的水平距离
                horizontal_diff = pos[:2] - obs_pos[:2]
                horizontal_dist = np.linalg.norm(horizontal_diff)

                # 计算垂直距离（高度差）
                vertical_dist = abs(pos[2] - obs_pos[2])

                # 如果智能体在圆柱范围内且高度相近，则产生排斥力
                if horizontal_dist < obs_radius * 1.5 and vertical_dist < self.vertical_avoidance_range:  # 圆柱高度为self.cylinder_height
                    # 排斥力方向：从圆柱轴线向外
                    if horizontal_dist > EPSILON:
                        horizontal_direction = horizontal_diff / horizontal_dist
                    else:
                        horizontal_direction = np.array([1.0, 0.0])  # 避免除零

                    # 排斥力大小：距离越近，力越大
                    if horizontal_dist < obs_radius:
                        # 已经进入圆柱内部，强排斥
                        strength = self.obstacle_gain * 2.0
                    else:
                        # 在圆柱附近，排斥力随距离减小
                        strength = self.obstacle_gain * (1.0 - horizontal_dist / (obs_radius * 1.5))

                    # 只作用在水平方向
                    horizontal_force = strength * horizontal_direction

                    # 如果需要，也可以添加垂直方向的排斥力
                    vertical_force = 0.0
                    if vertical_dist < self.vertical_repulsion_range:  # 高度太接近时，产生垂直排斥
                        vertical_direction = 1.0 if pos[2] < obs_pos[2] else -1.0
                        vertical_force = self.obstacle_gain * (1.0 - vertical_dist / self.vertical_repulsion_range) * vertical_direction

                    total_force[:2] += horizontal_force
                    total_force[2] += vertical_force

            obstacle_forces[i] = total_force

        return obstacle_forces

    def compute_boundary_force(self, positions: np.ndarray, bounds: np.ndarray) -> np.ndarray:
        """
        计算边界排斥力

        避免智能体飞出空域边界。

        参数：
            bounds: 空域边界 [x_min, x_max, y_min, y_max, z_min, z_max]

        返回：
            boundary_forces: 形状为(n_agents, 3)的边界排斥力数组
        """
        n = self.n_agents
        boundary_forces = np.zeros((n, 3))

        x_min, x_max, y_min, y_max, z_min, z_max = bounds

        for i in range(n):
            pos = positions[i]
            force = np.zeros(3)

            # X方向边界
            if pos[0] < x_min + self.boundary_buffer:
                force[0] = self.obstacle_gain * (1.0 - (pos[0] - x_min) / self.boundary_buffer)
            elif pos[0] > x_max - self.boundary_buffer:
                force[0] = -self.obstacle_gain * (1.0 - (x_max - pos[0]) / self.boundary_buffer)

            # Y方向边界
            if pos[1] < y_min + self.boundary_buffer:
                force[1] = self.obstacle_gain * (1.0 - (pos[1] - y_min) / self.boundary_buffer)
            elif pos[1] > y_max - self.boundary_buffer:
                force[1] = -self.obstacle_gain * (1.0 - (y_max - pos[1]) / self.boundary_buffer)

            # Z方向边界
            if pos[2] < z_min + self.boundary_buffer:
                force[2] = self.obstacle_gain * (1.0 - (pos[2] - z_min) / self.boundary_buffer)
            elif pos[2] > z_max - self.boundary_buffer:
                force[2] = -self.obstacle_gain * (1.0 - (z_max - pos[2]) / self.boundary_buffer)

            boundary_forces[i] = force

        return boundary_forces

    def compute_total_control(self,
                             positions: np.ndarray,
                             velocities: np.ndarray,
                             target_position: np.ndarray,
                             target_radius: float,
                             obstacles: List[Tuple[np.ndarray, float]],
                             bounds: np.ndarray,
                             current_times: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算总控制力（速度增量）

        组合所有控制项：
        1. 一致性控制力
        2. 人工势场力（目标吸引 + 障碍物排斥）
        3. 边界排斥力

        参数：
            current_times: 当前各智能体的期望到达时间，如果为None则初始化为基于距离的估计

        返回：
            total_force: 总控制力
            updated_times: 更新后的期望到达时间
        """
        # 更新通信拓扑
        self.update_communication_topology(positions)

        # 初始化期望到达时间（如果未提供）
        if current_times is None:
            current_times = np.zeros(self.n_agents)
            for i in range(self.n_agents):
                dist_to_target = np.linalg.norm(target_position - positions[i])
                # 基于当前速度估计到达时间
                current_speed = np.linalg.norm(velocities[i])
                if current_speed > EPSILON:
                    current_times[i] = dist_to_target / current_speed
                else:
                    current_times[i] = 10.0  # 默认值

        # 计算时间一致性
        updated_times = self.compute_time_consensus(current_times)

        # 计算一致性控制力
        consensus_force = self.compute_consensus_force(positions, velocities)

        # 计算人工势场力（使用外部APF实现）
        apf_forces = np.zeros((self.n_agents, 3))
        for i in range(self.n_agents):
            apf_forces[i] = calc_apf_force(
                positions[i],
                target_position,
                obstacles,
                k_att=self.k_att,
                k_rep=self.k_rep,
                rep_range=self.rep_range,
                random_force=self.random_force
            )

        # 计算边界排斥力
        boundary_force = self.compute_boundary_force(positions, bounds)

        # 组合控制力（加权求和）
        total_force = (consensus_force +
                      apf_forces +
                      boundary_force)

        return total_force, updated_times

    def compute_performance_metrics(self,
                                   positions: np.ndarray,
                                   velocities: np.ndarray,
                                   target_position: np.ndarray,
                                   target_radius: float,
                                   times: np.ndarray) -> dict:
        """
        计算性能指标

        包括：
        - s2: 精度（智能体到目标的平均距离）
        - s3: 落速（智能体的平均速度）
        - s4: 落地时间差（智能体期望到达时间的标准差）

        返回：
            metrics: 包含性能指标的字典
        """
        # 计算s2: 精度
        dists_to_target = np.linalg.norm(positions - target_position, axis=1)
        s2 = np.mean(dists_to_target)

        # 计算s3: 落速
        speeds = np.linalg.norm(velocities, axis=1)
        s3 = np.mean(speeds)

        # 计算s4: 落地时间差
        s4 = np.std(times)

        return {
            's2_precision': s2,
            's3_landing_speed': s3,
            's4_time_difference': s4
        }

    def integrate_with_rrt_path(self, rrt_paths: List[np.ndarray]) -> None:
        """
        与RRT*算法生成的路径集成

        参数：
            rrt_paths: RRT*算法为每个智能体生成的路径，形状为(n_agents, path_length, 3)

        集成逻辑：
        1. 存储RRT*路径供后续使用
        2. 初始化当前路径点索引
        3. 设置路径跟随模式
        """
        # 存储RRT*路径
        self.rrt_paths = rrt_paths
        self.n_agents = len(rrt_paths)

        # 初始化当前路径点索引（每个智能体从第0个点开始）
        self.current_waypoint_indices = np.zeros(self.n_agents, dtype=int)

        # 计算每个路径的长度
        self.path_lengths = np.array([len(path) for path in rrt_paths])

        # 设置路径跟随模式标志
        self.path_following_mode = True

        print(f"RRT*路径集成完成: {self.n_agents}个智能体")
        print(f"路径长度: {self.path_lengths}")

    def get_current_waypoint(self, agent_id: int) -> np.ndarray:
        """
        获取智能体当前的路径点目标

        参数：
            agent_id: 智能体ID

        返回：
            waypoint: 当前路径点坐标，形状为(3,)
        """
        if not hasattr(self, 'rrt_paths') or not self.path_following_mode:
            raise ValueError("RRT*路径未集成或未启用路径跟随模式")

        idx = self.current_waypoint_indices[agent_id]
        path = self.rrt_paths[agent_id]

        # 如果索引超出范围，返回最后一个路径点
        if idx >= len(path):
            return path[-1]

        return path[idx]

    def update_waypoint_index(self, positions: np.ndarray, waypoint_threshold: float = 10.0) -> None:
        """
        更新路径点索引

        当智能体距离当前路径点小于阈值时，移动到下一个路径点

        参数：
            positions: 智能体当前位置，形状为(n_agents, 3)
            waypoint_threshold: 路径点到达阈值（米）
        """
        if not hasattr(self, 'rrt_paths') or not self.path_following_mode:
            return

        for i in range(self.n_agents):
            current_idx = self.current_waypoint_indices[i]
            path = self.rrt_paths[i]

            # 如果已经到达最后一个路径点，则不再更新
            if current_idx >= len(path) - 1:
                continue

            # 计算到当前路径点的距离
            current_waypoint = path[current_idx]
            dist_to_waypoint = np.linalg.norm(positions[i] - current_waypoint)

            # 如果距离小于阈值，移动到下一个路径点
            if dist_to_waypoint < waypoint_threshold:
                self.current_waypoint_indices[i] = current_idx + 1

                # 记录调试信息
                if current_idx < len(path) - 1:
                    print(f"智能体 {i}: 路径点 {current_idx} -> {current_idx + 1}")

    def compute_path_following_force(self, positions: np.ndarray) -> np.ndarray:
        """
        计算路径跟踪力

        使用一致性算法跟随RRT*路径，将当前路径点作为临时目标

        参数：
            positions: 智能体当前位置，形状为(n_agents, 3)

        返回：
            path_force: 路径跟踪力，形状为(n_agents, 3)
        """
        if not hasattr(self, 'rrt_paths') or not self.path_following_mode:
            return np.zeros((self.n_agents, 3))

        path_force = np.zeros((self.n_agents, 3))

        for i in range(self.n_agents):
            # 获取当前路径点
            waypoint = self.get_current_waypoint(i)

            # 计算指向路径点的向量
            to_waypoint = waypoint - positions[i]
            dist = np.linalg.norm(to_waypoint)

            if dist > EPSILON:
                # 归一化方向
                direction = to_waypoint / dist

                # 路径跟踪力：与距离成正比，但上限为目标增益
                strength = min(self.target_gain, self.target_gain * dist / 100.0)
                path_force[i] = strength * direction

        return path_force


def test_consensus_algorithm():
    """测试一致性算法"""
    # 创建控制器
    n_agents = 10
    controller = ConsensusController(n_agents)

    # 生成随机初始位置和速度
    positions = np.random.uniform([0, 0, 0], [100, 100, 100], (n_agents, 3))
    velocities = np.random.uniform([-1, -1, -1], [1, 1, 1], (n_agents, 3))

    # 目标位置
    target_position = np.array([200, 200, 200])
    target_radius = 20.0

    # 障碍物
    obstacles = [
        (np.array([50, 50, 50]), 10.0),
        (np.array([150, 150, 150]), 15.0)
    ]

    # 边界
    bounds = np.array([0, 400, 0, 400, 0, 400])

    # 计算控制力和更新时间
    control, updated_times = controller.compute_total_control(
        positions, velocities, target_position, target_radius, obstacles, bounds
    )

    # 计算性能指标
    metrics = controller.compute_performance_metrics(
        positions, velocities, target_position, target_radius, updated_times
    )

    print(f"初始位置:\n{positions}")
    print(f"计算得到的控制力:\n{control}")
    print(f"控制力形状: {control.shape}")
    print(f"更新后的期望到达时间:\n{updated_times}")
    print(f"性能指标:\n{metrics}")

    return controller


def test_rrt_integration():
    """测试一致性算法与RRT*路径的集成"""
    # 创建控制器
    n_agents = 10
    controller = ConsensusController(n_agents, boundary_buffer=30.0)

    # 模拟RRT*生成的路径（每个智能体有5个路径点）
    rrt_paths = []
    for i in range(n_agents):
        # 生成一个简单的直线路径示例
        start_pos = np.array([10 + i*20, 10 + i*20, 50 + i*10])
        end_pos = np.array([200 + i*10, 200 + i*10, 150 + i*10])

        # 创建路径点
        num_waypoints = 5
        path = []
        for j in range(num_waypoints):
            t = j / (num_waypoints - 1)
            waypoint = start_pos * (1 - t) + end_pos * t
            path.append(waypoint)

        rrt_paths.append(np.array(path))

    # 集成RRT*路径
    controller.integrate_with_rrt_path(rrt_paths)

    # 初始化位置（使用浮点数）
    positions = np.array([
        [15.0 + i*20, 15.0 + i*20, 60.0 + i*10] for i in range(n_agents)
    ], dtype=np.float64)

    # 模拟几轮路径跟随
    for step in range(10):
        print(f"\n=== 时间步 {step} ===")

        # 更新路径点索引
        controller.update_waypoint_index(positions, waypoint_threshold=15.0)

        # 计算路径跟踪力
        path_force = controller.compute_path_following_force(positions)

        # 显示当前路径点信息
        for i in range(n_agents):
            waypoint = controller.get_current_waypoint(i)
            dist = np.linalg.norm(positions[i] - waypoint)
            print(f"智能体 {i}: 当前路径点 {controller.current_waypoint_indices[i]}, "
                  f"距离 {dist:.2f}m")

        # 更新位置（简单模拟）
        positions += path_force * 0.5

    print("\nRRT*路径集成测试完成")


if __name__ == "__main__":
    test_consensus_algorithm()
    print("\n" + "="*50 + "\n")
    test_rrt_integration()