"""
集成 Informed RRT* 路径规划与多智能体一致性算法
"""

import copy
import math
import random
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
# from scipy.spatial.transform import Rotation as Rot  # 未使用，已移除
from mpl_toolkits.mplot3d import Axes3D

# 尝试导入 pyvista 用于高级可视化
try:
    import pyvista as pv
    PYVISTA_AVAILABLE = True
    # 禁用 VTK 警告输出（可选）
    pv.set_error_output_file('nul')
except ImportError:
    PYVISTA_AVAILABLE = False
    print("注意: pyvista 不可用，将使用 matplotlib 进行可视化")

# 从 yizhixing.py 导入一致性控制器
from yizhixing import ConsensusController

# 从 apf_utils 导入人工势场函数
from apf_utils import calc_apf_force

# 导入 simulation_3d 场景
try:
    import simulation_3d
    SIMULATION_3D_AVAILABLE = True
except ImportError:
    SIMULATION_3D_AVAILABLE = False
    print("注意: simulation_3d.py 不可用，将使用内置场景参数")

# ===================== RRT* 算法部分 =====================
# 注：这里复制了 InformedRRTStar_3d(1).py 中的核心类，但移除了有问题的 import APF

class Node:
    """RRT* 节点"""
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
        self.cost = 0.0
        self.parent = None


class RRT:
    """Informed RRT* 规划器（3D）"""

    def __init__(self, obstacleList, randArea,
                 expandDis=2.0, goalSampleRate=20, maxIter=2000):
        self.start = None
        self.goal = None
        self.min_rand_x = randArea[0][0]
        self.max_rand_x = randArea[0][1]
        self.min_rand_y = randArea[1][0]
        self.max_rand_y = randArea[1][1]
        self.min_rand_z = randArea[2][0]
        self.max_rand_z = randArea[2][1]
        self.expand_dis = expandDis
        self.goal_sample_rate = goalSampleRate
        self.max_iter = maxIter
        self.obstacle_list = obstacleList
        self.node_list = None

    def informed_rrt_star_planning(self, start, goal, animation=True):
        start_time = time.time()
        self.start = Node(start[0], start[1], start[2])
        self.goal = Node(goal[0], goal[1], goal[2])
        self.node_list = [self.start]
        # max length we expect to find in our 'informed' sample space,
        # starts as infinite
        cBest = float('inf')
        path = None

        # Computing the sampling space
        cMin = math.sqrt(pow(self.start.x - self.goal.x, 2)+ pow(self.start.y - self.goal.y, 2)+pow(self.start.z - self.goal.z, 2))
        xCenter = np.array([[(self.start.x + self.goal.x) / 2.0],[(self.start.y + self.goal.y) / 2.0], [(self.start.z + self.goal.z)/2.0]])
        a1 = np.array([[(self.goal.x - self.start.x) / cMin],[(self.goal.y - self.start.y) / cMin], [(self.goal.z - self.start.z) / cMin]])

        e_theta = math.atan2(a1[1, 0], a1[0, 0])
        e_beta = math.atan2(a1[2, 0], math.sqrt(a1[0, 0]**2 + a1[1, 0]**2))
        # 直接用二维平面上的公式（2选1）
        Rz = np.array([[math.cos(e_theta), -math.sin(e_theta), 0],
                       [math.sin(e_theta), math.cos(e_theta) , 0],
                       [0                ,           0       , 1]])
        Ry = np.array([[math.cos(-e_beta), 0,  math.sin(-e_beta)],
                       [0                , 1,         0         ],
                       [-math.sin(-e_beta), 0, math.cos(-e_beta)]])
        C = Rz @ Ry

        plot_interval = 50          # 每50次迭代绘制一次
        last_plot_iter = 0

        for i in range(self.max_iter):
            # 采样
            rnd = self.informed_sample(cBest, cMin, xCenter, C)
            n_ind = self.get_nearest_list_index(self.node_list, rnd)
            nearestNode = self.node_list[n_ind]

            # 取点
            theta = math.atan2(rnd[1] - nearestNode.y, rnd[0] - nearestNode.x)
            beta=math.atan2(rnd[2] - nearestNode.z, math.sqrt((rnd[1] - nearestNode.y)**2+(rnd[0] - nearestNode.x)**2))
            newNode = self.get_new_node(theta,beta, n_ind, nearestNode)

            noCollision = self.check_segment_collision(newNode.x, newNode.y,newNode.z, nearestNode.x, nearestNode.y,nearestNode.z)
            if noCollision:
                # 重选父节点
                nearInds = self.find_near_nodes(newNode)
                newNode = self.choose_parent(newNode, nearInds)

                self.node_list.append(newNode)
                # 更新父节点
                self.rewire(newNode, nearInds)

                # 储存路径，更新cBest
                if self.check_segment_collision(newNode.x, newNode.y,newNode.z,
                                                    self.goal.x, self.goal.y,self.goal.z):
                    lastIndex = len(self.node_list) - 1
                    tempPath = self.get_final_course(lastIndex)
                    tempPathLen = self.get_path_len(tempPath)
                    if tempPathLen < cBest:
                        path = tempPath
                        cBest = tempPathLen
                        print("current path length: {}, It costs {} s".format(tempPathLen, time.time()-start_time))
                        # 找到更优路径时强制重绘
                        if animation:
                            self.draw_graph_informed_RRTStar(xCenter=xCenter, cBest=cBest, cMin=cMin,
                                                             C=C, rnd=rnd, path=path)
                            last_plot_iter = i

            # 定期重绘（每 plot_interval 次迭代）
            if animation and (i - last_plot_iter >= plot_interval):
                self.draw_graph_informed_RRTStar(xCenter=xCenter, cBest=cBest, cMin=cMin,
                                                 C=C, rnd=rnd, path=path)
                last_plot_iter = i

        return path

    def sample(self):
        if random.randint(0, 100) > self.goal_sample_rate:
            rnd = [random.uniform(self.min_rand_x, self.max_rand_x), random.uniform(self.min_rand_y, self.max_rand_y),
                   random.uniform(self.min_rand_z, self.max_rand_z)]
        else:  # goal point sampling
            rnd = [self.goal.x, self.goal.y,self.goal.z]
        return rnd

    def choose_parent(self, newNode, nearInds):
        if len(nearInds) == 0:
            return newNode

        dList = []
        for i in nearInds:
            dx = newNode.x - self.node_list[i].x
            dy = newNode.y - self.node_list[i].y
            dz = newNode.z - self.node_list[i].z
            d = math.hypot(dx, dy,dz)
            theta = math.atan2(dy, dx)
            beta=math.atan2(dz, math.sqrt(dx**2+dy**2))
            if self.check_collision(self.node_list[i], theta,beta,d):
                dList.append(self.node_list[i].cost + d)
            else:
                dList.append(float('inf'))

        minCost = min(dList)
        minInd = nearInds[dList.index(minCost)]

        if minCost == float('inf'):
            print("min cost is inf")
            return newNode

        newNode.cost = minCost
        newNode.parent = minInd

        return newNode

    def find_near_nodes(self, newNode):
        n_node = len(self.node_list)
        r = 50.0 * math.sqrt((math.log(n_node) / n_node))
        d_list = [(node.x - newNode.x) ** 2 + (node.y - newNode.y) ** 2+(node.z - newNode.z) ** 2
                  for node in self.node_list]
        near_inds = []
        for idx, node in enumerate(self.node_list):
            dist_sq = (node.x - newNode.x) ** 2 + (node.y - newNode.y) ** 2 + (node.z - newNode.z) ** 2
            if dist_sq <= r ** 2:
                near_inds.append(idx)
        return near_inds

    def informed_sample(self, cMax, cMin, xCenter, C):
        if cMax < float('inf'):
            r = [cMax / 2.0,
                 math.sqrt(cMax ** 2 - cMin ** 2) / 2.0,
                 math.sqrt(cMax ** 2 - cMin ** 2) / 2.0]
            L = np.diag(r)
            xBall = self.sample_unit_ball()
            # 将球拉伸、旋转、平移，得到椭球采样空间
            rnd = np.dot(np.dot(C, L), xBall) + xCenter
            rnd = [rnd[(0, 0)], rnd[(1, 0)],rnd[2,0]]
        else:
            rnd = self.sample()

        return rnd

    # 单位球内随机采样
    @staticmethod
    def sample_unit_ball():
        while True:
            x = random.uniform(-1, 1)
            y = random.uniform(-1, 1)
            z = random.uniform(-1, 1)
            if x * x + y * y + z * z <= 1:
                return np.array([[x], [y], [z]])

    @staticmethod
    def get_path_len(path):
        pathLen = 0
        for i in range(1, len(path)):
            node1_x = path[i][0]
            node1_y = path[i][1]
            node1_z = path[i][2]
            node2_x = path[i - 1][0]
            node2_y = path[i - 1][1]
            node2_z = path[i - 1][2]
            pathLen += math.sqrt((node1_x - node2_x)** 2 + (node1_y - node2_y) ** 2+(node1_z - node2_z) ** 2)

        return pathLen

    @staticmethod
    def line_cost(node1, node2):
        return math.sqrt((node1.x - node2.x) ** 2 + (node1.y - node2.y) ** 2+(node1.z - node2.z) ** 2)

    @staticmethod
    def get_nearest_list_index(nodes, rnd):
        dList = [(node.x - rnd[0]) ** 2+ (node.y - rnd[1]) ** 2+(node.z - rnd[2]) ** 2 for node in nodes]
        minIndex = dList.index(min(dList))
        return minIndex

    def get_new_node(self, theta,beta, n_ind, nearestNode):
        newNode = copy.deepcopy(nearestNode)
        newNode.x += self.expand_dis * math.cos(beta) * math.cos(theta)
        newNode.y += self.expand_dis * math.cos(beta) * math.sin(theta)
        newNode.z += self.expand_dis * math.sin(beta)

        newNode.cost += self.expand_dis
        newNode.parent = n_ind
        return newNode

    def is_near_goal(self, node):
        d = self.line_cost(node, self.goal)
        if d < self.expand_dis:
            return True
        return False

    def rewire(self, newNode, nearInds):
        n_node = len(self.node_list)
        for i in nearInds:
            nearNode = self.node_list[i]

            d = math.sqrt((nearNode.x - newNode.x) ** 2+ (nearNode.y - newNode.y) ** 2+(nearNode.z - newNode.z) ** 2)
            s_cost = newNode.cost + d

            if nearNode.cost > s_cost:
                theta = math.atan2(newNode.y - nearNode.y,newNode.x - nearNode.x)
                beta= math.atan2(newNode.z - nearNode.z,math.sqrt((nearNode.x - newNode.x) ** 2+ (nearNode.y - newNode.y) ** 2))
                if self.check_collision(nearNode, theta,beta,d):
                    nearNode.parent = n_node - 1
                    nearNode.cost = s_cost

    @staticmethod
    def distance_squared_point_to_segment(v, w, p):
        # Return minimum distance between line segment vw and point p
        if np.array_equal(v, w):
            return (p - v).dot(p - v)  # v == w case
        l2 = (w - v).dot(w - v)  # i.e. |w-v|^2 -  avoid a sqrt
        # Consider the line extending the segment,
        # parameterized as v + t (w - v).
        # We find projection of point p onto the line.
        # It falls where t = [(p-v) . (w-v)] / |w-v|^2
        # We clamp t from [0,1] to handle points outside the segment vw.
        t = max(0, min(1, (p - v).dot(w - v) / l2))
        projection = v + t * (w - v)  # Projection falls on the segment
        return (p - projection).dot(p - projection)

    def check_segment_collision(self, x1, y1,z1, x2, y2,z2):
        for [ox,oy,oz,size,height] in self.obstacle_list:
            dd = self.distance_squared_point_to_segment(                                                                #需要投影到XY平面
                np.array([x1, y1]),
                np.array([x2, y2]),
                np.array([ox, oy]))
            if dd <= size ** 2:                                                                                         #考虑到机动性的要求，这个地方不合理，可结合APF？
                return False  # collision
        return True

    def check_collision(self, nearNode, theta,beta, d):
        tmpNode = copy.deepcopy(nearNode)
        end_x = tmpNode.x + math.cos(theta) * math.cos(beta)* d
        end_y = tmpNode.y + math.sin(theta) * math.cos(beta)* d
        end_z = tmpNode.z + math.sin(beta) * d
        return self.check_segment_collision(tmpNode.x, tmpNode.y,tmpNode.z,end_x,end_y,end_z)

    def get_final_course(self, lastIndex):
        path = [[self.goal.x, self.goal.y,self.goal.z]]
        while self.node_list[lastIndex].parent is not None:
            node = self.node_list[lastIndex]
            path.append([node.x, node.y,node.z])
            lastIndex = node.parent
        path.append([self.start.x, self.start.y,self.start.z])
        return path

    def draw_graph_informed_RRTStar(self, xCenter=None, cBest=None, cMin=None,C=None, rnd=None, path=None):
        plt.clf()
        fig = plt.gcf()
        ax = fig.add_subplot(111, projection='3d')
        # for stopping simulation with the esc key.
        plt.gcf().canvas.mpl_connect(
            'key_release_event',
            lambda event: [exit(0) if event.key == 'escape' else None])
        # 显示采样点
        if rnd is not None:
            ax.scatter(rnd[0], rnd[1], rnd[2], c='k', marker='^', s=50)
            if cBest != float('inf'):
                self.plot_ellipse(xCenter, cBest, cMin,C,ax)
        # 绘制节点
        for node in self.node_list:
            if node.parent is not None:
                if node.x is not None and node.y is not None:
                    parent = self.node_list[node.parent]
                    ax.plot3D([node.x, parent.x], [node.y, parent.y], [node.z, parent.z],
                              color='g', linewidth=1)
        # 绘制障碍物
        for (ox,oy,oz,size,height) in self.obstacle_list:
            theta = np.linspace(0, 2 * np.pi, 20)
            z_vals = np.linspace(oz, oz + height, 20)
            theta, z_vals = np.meshgrid(theta, z_vals)  # 生成二维网格

            x = ox + size * np.cos(theta)
            y = oy + size * np.sin(theta)
            z = z_vals

            ax.plot_surface(x, y, z, color='gray', alpha=0.3)
        # 绘制路径
        if path is not None:
            xs = [p[0] for p in path]
            ys = [p[1] for p in path]
            zs = [p[2] for p in path]
            ax.plot3D(xs, ys, zs, 'r-', linewidth=2)

        # 标记起点和终点
        ax.scatter(self.start.x, self.start.y, self.start.z, c='r', marker='x', s=100, label='Start')
        ax.scatter(self.goal.x, self.goal.y, self.goal.z, c='r', marker='x', s=100, label='Goal')

        # 设置坐标轴范围
        ax.set_xlim(-2, 110)
        ax.set_ylim(-2, 110)
        ax.set_zlim(-2, 50)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.grid(True)

        plt.pause(0.001)

    @staticmethod
    def plot_ellipse(xCenter, cBest, cMin,C,ax):  # pragma: no cover

        # 定义椭球参数
        a = cBest / 2.0
        b = math.sqrt(cBest ** 2 - cMin ** 2) / 2.0
        # 生成标准椭球表面点（长轴沿 x 轴，短轴沿 y,z）
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        u, v = np.meshgrid(u, v)
        x_std = a * np.cos(u) * np.sin(v)
        y_std = b * np.sin(u) * np.sin(v)
        z_std = b * np.cos(v)
        points_std = np.stack([x_std, y_std, z_std], axis=-1)  # shape (20,20,3)
        # 变换所有点
        points_rot = np.dot(points_std.reshape(-1, 3), C.T).reshape(points_std.shape)
        # 平移到中心
        points = points_rot + np.array(xCenter).reshape(1, 1, 3)
        # 绘制线框
        ax.plot_wireframe(points[:, :, 0], points[:, :, 1], points[:, :, 2],
                          color='c', alpha=0.3, linewidth=0.5)


# 随机生成障碍物（从原文件复制）
def Obstacle(start, goal,num,ObstacleList):
    start = np.array(start)
    goal = np.array(goal)
    Map=goal-start
    ObstacleList[0:num - 1,4] =start[2] * 2
    for i in range(num):
        while True:
            count=0
            # 随机生成障碍物参数
            x=25+Map[0]*random.uniform(0,0.8)
            y=25+Map[1]*random.uniform(0,0.8)
            r=5+7.5*random.uniform(0,1)

            # 检测障碍物是否相互接触
            for j in range(num):
                if ((math.sqrt((x-ObstacleList[j,0])**2+(y-ObstacleList[j,1])**2)<=r+ObstacleList[j,3]+5)
                        or (math.sqrt((x-goal[0])**2+(y-goal[1])**2))<r) :
                    count+=1

            if count==0:
                break
        # 返回互不接触的障碍物参数
        ObstacleList[i,0]=x
        ObstacleList[i,1]=y
        ObstacleList[i,3]=r

# 等距重采样
def resample(path,h):
    waypoints = [path[0]]
    for i in range(0,len(path)-1):
        u=np.array(path[i])
        v=np.array(path[i+1])
        l=np.linalg.norm(v-u)
        if l>1:
            # 根据相邻点长度和步长计算插值点个数
            n_points=math.floor(l/h)                                                                                     #取舍方式？
            for j in range(n_points):
                point=u+(v-u)/l*h*j
                waypoints.append(point)
        waypoints.append(path[i+1])

    return np.array(waypoints)


# ===================== 多智能体路径规划函数 =====================

def plan_paths_for_agents(start_positions, goal_position, obstacle_list, bounds,
                          expand_dis=2.0, goal_sample_rate=20, max_iter=2000):
    """
    为每个智能体规划 RRT* 路径

    参数:
        start_positions: 形状为 (n_agents, 3) 的数组
        goal_position: 形状为 (3,) 的数组，所有智能体的共同目标
        obstacle_list: RRT 格式的障碍物列表 [[ox,oy,oz,size,height], ...]
        bounds: 边界 [x_min, x_max, y_min, y_max, z_min, z_max]
        expand_dis, goal_sample_rate, max_iter: RRT 参数

    返回:
        paths: 路径列表，每个元素为形状 (path_length, 3) 的数组
    """
    n_agents = len(start_positions)
    paths = []

    # 随机区域基于边界
    rand_area = [[bounds[0], bounds[1]], [bounds[2], bounds[3]], [bounds[4], bounds[5]]]

    for i in range(n_agents):
        print(f"为智能体 {i} 规划路径...")
        start = start_positions[i]

        # 创建 RRT 规划器
        rrt = RRT(obstacle_list, rand_area, expand_dis, goal_sample_rate, max_iter)

        # 检查是否可以直接连接起点和终点
        if rrt.check_segment_collision(start[0], start[1], start[2],
                                       goal_position[0], goal_position[1], goal_position[2]):
            print(f"智能体 {i}: 起点和终点可直接连接，无需规划")
            path = np.array([start, goal_position])
        else:
            # 规划路径
            path = rrt.informed_rrt_star_planning(start, goal_position, animation=False)
            if path is None:
                print(f"警告: 智能体 {i} 路径规划失败，使用直线路径")
                path = [start, goal_position]

        # 转换为 numpy 数组并重采样
        path_array = np.array(path)
        # 等距重采样，步长为 expand_dis
        resampled_path = resample(path_array, expand_dis)

        paths.append(resampled_path)
        print(f"智能体 {i}: 路径规划完成，路径点数量: {len(resampled_path)}")

    return paths


def convert_rrt_obstacles_to_consensus_format(obstacle_list):
    """
    将 RRT 障碍物格式转换为一致性控制器格式

    RRT 格式: [ox, oy, oz, size, height]
    一致性格式: (obs_pos, radius)，其中 obs_pos = [ox, oy, oz]
    """
    obstacles = []
    for obs in obstacle_list:
        ox, oy, oz, size, height = obs
        obstacles.append((np.array([ox, oy, oz]), size))
    return obstacles


def check_cylinder_overlap(pos1, r1, pos2, r2):
    """检查两个圆柱是否重叠（只检查xy平面）"""
    dist = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    return dist < (r1 + r2)


def generate_no_fly_zones(n, x_range, y_range, z_center=250):
    """生成不重叠的圆柱形禁飞区（simulation_3d.py 风格）"""
    zones = []
    for _ in range(n):
        for _ in range(100):
            radius = np.random.uniform(50, 100)
            pos = np.array([np.random.uniform(*x_range), np.random.uniform(*y_range), z_center])
            overlap = any(check_cylinder_overlap(pos, radius, z[0], z[1]) for z in zones)
            if not overlap:
                zones.append((pos, radius))
                break
    return zones










def main_integrated_simulation_3d():
    """
    在 simulation_3d.py 场景中进行 RRT 路径规划和 agent 飞行的完整集成
    使用 simulation_3d.py 的场景建模，不改变原有场景配置
    """
    print("=" * 60)
    print("集成 RRT* 路径规划与多智能体一致性算法 - 使用 simulation_3d.py 场景")
    print("=" * 60)

    # 检查依赖
    if not SIMULATION_3D_AVAILABLE:
        print("错误: simulation_3d.py 不可用，无法使用其场景")
        print("请确保 simulation_3d.py 在同一目录下")
        return

    if not PYVISTA_AVAILABLE:
        print("错误: pyvista 不可用，无法进行 3D 可视化")
        print("请安装: pip install pyvista")
        return

    # ========== 步骤1: 获取 simulation_3d.py 场景配置 ==========
    print("\n" + "-" * 40)
    print("步骤1: 获取 simulation_3d.py 场景配置")
    print("-" * 40)

    config = simulation_3d.create_simulation_scene()

    n_agents = config['n_aircraft']
    start_positions = config['aircraft_positions']
    aircraft_velocities = config['aircraft_velocities']
    no_fly_zones = config['no_fly_zones']
    target_position = config['target_pos']
    target_radius = config['target_radius']
    bounds = config['bounds']

    print(f"智能体数量: {n_agents}")
    print(f"空域边界: {bounds}")
    print(f"目标位置: {target_position} (半径: {target_radius}m)")
    print(f"禁飞区数量: {len(no_fly_zones)}")

    # ========== 步骤2: 将禁飞区转换为 RRT 障碍物格式 ==========
    print("\n" + "-" * 40)
    print("步骤2: 准备 RRT* 路径规划环境")
    print("-" * 40)

    obstacle_list = []
    for pos, radius in no_fly_zones:
        # RRT 格式: [ox, oy, oz, size, height]
        # 使用 simulation_3d.py 的圆柱高度 500m
        obstacle_list.append([pos[0], pos[1], pos[2], radius, 500])

    print(f"转换 {len(obstacle_list)} 个禁飞区为 RRT 障碍物")

    # ========== 步骤3: RRT* 路径规划 ==========
    print("\n" + "-" * 40)
    print("步骤3: RRT* 路径规划")
    print("-" * 40)

    paths = plan_paths_for_agents(
        start_positions=start_positions,
        goal_position=target_position,
        obstacle_list=obstacle_list,
        bounds=bounds,
        expand_dis=50.0,  # 大场景使用更大步长
        goal_sample_rate=20,
        max_iter=500  # 大场景需要更多迭代
    )

    # ========== 步骤4: 创建一致性控制器并集成路径 ==========
    print("\n" + "-" * 40)
    print("步骤4: 创建一致性控制器并集成 RRT* 路径")
    print("-" * 40)

    # 创建一致性控制器（使用 simulation_3d.py 中的控制器配置）
    # 注意：边界处理使用 simulation_3d.py 的反弹逻辑，因此将 boundary_buffer 设为 0
    controller = ConsensusController(
        n_agents=n_agents,
        position_gain=0.1,
        velocity_gain=0.05,
        time_gain=0.01,
        target_gain=0.2,
        obstacle_gain=0.5,
        communication_range=1000.0,  # 大场景需要更大的通信范围
        desired_spacing=100.0,       # 更大的期望间距
        boundary_buffer=0.0          # 禁用边界排斥力，使用反弹逻辑
    )

    # 集成 RRT* 路径
    controller.integrate_with_rrt_path(paths)

    print("一致性控制器创建完成，RRT* 路径已集成")

    # ========== 步骤5: 创建 pyvista 可视化场景 ==========
    print("\n" + "-" * 40)
    print("步骤5: 创建 pyvista 可视化场景")
    print("-" * 40)

    plotter, aircraft_points, aircraft_actor, no_fly_actors, target_cylinder, config = \
        simulation_3d.create_pyvista_scene(config)

    # 添加 RRT* 规划路径到可视化（彩色线条）
    colors = ['red', 'green', 'blue', 'cyan', 'magenta', 'yellow', 'black',
              'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'navy', 'teal']

    for i, path in enumerate(paths):
        color = colors[i % len(colors)]
        if len(path) > 1:
            polyline = pv.PolyData()
            polyline.points = path
            cells = np.full((len(path)-1, 3), 2, dtype=np.int_)
            cells[:, 1] = np.arange(len(path)-1, dtype=np.int_)
            cells[:, 2] = np.arange(1, len(path), dtype=np.int_)
            polyline.lines = cells
            plotter.add_mesh(polyline, color=color, line_width=3, opacity=0.7,
                           label=f'Agent {i} 规划路径', name=f'RRT路径_{i}')

    # 添加图例
    plotter.add_legend(labels=[f'Agent {i} 规划路径' for i in range(n_agents)],
                      bcolor='white', face='r', size=(0.2, 0.2))

    print("可视化场景创建完成，显示窗口中...")

    # 打开窗口
    plotter.show(interactive_update=True, auto_close=False)

    # ========== 步骤6: 动画循环 - 路径跟踪飞行 ==========
    print("\n" + "-" * 40)
    print("步骤6: 开始路径跟踪飞行")
    print("-" * 40)

    # 初始化状态
    positions = np.copy(start_positions).astype(np.float64)
    velocities = np.copy(aircraft_velocities).astype(np.float64)

    # 动画参数
    dt = 0.1  # 时间步长（秒）
    total_frames = 600  # 60秒，10 FPS
    waypoint_threshold = 50.0  # 路径点到达阈值

    # 用于性能记录
    current_times = None

    print(f"开始动画循环 ({total_frames} 帧，时间步长 {dt}s)")
    print("飞行器将沿着 RRT* 规划路径飞行，同时保持一致性")

    for frame in range(total_frames):
        # 更新路径点索引（基于当前位置）
        controller.update_waypoint_index(positions, waypoint_threshold)

        # 计算路径跟踪力
        path_force = controller.compute_path_following_force(positions)

        # 计算一致性控制力（使用目标位置）
        consensus_force, current_times = controller.compute_total_control(
            positions=positions,
            velocities=velocities,
            target_position=target_position,
            target_radius=target_radius,
            obstacles=no_fly_zones,  # 已经是正确格式
            bounds=bounds,
            current_times=current_times
        )

        # 综合控制力
        total_force = consensus_force + path_force

        # 更新飞行器速度：速度 += 控制力 × 时间步长
        velocities += total_force * dt

        # 限制速度大小（防止速度过快）
        max_speed = 10.0  # 最大速度
        speeds = np.linalg.norm(velocities, axis=1, keepdims=True)
        velocities = np.where(speeds > max_speed, velocities / speeds * max_speed, velocities)

        # 更新飞行器位置：位置 += 速度 × 时间步长
        positions += velocities * dt

        # 边界处理：反弹（保持 simulation_3d.py 原有的行为）
        for i in range(n_agents):
            if positions[i, 0] <= bounds[0] or positions[i, 0] >= bounds[1]:
                velocities[i, 0] *= -1
                positions[i, 0] = np.clip(positions[i, 0], bounds[0], bounds[1])
            if positions[i, 1] <= bounds[2] or positions[i, 1] >= bounds[3]:
                velocities[i, 1] *= -1
                positions[i, 1] = np.clip(positions[i, 1], bounds[2], bounds[3])
            if positions[i, 2] <= bounds[4] or positions[i, 2] >= bounds[5]:
                velocities[i, 2] *= -1
                positions[i, 2] = np.clip(positions[i, 2], bounds[4], bounds[5])

        # 更新点云位置
        aircraft_points.points = positions
        aircraft_points.Modified()

        # 减少更新频率，避免闪烁
        if frame % 2 == 0:
            plotter.update()
            plotter.iren.process_events()

        # 检查是否所有智能体都到达了最终目标
        if frame % 50 == 0:
            dists_to_target = np.linalg.norm(positions - target_position, axis=1)
            avg_dist = np.mean(dists_to_target)
            max_dist = np.max(dists_to_target)
            print(f"帧 {frame}/{total_frames}: 平均距离目标 {avg_dist:.2f}m, 最大距离 {max_dist:.2f}m")

            if avg_dist < 100.0:  # 大场景中较大的阈值
                print(f"所有智能体已接近目标，平均距离: {avg_dist:.2f}m")
                # 继续运行，不中断

        time.sleep(dt)

    # ========== 步骤7: 性能评估 ==========
    print("\n" + "-" * 40)
    print("步骤7: 性能评估")
    print("-" * 40)

    final_metrics = controller.compute_performance_metrics(
        positions=positions,
        velocities=velocities,
        target_position=target_position,
        target_radius=target_radius,
        times=current_times
    )

    print("最终性能指标:")
    for key, value in final_metrics.items():
        print(f"  {key}: {value:.4f}")

    # ========== 步骤8: 等待用户关闭窗口 ==========
    print("\n" + "-" * 40)
    print("动画播放完成，等待用户关闭窗口...")
    print("提示: 关闭3D可视化窗口以继续程序")
    print("-" * 40)

    print("场景说明:")
    print("  - 红色半透明圆柱: 禁飞区 (simulation_3d.py 原场景)")
    print("  - 黄色半透明圆柱: 目标区 (simulation_3d.py 原场景)")
    print("  - 绿色/蓝色点: 飞行器 (simulation_3d.py 原场景)")
    print("  - 彩色线: RRT* 规划路径 (新增)")

    # 进入事件循环，等待窗口关闭
    try:
        # 对于 pyvista，启动事件循环以保持窗口打开
        plotter.iren.Start()
    except Exception as e:
        print(f"事件循环错误: {e}, 尝试替代方法...")
        # 如果 Start() 失败，尝试 process_events 循环
        try:
            while plotter.iren._active:
                plotter.iren.process_events()
                time.sleep(0.1)
        except:
            pass

    plotter.close()
    print("\n集成 simulation_3d.py 场景的 RRT* 路径规划与飞行完成!")
    return controller, paths, positions


if __name__ == "__main__":
    print("=" * 60)
    print("集成 RRT* 路径规划与多智能体一致性算法")
    print("使用 simulation_3d.py 场景进行路径规划和 agent 飞行")
    print("=" * 60)

    try:
        controller, paths, positions = main_integrated_simulation_3d()
        print("\n程序执行完成!")
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"\n运行出错: {e}")
        import traceback
        traceback.print_exc()