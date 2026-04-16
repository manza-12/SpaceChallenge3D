import pyvista as pv
import numpy as np
import time
from yizhixing import ConsensusController

# 禁用 VTK 警告输出
pv.set_error_output_file('nul')

def check_cylinder_overlap(pos1, r1, pos2, r2):
    """检查两个圆柱是否重叠（只检查xy平面）"""
    dist = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    return dist < (r1 + r2)

def generate_no_fly_zones(n, x_range, y_range):
    """生成不重叠的圆柱形禁飞区"""
    zones = []
    for _ in range(n):
        for _ in range(100):
            radius = np.random.uniform(50, 100)
            pos = np.array([np.random.uniform(*x_range), np.random.uniform(*y_range), 250])
            overlap = any(check_cylinder_overlap(pos, radius, z[0], z[1]) for z in zones)
            if not overlap:
                zones.append((pos, radius))
                break
    return zones


# 空域边界（全局常量）
BOUNDS = np.array([0, 4000, 0, 500, 0, 500])

def create_simulation_scene():
    """创建 simulation_3d.py 场景并返回配置

    返回:
        dict: 包含场景配置的字典，包括：
            - bounds: 空域边界
            - no_fly_zones: 禁飞区列表
            - target_pos: 目标位置
            - target_radius: 目标半径
            - n_aircraft: 飞行器数量
            - aircraft_positions: 初始位置
            - aircraft_velocities: 初始速度
            - controller: 一致性控制器
    """
    # 飞行器配置（10个高速飞行器）
    n_aircraft = 10
    aircraft_positions = np.random.uniform([0, 0, 0], [50, 10, 500], (n_aircraft, 3))
    # 速度：5.0m/s 随机方向
    aircraft_velocities = np.random.randn(n_aircraft, 3)
    aircraft_velocities = aircraft_velocities / np.linalg.norm(aircraft_velocities, axis=1, keepdims=True) * 5.0

    # 禁飞区配置（5个圆柱，半径≤100m，在航向1500-3000m、横向500m范围内）
    no_fly_zones = generate_no_fly_zones(5, (1500, 3000), (0, 500))

    # 目标配置（半径20m圆域，在航向3800-3995m、横向50m范围内）
    target_pos = np.array([np.random.uniform(3800, 3995), np.random.uniform(0, 50), 250])
    target_radius = 20

    # 初始化一致性控制器
    controller = ConsensusController(n_aircraft)

    return {
        'bounds': BOUNDS,
        'no_fly_zones': no_fly_zones,
        'target_pos': target_pos,
        'target_radius': target_radius,
        'n_aircraft': n_aircraft,
        'aircraft_positions': aircraft_positions,
        'aircraft_velocities': aircraft_velocities,
        'controller': controller
    }

def create_pyvista_scene(config=None):
    """创建 pyvista 可视化场景

    参数:
        config: 场景配置字典，如果为None则调用create_simulation_scene()创建

    返回:
        tuple: (plotter, aircraft_points, aircraft_actor, no_fly_actors, target_cylinder)
    """
    if config is None:
        config = create_simulation_scene()

    # 创建绘图器
    plotter = pv.Plotter()
    plotter.set_background('white')

    # 添加空域边框（浅灰色半透明）
    bounds_box = pv.Box(bounds=config['bounds'])
    plotter.add_mesh(bounds_box, color='lightgray', opacity=0.1, style='surface')

    # 显示网格和坐标轴
    plotter.show_bounds(
        bounds=config['bounds'],
        grid='back',
        location='outer',
        ticks='outside',
        xtitle='航向 (m)',
        ytitle='横向 (m)',
        ztitle='高度 (m)',
        font_size=10,
        color='gray'
    )

    # 添加禁飞区（红色半透明圆柱）
    no_fly_actors = []
    for pos, radius in config['no_fly_zones']:
        cylinder = pv.Cylinder(center=pos, direction=[0, 0, 1], radius=radius, height=500)
        actor = plotter.add_mesh(cylinder, color='red', opacity=0.3)
        no_fly_actors.append(actor)

    # 添加目标区（黄色半透明圆柱）
    target_cylinder = pv.Cylinder(center=config['target_pos'], direction=[0, 0, 1],
                                  radius=config['target_radius'], height=500)
    plotter.add_mesh(target_cylinder, color='yellow', opacity=0.5)

    # 创建飞行器点云（前2个绿色，后8个蓝色）
    aircraft_points = pv.PolyData(config['aircraft_positions'])
    colors = np.array(['green']*2 + ['blue']*8)
    aircraft_actor = plotter.add_points(aircraft_points,
                                        scalars=np.arange(config['n_aircraft']),
                                        cmap=['green', 'green', 'blue', 'blue', 'blue',
                                              'blue', 'blue', 'blue', 'blue', 'blue'],
                                        point_size=8,
                                        render_points_as_spheres=True,
                                        show_scalar_bar=False)

    # 设置相机视角
    plotter.camera_position = 'iso'
    plotter.reset_camera()

    return plotter, aircraft_points, aircraft_actor, no_fly_actors, target_cylinder, config


# 以下为原始脚本的main函数
if __name__ == "__main__":
    # 创建场景配置
    config = create_simulation_scene()
    n_aircraft = config['n_aircraft']
    aircraft_positions = config['aircraft_positions']
    aircraft_velocities = config['aircraft_velocities']
    no_fly_zones = config['no_fly_zones']
    target_pos = config['target_pos']
    target_radius = config['target_radius']
    bounds = config['bounds']
    controller = config['controller']
    current_times = None


    # 使用新函数创建pyvista场景
    plotter, aircraft_points, aircraft_actor, no_fly_actors, target_cylinder, config = create_pyvista_scene(config)

    # 打开窗口
    plotter.show(interactive_update=True, auto_close=False)

    # 动画循环（60秒，10 FPS）
    dt = 0.1  # 时间步长（秒）
    for frame in range(600):
        # 使用一致性控制器计算控制力
        control_force, current_times = controller.compute_total_control(
            aircraft_positions,
            aircraft_velocities,
            target_pos,
            target_radius,
            no_fly_zones,
            bounds,
            current_times
        )

        # 更新飞行器速度：速度 += 控制力 × 时间步长
        aircraft_velocities += control_force * dt

        # 限制速度大小（防止速度过快）
        max_speed = 10.0  # 最大速度
        speeds = np.linalg.norm(aircraft_velocities, axis=1, keepdims=True)
        aircraft_velocities = np.where(speeds > max_speed, aircraft_velocities / speeds * max_speed, aircraft_velocities)

        # 更新飞行器位置：位置 += 速度 × 时间步长
        aircraft_positions += aircraft_velocities * dt

        # 边界处理：反弹（碰到边界时速度反向）
        for i in range(n_aircraft):
            if aircraft_positions[i, 0] <= 0 or aircraft_positions[i, 0] >= 4000:
                aircraft_velocities[i, 0] *= -1
                aircraft_positions[i, 0] = np.clip(aircraft_positions[i, 0], 0, 4000)
            if aircraft_positions[i, 1] <= 0 or aircraft_positions[i, 1] >= 500:
                aircraft_velocities[i, 1] *= -1
                aircraft_positions[i, 1] = np.clip(aircraft_positions[i, 1], 0, 500)
            if aircraft_positions[i, 2] <= 0 or aircraft_positions[i, 2] >= 500:
                aircraft_velocities[i, 2] *= -1
                aircraft_positions[i, 2] = np.clip(aircraft_positions[i, 2], 0, 500)

        # 更新点云位置（防闪烁）
        aircraft_points.points = aircraft_positions
        aircraft_points.Modified()

        # 减少更新频率，避免闪烁
        if frame % 2 == 0:
            plotter.update()
            plotter.iren.process_events()

        time.sleep(dt)

    # 动画结束后，等待用户关闭窗口
    print("动画播放完成，等待用户关闭窗口...")
    print("提示: 关闭3D可视化窗口以继续程序")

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
    print("simulation_3d.py 动画完成")
