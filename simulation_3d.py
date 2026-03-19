import pyvista as pv
import numpy as np
import time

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


# 飞行器配置（10个高速飞行器）
n_aircraft = 10
aircraft_positions = np.random.uniform([0, 0, 0], [50, 10, 500], (n_aircraft, 3))
# 速度：100km/s 随机方向
aircraft_velocities = np.random.randn(n_aircraft, 3)
aircraft_velocities = aircraft_velocities / np.linalg.norm(aircraft_velocities, axis=1, keepdims=True) * 100.0

# 禁飞区配置（5个圆柱，半径≤100km，在航向1500-3000km、横向500km范围内）
no_fly_zones = generate_no_fly_zones(5, (1500, 3000), (0, 500))

# 目标配置（半径20km圆域，在航向3800-3995km、横向50km范围内）
target_pos = np.array([np.random.uniform(3800, 3995), np.random.uniform(0, 50), 250])
target_radius = 20


# 创建绘图器
plotter = pv.Plotter()
plotter.set_background('white')

# 添加空域边框（浅灰色半透明）
bounds_box = pv.Box(bounds=[0, 4000, 0, 500, 0, 500])
plotter.add_mesh(bounds_box, color='lightgray', opacity=0.1, style='surface')

# 显示网格和坐标轴
plotter.show_bounds(
    bounds=[0, 4000, 0, 500, 0, 500],
    grid='back',
    location='outer',
    ticks='outside',
    xtitle='航向 (km)',
    ytitle='横向 (km)',
    ztitle='高度 (km)',
    font_size=10,
    color='gray'
)

# 添加禁飞区（红色半透明圆柱）
no_fly_actors = []
for pos, radius in no_fly_zones:
    cylinder = pv.Cylinder(center=pos, direction=[0, 0, 1], radius=radius, height=500)
    actor = plotter.add_mesh(cylinder, color='red', opacity=0.3)
    no_fly_actors.append(actor)

# 添加目标区（黄色半透明圆柱）
target_cylinder = pv.Cylinder(center=target_pos, direction=[0, 0, 1], radius=target_radius, height=500)
plotter.add_mesh(target_cylinder, color='yellow', opacity=0.5)

# 创建飞行器点云（前2个绿色，后8个蓝色）
aircraft_points = pv.PolyData(aircraft_positions)
colors = np.array(['green']*2 + ['blue']*8)
aircraft_actor = plotter.add_points(aircraft_points, scalars=np.arange(n_aircraft), cmap=['green', 'green', 'blue', 'blue', 'blue', 'blue', 'blue', 'blue', 'blue', 'blue'], point_size=8, render_points_as_spheres=True, show_scalar_bar=False)


# 设置相机视角
plotter.camera_position = 'iso'
plotter.reset_camera()

# 打开窗口
plotter.show(interactive_update=True, auto_close=False)

# 动画循环（30秒，20 FPS）
dt = 0.05  # 时间步长（秒）
for frame in range(600):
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

    plotter.update()
    time.sleep(dt)

plotter.close()
