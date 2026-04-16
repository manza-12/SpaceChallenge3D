"""
simulation_3d.py
===============
纯可视化层：接收仿真轨迹数据，渲染 3D 场景。
不包含任何仿真逻辑。
"""

import pyvista as pv
import numpy as np
import time

pv.set_error_output_file('nul')

MAX_TRAJECTORY_POINTS = 600
TRAJ_LINE_WIDTH = 2
TRAJ_COLORS = [
    [0, 255, 0], [0, 180, 0], [0, 0, 255], [0, 100, 255], [0, 180, 255],
    [30, 0, 255], [80, 0, 255], [0, 220, 220], [60, 150, 255], [100, 100, 255]
]


def visualize(positions_history, no_fly_zones, target_pos, target_radius=20.0,
              dt=0.05, speed_factor=1.0):
    """
    3D 可视化回放。

    Parameters
    ----------
    positions_history : list of np.ndarray, shape (n_aircraft, 3)
        每个时间步的飞行器位置列表。
    no_fly_zones : list of (pos[3], radius)
        禁飞区。
    target_pos : np.ndarray shape (3,)
        目标中心。
    target_radius : float
        目标半径。
    dt : float
        时间步长（秒）。
    speed_factor : float
        回放速度倍率（>1 加速，<1 减速）。
    """
    n_aircraft = positions_history[0].shape[0]

    plotter = pv.Plotter()
    plotter.set_background('white')

    # 空域边框
    bounds_box = pv.Box(bounds=[0, 4000, 0, 500, 0, 500])
    plotter.add_mesh(bounds_box, color='lightgray', opacity=0.1, style='surface')
    plotter.show_bounds(
        bounds=[0, 4000, 0, 500, 0, 500],
        grid='back', location='outer', ticks='outside',
        xtitle='航向 (m)', ytitle='横向 (m)', ztitle='高度 (m)',
        font_size=10, color='gray'
    )

    # 禁飞区
    for pos, radius in no_fly_zones:
        cyl = pv.Cylinder(center=pos, direction=[0, 0, 1], radius=radius, height=500)
        plotter.add_mesh(cyl, color='red', opacity=0.3)

    # 目标区
    tgt_cyl = pv.Cylinder(
        center=target_pos, direction=[0, 0, 1],
        radius=target_radius, height=500
    )
    plotter.add_mesh(tgt_cyl, color='yellow', opacity=0.5)

    # 飞行器点云
    aircraft_points = pv.PolyData(positions_history[0].copy())
    plotter.add_points(
        aircraft_points,
        scalars=np.arange(n_aircraft),
        cmap=['green'] * 2 + ['blue'] * 8,
        point_size=8,
        render_points_as_spheres=True,
        show_scalar_bar=False
    )

    # 轨迹 actors
    traj_actors = [None] * n_aircraft
    traj_history = [[] for _ in range(n_aircraft)]

    plotter.camera_position = 'iso'
    plotter.reset_camera()
    plotter.show(interactive_update=True, auto_close=False, window_size=(1200, 800))

    total_frames = len(positions_history)
    for frame_idx in range(total_frames):
        positions = positions_history[frame_idx]

        # 更新轨迹
        for i in range(n_aircraft):
            traj_history[i].append(positions[i].copy())
            if len(traj_history[i]) > MAX_TRAJECTORY_POINTS:
                traj_history[i].pop(0)

            if len(traj_history[i]) >= 2:
                pts   = np.array(traj_history[i])
                n_pts = len(pts)
                traj_line        = pv.PolyData()
                traj_line.points = pts
                traj_line.lines  = np.hstack([[2, j, j + 1] for j in range(n_pts - 1)])

                if traj_actors[i] is None:
                    traj_actors[i] = plotter.add_mesh(
                        traj_line,
                        color=TRAJ_COLORS[i],
                        line_width=TRAJ_LINE_WIDTH,
                        opacity=0.8
                    )
                else:
                    traj_actors[i].GetMapper().SetInputData(traj_line)

        # 更新点云（防闪烁）
        aircraft_points.points = positions
        aircraft_points.Modified()
        plotter.update()
        plotter.iren.process_events()

        time.sleep(dt / speed_factor)

    plotter.close()
