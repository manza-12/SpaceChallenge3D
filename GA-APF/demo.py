"""
demo.py
=======
演示入口：
1. 从 best_params.json 读取 APF 最优参数
2. 运行仿真（纯计算，无可视化）
3. 收集完整轨迹，传给 simulation_3d.py 回放
"""

import argparse
import json
import os

import numpy as np

from uav_model import DroneSwarmEnv, DT, generate_no_fly_zones, generate_target


FALLBACK_PARAMS = {
    'K_ATT':        0.5,
    'K_REP':    15000.0,
    'REP_RANGE':   250.0,
    'RANDOM_FORCE':   0.15,
}


def parse_args():
    parser = argparse.ArgumentParser(description='GA-APF 演示')
    parser.add_argument('--params', type=str, default='best_params.json')
    parser.add_argument('--seed',   type=int, default=None)
    return parser.parse_args()


def load_params(json_path):
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        params = data.get('params', data)
        print(f"读取最优参数: {json_path}")
        meta = data.get('meta', {})
        if meta:
            print(f"  训练适应度: {meta.get('best_fitness', 'N/A'):.2f}  "
                  f"代数: {meta.get('generations', 'N/A')}  "
                  f"种群: {meta.get('pop_size', 'N/A')}")
    else:
        params = FALLBACK_PARAMS
        print(f"未找到 {json_path}，使用默认参数。请先运行 train.py。")
    print("\nAPF 参数:")
    for k, v in params.items():
        print(f"  {k:15s} = {v:.6g}")
    print()
    return params


def main():
    args   = parse_args()
    params = load_params(args.params)

    if args.seed is not None:
        np.random.seed(args.seed)

    print("运行仿真...")
    env = DroneSwarmEnv(params, headless=True, record_trajectory=True)
    info = env.run_episode()

    print(f"\n仿真结束（step={info['step']}）")
    print(f"  到达: {info['n_arrived']}/10  碰撞: {info['n_collided']}/10")

    # 传给可视化层回放
    print("\n启动 3D 回放...")
    from simulation_3d import visualize
    visualize(
        positions_history = info['trajectory_history'],
        no_fly_zones      = env.no_fly_zones,
        target_pos        = env.target_pos,
        target_radius      = env.target_radius,
        dt                = DT,
        speed_factor       = 10.0,
    )


if __name__ == '__main__':
    main()
