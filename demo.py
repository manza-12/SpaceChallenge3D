"""
demo.py
=======
GA-APF 演示脚本

读取 best_params.json，使用进化后的最优 APF 参数，
开启 PyVista 3D 可视化，展示无人机集群飞行轨迹。

用法
----
    python demo.py [--params best_params.json] [--seed 0]
"""

import argparse
import json
import os
import time

import numpy as np

from uav_model import (
    DroneSwarmEnv, DT,
    generate_no_fly_zones, generate_target
)


# ========================= 默认参数（若无 best_params.json）=========================
FALLBACK_PARAMS = {
    'K_ATT':        0.5,
    'K_REP':        15000.0,
    'REP_RANGE':    250.0,
    'RANDOM_FORCE': 0.15,
}


def parse_args():
    parser = argparse.ArgumentParser(description='GA-APF 3D 可视化演示')
    parser.add_argument('--params', type=str, default='best_params.json',
                        help='最优参数 JSON 文件路径（默认 best_params.json）')
    parser.add_argument('--seed',   type=int, default=None,
                        help='随机种子（控制场景复现）')
    return parser.parse_args()


def load_params(json_path: str) -> dict:
    """从 JSON 文件读取参数；文件不存在时使用回退默认值。"""
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # 兼容两种格式：{'params': {...}} 或直接 {...}
        params = data.get('params', data)
        print(f"✅ 读取最优参数: {json_path}")
        meta = data.get('meta', {})
        if meta:
            print(f"   训练适应度: {meta.get('best_fitness', 'N/A'):.2f} | "
                  f"代数: {meta.get('generations', 'N/A')} | "
                  f"种群: {meta.get('pop_size', 'N/A')}")
    else:
        params = FALLBACK_PARAMS
        print(f"⚠️  未找到 {json_path}，使用默认参数。请先运行 train.py。")

    print("\n  APF 参数:")
    for k, v in params.items():
        print(f"    {k:15s} = {v:.6g}")
    print()
    return params


def run_demo(params: dict, seed=None):
    """初始化可视化环境并运行演示。"""
    if seed is not None:
        np.random.seed(seed)

    # 生成场景
    no_fly_zones = generate_no_fly_zones()
    target       = generate_target()

    print("🚀 启动 3D 可视化演示...")
    print("   场景已生成：")
    print(f"   - 禁飞区数量: {len(no_fly_zones)}")
    print(f"   - 目标位置:   {target[0].round(1)}")
    print()
    print("  [关闭 PyVista 窗口可退出演示]")
    print()

    # 创建可视化环境（headless=False）
    env = DroneSwarmEnv(
        params       = params,
        headless     = False,
        no_fly_zones = no_fly_zones,
        target       = target,
    )

    # 主循环：逐步仿真 + 渲染 + 打印状态
    frame = 0
    while not env.done:
        done, info = env.step()
        frame += 1

        # 每 20 步打印一次状态
        if frame % 20 == 0:
            elapsed = frame * DT
            print(
                f"  [{elapsed:6.1f}s | step {info['step']:4d}] "
                f"到达: {info['n_arrived']:2d}/10  "
                f"碰撞: {info['n_collided']:2d}/10  "
                f"飞行中: {info['n_active']:2d}/10"
            )

        # 控制演示帧率（与原始脚本保持一致）
        time.sleep(DT)

    # 最终报告
    print()
    print("=" * 50)
    n_arr = info['n_arrived']
    n_col = info['n_collided']
    total_time = info['step'] * DT
    print(f"  演示结束：总用时 {total_time:.1f}s")
    print(f"  到达目标: {n_arr}/10 架  碰撞禁飞区: {n_col}/10 架")
    if n_arr == 10:
        print("  🎉 全部无人机成功到达目标！")
    elif n_arr > 0:
        print(f"  ✅ {n_arr} 架无人机到达目标。")
    else:
        print("  ❌ 无无人机到达目标，建议重新训练。")
    print("=" * 50)

    # 保持窗口直到用户关闭
    try:
        env.plotter.show()
    except Exception:
        pass
    env.close()


def main():
    args   = parse_args()
    params = load_params(args.params)
    run_demo(params, seed=args.seed)


if __name__ == '__main__':
    main()
