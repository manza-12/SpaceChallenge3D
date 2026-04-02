"""
train.py
========
GA-APF 训练主脚本（CLI 入口）

用法
----
    python train.py [--pop_size 30] [--generations 40] [--scenes 3] [--seed 42]

输出
----
    best_params.json  — 最优 APF 参数，供 demo.py 读取
"""

import argparse
import json
import time
import os

import numpy as np

from ga_engine import (
    GeneticAlgorithm, PARAM_BOUNDS, PARAM_NAMES
)
from fitness import evaluate_params_multi_scene, evaluate_params


def parse_args():
    parser = argparse.ArgumentParser(
        description='GA-APF 训练：用遗传算法优化无人机人工势场参数'
    )
    parser.add_argument('--pop_size',    type=int,   default=10,   help='种群大小（默认10，调试用）')
    parser.add_argument('--generations', type=int,   default=10,   help='进化代数（默认10，调试用）')
    parser.add_argument('--scenes',      type=int,   default=1,    help='每次评估的场景数（默认1，调试用）')
    parser.add_argument('--seed',        type=int,   default=42,   help='随机种子（默认42）')
    parser.add_argument('--elite',       type=int,   default=2,    help='精英个体数（默认2）')
    parser.add_argument('--tournament_k',type=int,   default=3,    help='锦标赛规模（默认3）')
    parser.add_argument('--sigma_frac',  type=float, default=0.10, help='高斯变异强度（默认0.10）')
    parser.add_argument('--output',      type=str,   default='best_params.json', help='输出文件路径')
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    print("=" * 60)
    print("  GA-APF 训练启动")
    print("=" * 60)
    print(f"  种群大小      : {args.pop_size}")
    print(f"  进化代数      : {args.generations}")
    print(f"  评估场景数    : {args.scenes}")
    print(f"  精英保留数    : {args.elite}")
    print(f"  锦标赛规模    : {args.tournament_k}")
    print(f"  高斯变异强度  : {args.sigma_frac}")
    print(f"  随机种子      : {args.seed}")
    print()
    print("  参数搜索边界:")
    for name in PARAM_NAMES:
        lo, hi = PARAM_BOUNDS[name]
        print(f"    {name:15s}: [{lo}, {hi}]")
    print("=" * 60)

    # ---- 定义适应度函数（多场景平均）----
    # _debug_counter 记录"每代第一个个体"，只对它打印 debug 信息
    _debug_counter = {'gen': -1, 'eval_in_gen': 0}

    def fitness_fn(params):
        _debug_counter['eval_in_gen'] += 1
        # 每隔 pop_size 次评估 = 新的一代，重置计数
        is_first_in_gen = (_debug_counter['eval_in_gen'] % args.pop_size == 1)
        if is_first_in_gen:
            _debug_counter['gen'] += 1
            print(f"\n  ── 第 {_debug_counter['gen']+1} 代 · 首个体 Debug ──")
        return evaluate_params_multi_scene(
            params,
            n_scenes=args.scenes,
            base_seed=args.seed,
            debug=is_first_in_gen,
        )

    # ---- 构造 GA 引擎 ----
    ga = GeneticAlgorithm(
        fitness_fn    = fitness_fn,
        pop_size      = args.pop_size,
        n_generations = args.generations,
        tournament_k  = args.tournament_k,
        n_elite       = args.elite,
        sigma_frac    = args.sigma_frac,
        seed          = args.seed,
        verbose       = True,
    )

    # ---- 运行进化 ----
    t0 = time.time()
    best_params = ga.run()
    elapsed = time.time() - t0

    print()
    print("=" * 60)
    print(f"  训练完成，耗时 {elapsed:.1f}s")
    print("  最优参数：")
    for k, v in best_params.items():
        print(f"    {k:15s} = {v:.6g}")
    print("=" * 60)

    # ---- 附加元数据后保存 ----
    output_data = {
        'params': best_params,
        'meta': {
            'best_fitness':    float(ga.best_fit_history[-1]),
            'final_mean_fit':  float(ga.mean_fit_history[-1]),
            'generations':     args.generations,
            'pop_size':        args.pop_size,
            'n_eval_scenes':   args.scenes,
            'elapsed_seconds': round(elapsed, 2),
            'seed':            args.seed,
        },
        'history': {
            'best_fitness': [float(x) for x in ga.best_fit_history],
            'mean_fitness': [float(x) for x in ga.mean_fit_history],
        }
    }

    out_path = os.path.abspath(args.output)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n💾 最优参数已保存至: {out_path}")
    print("   运行 `python demo.py` 可查看 3D 可视化演示。")


if __name__ == '__main__':
    main()
