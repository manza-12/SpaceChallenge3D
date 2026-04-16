import argparse
import json
import time
import os
import numpy as np
from ga_engine import (
    GeneticAlgorithm, PARAM_BOUNDS, PARAM_NAMES
)
from fitness import evaluate_params_multi_scene, evaluate_params, _single_eval_wrapper
import concurrent.futures

# ===================== 2. 全局变量（必须放在这里，main函数外面）=====================
# _debug_counter 必须是全局变量，不能放在main函数里
_debug_counter = {'gen': -1, 'eval_in_gen': 0}


# ===================== 3. fitness_fn 函数定义 =====================
def fitness_fn(params_list):
    global _debug_counter
    # 更新评估计数
    _debug_counter['eval_in_gen'] += len(params_list)

    # 判断是否是新一代
    is_new_gen = (_debug_counter['eval_in_gen'] % args.pop_size == 0)
    if is_new_gen:
        _debug_counter['gen'] += 1
        print(f"\n  ── 第 {_debug_counter['gen'] + 1} 代 · 并行评估 ──")

    # 准备并行评估的任务列表
    eval_tasks = []
    for i, params in enumerate(params_list):
        # 仅对每代第一个个体开启debug
        is_first_in_gen = (i == 0 and is_new_gen)
        # 给每个个体分配独立随机种子，避免并行冲突
        individual_seed = args.seed + _debug_counter['gen'] * args.pop_size + i
        eval_tasks.append((params, individual_seed, is_first_in_gen))

    # 多进程并行评估
    max_workers = max(1, os.cpu_count() - 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        fitness_scores = list(executor.map(_single_eval_wrapper, eval_tasks))

    return np.array(fitness_scores)


# ===================== 4. parse_args 函数（你原来的代码，不用改）=====================
def parse_args():
    parser = argparse.ArgumentParser(
        description='GA-APF 训练：用遗传算法优化无人机人工势场参数'
    )
    parser.add_argument('--pop_size', type=int, default=200, help='种群大小（固定20段×10个=200）')
    parser.add_argument('--generations', type=int, default=500, help='进化代数次数')
    parser.add_argument('--scenes', type=int, default=5, help='每次评估的场景数（默认5）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（默认42）')
    parser.add_argument('--elite', type=int, default=2, help='精英个体数（默认2）')
    parser.add_argument('--tournament_k', type=int, default=3, help='锦标赛规模（默认3）')
    parser.add_argument('--sigma_frac', type=float, default=0.10, help='高斯变异强度（默认0.10）')
    parser.add_argument('--output', type=str, default='best_params.json', help='输出文件路径')
    return parser.parse_args()


# ===================== 5. main 函数（你原来的代码，不用改）=====================
def main():
    global args  # 【必须加global！】让fitness_fn能访问到args参数
    args = parse_args()
    np.random.seed(args.seed)

    # 【这里保留你原来的main函数里的所有代码，完全不用改】
    # 包括打印配置、构造GA引擎、运行run()、保存结果的所有代码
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

    # ---- 构造 GA 引擎 ----
    ga = GeneticAlgorithm(
        fitness_fn=fitness_fn,
        pop_size=args.pop_size,
        n_generations=args.generations,
        tournament_k=args.tournament_k,
        n_elite=args.elite,
        sigma_frac=args.sigma_frac,
        seed=args.seed,
        verbose=True,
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
            'best_fitness': float(ga.best_fit_history[-1]),
            'final_mean_fit': float(ga.mean_fit_history[-1]),
            'generations': args.generations,
            'pop_size': args.pop_size,
            'n_eval_scenes': args.scenes,
            'elapsed_seconds': round(elapsed, 2),
            'seed': args.seed,
        },
        'history': {
            'best_fitness': [float(x) for x in ga.best_fit_history],
            'mean_fitness': [float(x) for x in ga.mean_fit_history],
        }
    }
    out_path = os.path.abspath(args.output)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] 最优参数已保存至: {out_path}")
    print("   运行 `python demo.py` 可查看 3D 可视化演示。")


# ===================== 6. 最末尾：Windows多进程必须加的代码 =====================
# 【绝对不能把main()直接放在全局！必须用if __name__ == '__main__'包裹】
if __name__ == '__main__':
    # Windows系统多进程强制要求，避免无限创建进程
    import multiprocessing

    multiprocessing.freeze_support()
    # 调用main函数
    main()
