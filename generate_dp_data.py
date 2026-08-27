"""
generate_dp_data.py
===================
生成1+1D Directed Percolation时空构型数据。

L_list = [24, 48, 72, 96, 120]
  - L=24,48,72,96: 若已有数据则跳过
  - L=120: 若已有数据则跳过，否则生成

物理核心：奇偶交错步更新（ODD_STEP=2）——pc精度的关键
  - 偶数时步：i=0,2,4,... 的活跃位点尝试感染邻居
  - 奇数时步：i=1,3,5,... 的活跃位点尝试感染邻居
  - 活跃位点感染邻居后自身消亡，故ρ_max≈0.44<0.5

T_save(L) = ceil(L^1.58 * 1.5 * 0.3)（保留后30%稳态时间步）
  L=24:  69步   ~0.2GB
  L=48: 205步   ~1.3GB
  L=72: 388步   ~3.7GB
  L=96: 611步   ~7.7GB
  L=120:868步  ~13.7GB
  合计约27GB

p值网格（33个）：
  远端：0.55~0.62 步长0.01，0.67~0.75 步长0.01
  临界区：0.63~0.66 步长0.002

用法：
  conda activate dp_vae
  cd /home/sjm/Documents/A_VAE_DP
  python3 generate_dp_data.py
"""

import numpy as np
import math
import os
import random
import time
from multiprocessing import Pool


# ─────────────────────────────────────────────────────────
# p值网格
# ─────────────────────────────────────────────────────────
def make_p_list():
    p_left   = np.arange(0.550, 0.630, 0.010)
    p_crit   = np.arange(0.630, 0.661, 0.002)
    p_right  = np.arange(0.670, 0.751, 0.010)
    p_all    = np.concatenate([p_left, p_crit, p_right])
    return sorted(set([round(p, 4) for p in p_all]))


P_LIST = make_p_list()

# ─────────────────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────────────────
CFG = {
    "L_list"     : [24, 48, 72, 96, 120, 144, 168],
    "num_sample" : 1000,
    "num_thread" : 28,
    "z"          : 1.58,
    "T_factor"   : 1.5,
    "T_warmup"   : 0.7,
    "save_root"  : "DP_data",
}


# ─────────────────────────────────────────────────────────
# 物理核心：奇偶交错步更新
# ─────────────────────────────────────────────────────────
def dp_step(arr, p, time_step):
    ODD_STEP = 2
    start    = time_step % ODD_STEP
    L        = len(arr)
    arr_new  = arr.copy()
    for i in range(start, L, ODD_STEP):
        if arr[i] == 1:
            if random.random() < p:
                arr_new[(i - 1) % L] = 1
            if random.random() < p:
                arr_new[(i + 1) % L] = 1
            arr_new[i] = 0
    return arr_new


def generate_one_sample(args):
    p, L, T_total, T_warmup_steps, seed = args
    random.seed(seed)
    np.random.seed(seed % (2 ** 31))
    arr       = np.ones(L, dtype=np.int8)
    spacetime = []
    for t in range(T_total):
        arr = dp_step(arr, p, t)
        if t >= T_warmup_steps:
            spacetime.append(arr.copy())
        if arr.sum() == 0:
            for _ in range(T_total - t - 1):
                spacetime.append(np.zeros(L, dtype=np.int8))
            break
    T_save = T_total - T_warmup_steps
    result = np.array(spacetime, dtype=np.uint8)
    if len(result) < T_save:
        pad    = np.zeros((T_save - len(result), L), dtype=np.uint8)
        result = np.vstack([result, pad])
    return result[:T_save]


def generate_batch(L, p, num_sample, T_total, T_warmup_steps,
                   num_thread, base_seed=0):
    args_list = [(p, L, T_total, T_warmup_steps, base_seed + i)
                 for i in range(num_sample)]
    with Pool(processes=num_thread) as pool:
        results = pool.map(generate_one_sample, args_list)
    return np.array(results, dtype=np.uint8)


# ─────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  generate_dp_data.py")
    print(f"  L_list={CFG['L_list']}  {len(P_LIST)}个p值")
    print("=" * 65)

    t0_all = time.time()
    total  = 0
    done   = 0

    for L in CFG["L_list"]:
        T_base         = math.ceil(L ** CFG["z"])
        T_total        = int(T_base * CFG["T_factor"])
        T_warmup_steps = int(T_total * CFG["T_warmup"])
        T_save         = T_total - T_warmup_steps
        save_dir       = os.path.join(CFG["save_root"], str(L))
        os.makedirs(save_dir, exist_ok=True)

        mem_p   = CFG["num_sample"] * T_save * L / 1024 ** 2
        mem_all = mem_p * len(P_LIST) / 1024

        print(f"\n{'─'*65}")
        print(f"  L={L}: T_total={T_total}  T_save={T_save}  "
              f"num_sample={CFG['num_sample']}")
        print(f"  单p≈{mem_p:.0f}MB  全部≈{mem_all:.1f}GB")

        total += len(P_LIST)
        t0_L   = time.time()

        for p in P_LIST:
            save_path     = os.path.join(save_dir, f"{p:.4f}.npy")
            save_path_old = os.path.join(save_dir, f"{p:.3f}.npy")
            if os.path.exists(save_path) or os.path.exists(save_path_old):
                done += 1
                continue

            t0   = time.time()
            data = generate_batch(L, p, CFG["num_sample"], T_total,
                                  T_warmup_steps, CFG["num_thread"],
                                  base_seed=int(p * 100000))
            np.save(save_path, data)
            done += 1
            rho   = float(data.mean())
            print(f"  [完成] L={L}, p={p:.4f}  shape={data.shape}  "
                  f"ρ={rho:.4f}  {time.time()-t0:.1f}s  [{done}/{total}]")

        print(f"  L={L} 完成，耗时{(time.time()-t0_L)/60:.1f}分钟")

    print(f"\n{'='*65}")
    print(f"  全部完成！总耗时{(time.time()-t0_all)/60:.1f}分钟")
    print(f"  已有数据自动跳过")


if __name__ == "__main__":
    main()
