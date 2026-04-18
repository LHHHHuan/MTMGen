# -*- coding: utf-8 -*-
"""
遍历 ./outputs 下所有子文件夹，查找其中的 result.csv，汇总统计：
- overall_mean_weighted: 用每个 csv 的 mean 行 + 该 csv 分子数量 做加权平均（真正的总体均值）
- overall_mean_of_means: 简单算所有 mean 行的平均值（不加权，仅参考）
- overall_best_mean: 所有 csv 的 best 行的平均值（不加权）

结果写入 ckpt/summary_all_results.csv
"""

import os
import csv

OUT_ROOT = "./outputs"
CKPT_DIR = "./ckpt"
SUMMARY_CSV = os.path.join(CKPT_DIR, "summary_all_results.csv")

# 和你之前 result.csv 一致
NUMERIC_COLS = [
    "vina_best",
    "vina_mean",
    "vina_max",
    "qed",
    "sa",
    "lipinski",
    "logp",
    "n_heavy",
    "LE",
    "Div_internal",   # 只在 mean 行有值，best 行一般为空
]


def safe_float(x):
    """把字符串安全转换成 float，空串/None 返回 None。"""
    if x is None:
        return None
    x = str(x).strip()
    if x == "":
        return None
    try:
        return float(x)
    except Exception:
        return None


def main():
    if not os.path.isdir(OUT_ROOT):
        print(f"输出根目录不存在：{OUT_ROOT}")
        return

    os.makedirs(CKPT_DIR, exist_ok=True)

    # 加权平均（mean）用到的总分子数
    total_mols_for_weighted = 0

    # 各列加权和：sum(mean_val * n_mols)
    sum_mean_weighted = {col: 0.0 for col in NUMERIC_COLS}

    # 各列“简单平均 of means”：sum(mean_val)、计数
    sum_mean_unweighted = {col: 0.0 for col in NUMERIC_COLS}
    cnt_mean_unweighted = {col: 0   for col in NUMERIC_COLS}

    # best 行的平均：sum(best_val)、计数
    sum_best = {col: 0.0 for col in NUMERIC_COLS}
    cnt_best = {col: 0   for col in NUMERIC_COLS}

    num_csv = 0

    for name in os.listdir(OUT_ROOT):
        subdir = os.path.join(OUT_ROOT, name)
        if not os.path.isdir(subdir):
            continue

        csv_path = os.path.join(subdir, "result.csv")
        if not os.path.isfile(csv_path):
            continue

        num_csv += 1
        print(f"处理 {csv_path}")

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                continue  # 空文件

            # 建列名到索引的映射
            col_idx = {col: i for i, col in enumerate(header)}

            # 第 1 行：mean
            try:
                mean_row_raw = next(reader)
            except StopIteration:
                continue

            # 第 2 行：best
            try:
                best_row_raw = next(reader)
            except StopIteration:
                best_row_raw = None

            # 统计该文件的分子数：剩余行（不包括 header/mean/best）
            n_mols = 0
            for row in reader:
                if not row:
                    continue
                # 可以简单认为后面每一行都是一个分子
                n_mols += 1

        # 解析 mean 行
        mean_vals = {}
        for col in NUMERIC_COLS:
            if col in col_idx and col_idx[col] < len(mean_row_raw):
                mean_vals[col] = safe_float(mean_row_raw[col_idx[col]])
            else:
                mean_vals[col] = None

        # 解析 best 行（如果有）
        best_vals = {}
        if best_row_raw is not None:
            for col in NUMERIC_COLS:
                if col in col_idx and col_idx[col] < len(best_row_raw):
                    best_vals[col] = safe_float(best_row_raw[col_idx[col]])
                else:
                    best_vals[col] = None
        else:
            best_vals = {col: None for col in NUMERIC_COLS}

        # === 累加 weighted mean ===
        # 注意：Div_internal 是基于该文件所有分子算的，所以我们对它做“简单平均 of means”，
        #      不再用分子数加权（否则含义不太清晰）。
        total_mols_for_weighted += n_mols
        for col in NUMERIC_COLS:
            v = mean_vals[col]
            if v is None:
                continue
            if col == "Div_internal":
                # 对 Div_internal：只做简单平均，不做 weighted by n_mols
                sum_mean_unweighted[col] += v
                cnt_mean_unweighted[col] += 1
            else:
                # 其它数值：既做加权，也做简单平均
                sum_mean_weighted[col]   += v * n_mols
                sum_mean_unweighted[col] += v
                cnt_mean_unweighted[col] += 1

        # === 累加 best 均值 ===
        for col in NUMERIC_COLS:
            v = best_vals[col]
            if v is None:
                continue
            # best 我们只做简单平均（每个 csv 一条 best，没有“分子数权重”的自然含义）
            sum_best[col] += v
            cnt_best[col] += 1

    if num_csv == 0:
        print("没有找到任何 result.csv，退出。")
        return

    # === 计算最终统计 ===
    # overall_mean_weighted：对除 Div_internal 外的列按分子数加权平均
    overall_mean_weighted = {}
    for col in NUMERIC_COLS:
        if col == "Div_internal":
            # Div_internal 不使用加权
            overall_mean_weighted[col] = ""
        else:
            if total_mols_for_weighted > 0:
                overall_mean_weighted[col] = (
                    sum_mean_weighted[col] / total_mols_for_weighted
                )
            else:
                overall_mean_weighted[col] = ""

    # overall_mean_of_means：对 mean 行简单平均（每个 csv 权重相同）
    overall_mean_of_means = {}
    for col in NUMERIC_COLS:
        if cnt_mean_unweighted[col] > 0:
            overall_mean_of_means[col] = (
                sum_mean_unweighted[col] / cnt_mean_unweighted[col]
            )
        else:
            overall_mean_of_means[col] = ""

    # overall_best_mean：对 best 行简单平均
    overall_best_mean = {}
    for col in NUMERIC_COLS:
        if cnt_best[col] > 0:
            overall_best_mean[col] = sum_best[col] / cnt_best[col]
        else:
            overall_best_mean[col] = ""

    # === 写 summary CSV ===
    header = [
        "label",      # 标记行类型：overall_mean_weighted / overall_mean_of_means / overall_best_mean
        "vina_best",
        "vina_mean",
        "vina_max",
        "qed",
        "sa",
        "lipinski",
        "logp",
        "n_heavy",
        "LE",
        "Div_internal",
    ]

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        # 行 1：加权总体均值
        writer.writerow([
            "overall_mean_weighted",
            overall_mean_weighted["vina_best"],
            overall_mean_weighted["vina_mean"],
            overall_mean_weighted["vina_max"],
            overall_mean_weighted["qed"],
            overall_mean_weighted["sa"],
            overall_mean_weighted["lipinski"],
            overall_mean_weighted["logp"],
            overall_mean_weighted["n_heavy"],
            overall_mean_weighted["LE"],
            overall_mean_weighted["Div_internal"],  # 这里为空字符串
        ])

        # 行 2：简单平均 of means（每个 csv 权重相同）
        writer.writerow([
            "overall_mean_of_means",
            overall_mean_of_means["vina_best"],
            overall_mean_of_means["vina_mean"],
            overall_mean_of_means["vina_max"],
            overall_mean_of_means["qed"],
            overall_mean_of_means["sa"],
            overall_mean_of_means["lipinski"],
            overall_mean_of_means["logp"],
            overall_mean_of_means["n_heavy"],
            overall_mean_of_means["LE"],
            overall_mean_of_means["Div_internal"],  # 这里是 Div_internal 的简单平均
        ])

        # 行 3：best 行的平均
        writer.writerow([
            "overall_best_mean",
            overall_best_mean["vina_best"],
            overall_best_mean["vina_mean"],
            overall_best_mean["vina_max"],
            overall_best_mean["qed"],
            overall_best_mean["sa"],
            overall_best_mean["lipinski"],
            overall_best_mean["logp"],
            overall_best_mean["n_heavy"],
            overall_best_mean["LE"],
            overall_best_mean["Div_internal"],      # 通常为空
        ])

    print(f"共统计 {num_csv} 个 result.csv")
    print(f"已写入汇总文件: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
