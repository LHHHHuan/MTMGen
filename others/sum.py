# -*- coding: utf-8 -*-
"""
遍历 ./outputs 下的子文件夹：
- 若存在 results.pt，则在该子文件夹内生成 result.csv
- CSV 结构：
  - 第 1 行：各指标的平均值 + Div_internal（internal diversity）
  - 第 2 行：各指标的“最优值”（best），按 vina_best（越负越好）选一条分子
  - 后面每行：一个分子的具体指标

列包括：
idx, smiles,
vina_best, vina_mean, vina_max,
qed, sa, lipinski, logp,
n_heavy, LE,
Div_internal
"""

import os
import sys
import csv

# --- 处理缺少 easydict 的情况（为了解析 .pt） ---
try:
    import easydict  # 如果环境里已有就用这个
except ImportError:
    import types
    class EasyDict(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError:
                raise AttributeError(name)
        def __setattr__(self, name, value):
            self[name] = value
    easydict = types.ModuleType("easydict")
    easydict.EasyDict = EasyDict
    sys.modules["easydict"] = easydict

import torch
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

# 根目录下 outputs
OUT_ROOT = "./outputs"


def calc_diversity_from_fps(fps):
    """
    fps: RDKit 指纹列表（ExplicitBitVect）
    返回：平均 1 - TanimotoSimilarity，即 Internal Diversity
    """
    n = len(fps)
    if n < 2:
        return 0.0

    total_dist = 0.0
    pair_count = 0

    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i+1:])
        for sim in sims:
            total_dist += (1.0 - sim)
        pair_count += len(sims)

    if pair_count == 0:
        return 0.0
    return total_dist / pair_count


def process_one_result_pt(pt_path, csv_path):
    """对单个 results.pt 生成一个 csv。"""
    print(f"Processing: {pt_path}")
    data = torch.load(pt_path, map_location="cpu")

    if not isinstance(data, (list, tuple)):
        raise ValueError(
            "期望 results.pt 顶层是 list/tuple，每个元素是一条结果，实际类型: {}".format(type(data))
        )

    rows = []        # 每个分子的记录
    fps_for_div = [] # 用于计算多样性

    for idx, record in enumerate(data):
        # record: {'mol','vina','qed','sa','lipinski','logp'}
        mol = record.get("mol", None)

        if mol is not None:
            smiles = Chem.MolToSmiles(mol)
            n_heavy = mol.GetNumHeavyAtoms()
            # 用于多样性计算的 Morgan 指纹
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol, radius=2, nBits=2048
            )
            fps_for_div.append(fp)
        else:
            smiles = ""
            n_heavy = None

        # === vina: list[dict]，取其中的 affinity ===
        vina_list = record.get("vina", [])
        affinities = [v["affinity"] for v in vina_list if "affinity" in v]

        if len(affinities) > 0:
            vina_best = min(affinities)               # 最优（最负）
            vina_mean = sum(affinities) / len(affinities)
            vina_max = max(affinities)                # 最差（最不负）
        else:
            vina_best = None
            vina_mean = None
            vina_max = None

        qed = record.get("qed", None)
        sa = record.get("sa", None)
        lipinski = record.get("lipinski", None)
        logp = record.get("logp", None)

        # numpy.int64 -> int，保持整型
        try:
            if lipinski is not None:
                lipinski = int(lipinski)
        except Exception:
            pass

        # 计算 LE = -vina_best / n_heavy
        if (vina_best is not None) and (n_heavy is not None) and (n_heavy > 0):
            LE = -float(vina_best) / float(n_heavy)
        else:
            LE = None

        row = {
            "idx": idx,
            "smiles": smiles,
            "vina_best": vina_best,
            "vina_mean": vina_mean,
            "vina_max": vina_max,
            "qed": qed,
            "sa": sa,
            "lipinski": lipinski,
            "logp": logp,
            "n_heavy": n_heavy,
            "LE": LE,
        }
        rows.append(row)

    # === 计算整体多样性 Div ===
    if len(fps_for_div) >= 2:
        div_all = calc_diversity_from_fps(fps_for_div)
    else:
        div_all = 0.0

    # === 计算各数值指标的平均值（不含 None） ===
    numeric_cols = [
        "vina_best",
        "vina_mean",
        "vina_max",
        "qed",
        "sa",
        "lipinski",
        "logp",
        "n_heavy",
        "LE",
    ]

    mean_row = {
        "idx": "mean",
        "smiles": "",
    }

    for col in numeric_cols:
        vals = [r[col] for r in rows if r[col] is not None]
        if len(vals) > 0:
            mean_val = float(sum(vals) / len(vals))
        else:
            mean_val = ""
        mean_row[col] = mean_val

    # 把 Div_internal 放到 summary 行
    mean_row["Div_internal"] = div_all

    # === 选出“效果最好”的一条（best）===
    # 定义：vina_best 越小（越负）越好
    best_row = {
        "idx": "best",
        "smiles": "",
        "vina_best": "",
        "vina_mean": "",
        "vina_max": "",
        "qed": "",
        "sa": "",
        "lipinski": "",
        "logp": "",
        "n_heavy": "",
        "LE": "",
        "Div_internal": "",
    }
    # 找出有有效 vina_best 的行
    valid_with_vina = [r for r in rows if r["vina_best"] is not None]
    if len(valid_with_vina) > 0:
        best_sample = min(valid_with_vina, key=lambda r: r["vina_best"])
    else:
        # 如果没有 vina_best，就退而用 QED 最大作为 best（可选）
        valid_with_qed = [r for r in rows if r["qed"] is not None]
        if len(valid_with_qed) > 0:
            best_sample = max(valid_with_qed, key=lambda r: r["qed"])
        else:
            best_sample = None

    if best_sample is not None:
        for col in numeric_cols:
            best_row[col] = best_sample[col]
        best_row["smiles"] = best_sample["smiles"]

    # === 写 CSV ===
    header = [
        "idx",
        "smiles",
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

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        # 第 1 行：平均值 + Div_internal
        writer.writerow([
            mean_row["idx"],
            mean_row["smiles"],
            mean_row.get("vina_best", ""),
            mean_row.get("vina_mean", ""),
            mean_row.get("vina_max", ""),
            mean_row.get("qed", ""),
            mean_row.get("sa", ""),
            mean_row.get("lipinski", ""),
            mean_row.get("logp", ""),
            mean_row.get("n_heavy", ""),
            mean_row.get("LE", ""),
            mean_row.get("Div_internal", ""),
        ])

        # 第 2 行：best（效果最好的一条）
        writer.writerow([
            best_row["idx"],
            best_row["smiles"],
            best_row.get("vina_best", ""),
            best_row.get("vina_mean", ""),
            best_row.get("vina_max", ""),
            best_row.get("qed", ""),
            best_row.get("sa", ""),
            best_row.get("lipinski", ""),
            best_row.get("logp", ""),
            best_row.get("n_heavy", ""),
            best_row.get("LE", ""),
            best_row.get("Div_internal", ""),
        ])

        # 后面每行：具体分子，Div_internal 置空
        for r in rows:
            writer.writerow([
                r["idx"],
                r["smiles"],
                r["vina_best"] if r["vina_best"] is not None else "",
                r["vina_mean"] if r["vina_mean"] is not None else "",
                r["vina_max"] if r["vina_max"] is not None else "",
                r["qed"]       if r["qed"] is not None else "",
                r["sa"]        if r["sa"] is not None else "",
                r["lipinski"]  if r["lipinski"] is not None else "",
                r["logp"]      if r["logp"] is not None else "",
                r["n_heavy"]   if r["n_heavy"] is not None else "",
                r["LE"]        if r["LE"] is not None else "",
                "",  # Div_internal
            ])

    print(f"分子数: {len(rows)}")
    print(f"Internal Diversity (Div_internal): {div_all}")
    print(f"已生成 CSV: {csv_path}")
    print("--------------------------------------------------")


def main():
    if not os.path.isdir(OUT_ROOT):
        print(f"输出根目录不存在：{OUT_ROOT}")
        return

    for name in os.listdir(OUT_ROOT):
        subdir = os.path.join(OUT_ROOT, name)
        if not os.path.isdir(subdir):
            continue

        pt_path = os.path.join(subdir, "results.pt")
        if os.path.isfile(pt_path):
            csv_path = os.path.join(subdir, "result.csv")
            try:
                process_one_result_pt(pt_path, csv_path)
            except Exception as e:
                print(f"处理 {pt_path} 时出错：{e}")


if __name__ == "__main__":
    main()
