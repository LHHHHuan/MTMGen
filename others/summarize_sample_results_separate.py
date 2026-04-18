#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors
from rdkit.Chem.QED import qed
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


def safe_float(x, default=float("nan")):
    try:
        v = float(x)
        return v
    except Exception:
        return default


def mean_ignore_nan(vals: List[float]) -> float:
    xs = []
    for v in vals:
        try:
            fv = float(v)
            if not math.isnan(fv):
                xs.append(fv)
        except Exception:
            pass
    return float(sum(xs) / len(xs)) if xs else float("nan")


def calc_sa_simple(mol: Chem.Mol) -> float:
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    return 1.0 + 0.2 * rb


def calc_lipinski_violations(mol: Chem.Mol) -> int:
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)

    v = 0
    if mw > 500:
        v += 1
    if logp > 5:
        v += 1
    if hbd > 5:
        v += 1
    if hba > 10:
        v += 1
    return v


def calc_le(vina: float, mol: Optional[Chem.Mol]) -> float:
    if mol is None:
        return float("nan")
    ha = mol.GetNumHeavyAtoms()
    if ha <= 0 or math.isnan(vina):
        return float("nan")
    return -vina / ha


def calc_diversity(mols: List[Chem.Mol]) -> float:
    valid = [m for m in mols if m is not None]
    if len(valid) < 2:
        return float("nan")

    fps = []
    for m in valid:
        try:
            smi = Chem.MolToSmiles(m)
            m2 = Chem.MolFromSmiles(smi)
            if m2 is not None:
                fps.append(Chem.RDKFingerprint(m2))
        except Exception:
            pass

    if len(fps) < 2:
        return float("nan")

    sims = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))

    if not sims:
        return float("nan")

    return 1.0 - float(sum(sims) / len(sims))


def extract_best_vina(vina_field: Any) -> float:
    """
    兼容：
    1) vina = [{'affinity': -8.1, ...}, ...]
    2) vina = -8.1
    3) vina = EasyDict / object with affinity
    """
    if vina_field is None:
        return float("nan")

    if isinstance(vina_field, (int, float)):
        return safe_float(vina_field)

    if isinstance(vina_field, list):
        affs = []
        for x in vina_field:
            if isinstance(x, dict):
                if "affinity" in x:
                    affs.append(safe_float(x["affinity"]))
            else:
                try:
                    if hasattr(x, "get"):
                        affs.append(safe_float(x.get("affinity", float("nan"))))
                    elif hasattr(x, "affinity"):
                        affs.append(safe_float(x.affinity))
                except Exception:
                    pass
        affs = [a for a in affs if not math.isnan(a)]
        return min(affs) if affs else float("nan")

    try:
        if hasattr(vina_field, "get"):
            return safe_float(vina_field.get("affinity", float("nan")))
        if hasattr(vina_field, "affinity"):
            return safe_float(vina_field.affinity)
    except Exception:
        pass

    return float("nan")


def extract_mol(record: Dict[str, Any]) -> Optional[Chem.Mol]:
    mol = record.get("mol", None)
    if mol is None:
        return None
    try:
        _ = mol.GetNumAtoms()
        return mol
    except Exception:
        return None


def summarize_one_pt_file(pt_file: Path, metrics_csv_name: str) -> Optional[Dict[str, Any]]:
    try:
        data = torch.load(pt_file, map_location="cpu")
    except Exception:
        return None

    if data is None or (not isinstance(data, list)) or len(data) == 0:
        return None

    rows = []
    mols_for_div = []

    for i, rec in enumerate(data):
        if not isinstance(rec, dict):
            continue

        mol = extract_mol(rec)
        vina = extract_best_vina(rec.get("vina", None))
        success = int((not math.isnan(vina)) and (vina < 0.0))

        try:
            qed_val = float(rec["qed"]) if "qed" in rec else (float(qed(mol)) if mol is not None else float("nan"))
        except Exception:
            qed_val = float("nan")

        try:
            sa_val = float(rec["sa"]) if "sa" in rec else (float(calc_sa_simple(mol)) if mol is not None else float("nan"))
        except Exception:
            sa_val = float("nan")

        try:
            logp_val = float(rec["logp"]) if "logp" in rec else (float(Crippen.MolLogP(mol)) if mol is not None else float("nan"))
        except Exception:
            logp_val = float("nan")

        try:
            lip_val = float(rec["lipinski"]) if "lipinski" in rec else (float(calc_lipinski_violations(mol)) if mol is not None else float("nan"))
        except Exception:
            lip_val = float("nan")

        try:
            ha_val = float(mol.GetNumHeavyAtoms()) if mol is not None else float("nan")
        except Exception:
            ha_val = float("nan")

        le_val = calc_le(vina, mol)

        row = {
            "idx": rec.get("orig_idx", i),
            "vina": vina,
            "success": success,
            "QED": qed_val,
            "SA": sa_val,
            "LogP": logp_val,
            "Lipinski": lip_val,
            "LE": le_val,
            "HeavyAtoms": ha_val,
        }
        rows.append(row)

        if mol is not None:
            mols_for_div.append(mol)

    if len(rows) == 0:
        return None

    df = pd.DataFrame(rows)

    n_total = int(len(df))
    n_success = int(df["success"].sum())
    sr = float(n_success / n_total) if n_total > 0 else float("nan")
    diversity = calc_diversity(mols_for_div)

    mean_row = {
        "idx": "MEAN",
        "vina": mean_ignore_nan(df["vina"].tolist()),
        "success": n_success,
        "QED": mean_ignore_nan(df["QED"].tolist()),
        "SA": mean_ignore_nan(df["SA"].tolist()),
        "LogP": mean_ignore_nan(df["LogP"].tolist()),
        "Lipinski": mean_ignore_nan(df["Lipinski"].tolist()),
        "LE": mean_ignore_nan(df["LE"].tolist()),
        "HeavyAtoms": mean_ignore_nan(df["HeavyAtoms"].tolist()),
        "n_total": n_total,
        "n_success": n_success,
        "SR": sr,
        "Diversity": diversity,
        "source_pt": pt_file.name,
    }

    out_df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)
    out_csv = pt_file.parent / metrics_csv_name
    out_df.to_csv(out_csv, index=False)

    return {
        "sample": pt_file.parent.name,
        "n_total": n_total,
        "n_success": n_success,
        "SR": sr,
        "vina": mean_row["vina"],
        "QED": mean_row["QED"],
        "SA": mean_row["SA"],
        "LogP": mean_row["LogP"],
        "Lipinski": mean_row["Lipinski"],
        "LE": mean_row["LE"],
        "HeavyAtoms": mean_row["HeavyAtoms"],
        "Diversity": diversity,
        "source_pt": pt_file.name,
    }


def summarize_for_one_kind(result_root: Path, prefix: str, pt_name: str, metrics_csv_name: str, final_csv_name: str):
    sample_dirs = sorted([
        p for p in result_root.iterdir()
        if p.is_dir() and p.name.startswith(prefix)
    ])

    all_rows = []
    skipped = 0

    for sample_dir in sample_dirs:
        pt_file = sample_dir / pt_name
        if not pt_file.exists():
            skipped += 1
            continue

        summary = summarize_one_pt_file(pt_file, metrics_csv_name)
        if summary is None:
            skipped += 1
            continue

        all_rows.append(summary)
        print(f"[OK] {pt_name} -> {sample_dir.name}", flush=True)

    if len(all_rows) == 0:
        print(f"[WARN] no valid samples found for {pt_name}", flush=True)
        return

    result_df = pd.DataFrame(all_rows)

    final_mean = {
        "sample": "FINAL_MEAN",
        "n_total": mean_ignore_nan(result_df["n_total"].tolist()),
        "n_success": mean_ignore_nan(result_df["n_success"].tolist()),
        "SR": mean_ignore_nan(result_df["SR"].tolist()),
        "vina": mean_ignore_nan(result_df["vina"].tolist()),
        "QED": mean_ignore_nan(result_df["QED"].tolist()),
        "SA": mean_ignore_nan(result_df["SA"].tolist()),
        "LogP": mean_ignore_nan(result_df["LogP"].tolist()),
        "Lipinski": mean_ignore_nan(result_df["Lipinski"].tolist()),
        "LE": mean_ignore_nan(result_df["LE"].tolist()),
        "HeavyAtoms": mean_ignore_nan(result_df["HeavyAtoms"].tolist()),
        "Diversity": mean_ignore_nan(result_df["Diversity"].tolist()),
        "source_pt": pt_name,
    }

    result_df = pd.concat([result_df, pd.DataFrame([final_mean])], ignore_index=True)

    out_csv = result_root / final_csv_name
    result_df.to_csv(out_csv, index=False)

    print(f"[DONE] {pt_name} valid samples: {len(all_rows)}", flush=True)
    print(f"[DONE] {pt_name} skipped samples: {skipped}", flush=True)
    print(f"[DONE] saved: {out_csv}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result_root",
        type=str,
        required=True,
        help="包含 sample_* 目录的根目录",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="sample",
        help="sample目录前缀，默认 sample",
    )
    args = parser.parse_args()

    result_root = Path(args.result_root)
    if not result_root.exists():
        raise FileNotFoundError(f"result_root not found: {result_root}")

    # 1) 单独统计 results.pt
    summarize_for_one_kind(
        result_root=result_root,
        prefix=args.prefix,
        pt_name="results.pt",
        metrics_csv_name="metrics_results.csv",
        final_csv_name="result_from_results_pt.csv",
    )

    # 2) 单独统计 result_c.pt
    summarize_for_one_kind(
        result_root=result_root,
        prefix=args.prefix,
        pt_name="result_c.pt",
        metrics_csv_name="metrics_result_c.csv",
        final_csv_name="result_from_result_c_pt.csv",
    )


if __name__ == "__main__":
    main()