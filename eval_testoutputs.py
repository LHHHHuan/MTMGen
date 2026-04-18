#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
import math
import shutil
import tempfile
import subprocess
import gzip
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors
from rdkit.Chem.QED import qed
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


# =============================
# CLI
# =============================
parser = argparse.ArgumentParser()
parser.add_argument("--resume", action="store_true", help="Skip cases that already have metrics.csv")
parser.add_argument("--overwrite", action="store_true", help="Force recompute metrics/logs")
parser.add_argument(
    "--dataset",
    type=str,
    default="ASB-E,DUD-E",
    help='Which dataset(s) to run, comma-separated, e.g. "DUD-E" or "ASB-E,DUD-E"',
)
parser.add_argument("--csv", type=str, required=True, help="test_fixed.csv path")
parser.add_argument("--root", type=str, required=True, help="mtgen_testoutputs root")
parser.add_argument("--out_csv", type=str, default="", help="summary csv output (default: <root>/result_mtgen_test.csv)")
parser.add_argument("--qvina", type=str, default="qvina2.1", help="qvina2.1 binary name or full path")
parser.add_argument("--exhaustiveness", type=int, default=8)
parser.add_argument("--seed", type=int, default=2025)
parser.add_argument("--expected", type=int, default=10, help="How many SDFs to evaluate per case (top-N)")
parser.add_argument("--timeout", type=int, default=900, help="Docking timeout per ligand (sec)")
args = parser.parse_args()

RESUME = args.resume
OVERWRITE = args.overwrite
RUN_DATASETS = [d.strip() for d in args.dataset.split(",") if d.strip()]

TEST_CSV = Path(args.csv).resolve()
ROOT = Path(args.root).resolve()
RESULT_CSV = Path(args.out_csv).resolve() if args.out_csv else (ROOT / "result_mtgen_test.csv")

QVINA_BIN = args.qvina
EXHAUSTIVENESS = int(args.exhaustiveness)
SEED = int(args.seed)
EXPECTED_N = int(args.expected)
TIMEOUT = int(args.timeout)

# ✅ generative docking box 参数
BOX_PADDING = 6.0
BOX_SCALE = 1.2
BOX_MIN_SIZE = 20.0


def p(msg: str):
    print(msg, flush=True)


# =============================
# Logging + subprocess
# =============================
def run_cmd(cmd: List[str], log_fp: Path, timeout: Optional[int] = None) -> Tuple[int, str, str]:
    log_fp.parent.mkdir(parents=True, exist_ok=True)
    with open(log_fp, "a", encoding="utf-8") as f:
        f.write("\n[CMD] " + " ".join(cmd) + "\n")

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout
    )

    with open(log_fp, "a", encoding="utf-8") as f:
        if proc.stdout:
            f.write("[STDOUT]\n" + proc.stdout + "\n")
        if proc.stderr:
            f.write("[STDERR]\n" + proc.stderr + "\n")
        f.write(f"[RET] {proc.returncode}\n")

    return proc.returncode, proc.stdout, proc.stderr


def file_ok(path: Path, min_bytes: int = 50) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size >= min_bytes


# =============================
# RDKit load mol (mol2/sdf/pdb)
# =============================
def load_mol_any(path: Path) -> Optional[Chem.Mol]:
    suf = path.suffix.lower()
    try:
        if suf == ".mol2":
            mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=False)
        elif suf in [".sdf", ".sd"]:
            suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
            mol = None
            for m in suppl:
                if m is not None:
                    mol = m
                    break
        elif suf == ".pdb":
            mol = Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=False)
        else:
            return None

        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
        return mol
    except Exception:
        return None


def ungzip_to_tmp(gz_path: Path, suffix: str) -> Path:
    td = Path(tempfile.mkdtemp(prefix="ref_gz_"))
    out = td / f"ref{suffix}"
    with gzip.open(str(gz_path), "rb") as fin, open(out, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    return out


def pick_ref_ligand(row: pd.Series) -> Optional[Path]:
    """
    Prefer ref_ligand, else actives_sdf_gz / actives_mol2_gz (DUD-E).
    Returns an on-disk path (if gz, will be decompressed to temp path later).
    """
    for k in ["ref_ligand", "actives_sdf_gz", "actives_mol2_gz"]:
        v = row.get(k, None)
        if v is None:
            continue
        s = str(v).strip()
        if s and s.lower() != "nan":
            return Path(s)
    return None


# =============================
# Compute docking box from ref ligand
# =============================
def compute_box_from_ref(ref_path: Path, log_fp: Path):
    mol = load_mol_any(ref_path)

    # RDKit 读不到/无构象 -> 用 obabel 转 sdf 再读
    if mol is None or mol.GetNumConformers() == 0:
        with tempfile.TemporaryDirectory() as td:
            tmp_sdf = Path(td) / "tmp_ref.sdf"
            run_cmd(["obabel", str(ref_path), "-O", str(tmp_sdf)], log_fp)
            mol = load_mol_any(tmp_sdf)

    if mol is None or mol.GetNumConformers() == 0:
        with open(log_fp, "a", encoding="utf-8") as f:
            f.write("[WARN] compute_box_from_ref fallback to (0,0,0,20,20,20)\n")
        p(f"[WARN] Cannot compute box from {ref_path}, fallback (0,0,0)")
        return (0.0, 0.0, 0.0, 20.0, 20.0, 20.0)

    conf = mol.GetConformer()
    xs, ys, zs = [], [], []
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        xs.append(float(pos.x))
        ys.append(float(pos.y))
        zs.append(float(pos.z))

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    zmin, zmax = min(zs), max(zs)

    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    cz = (zmin + zmax) / 2.0

    sx = max(BOX_MIN_SIZE, (xmax - xmin + 2 * BOX_PADDING) * BOX_SCALE)
    sy = max(BOX_MIN_SIZE, (ymax - ymin + 2 * BOX_PADDING) * BOX_SCALE)
    sz = max(BOX_MIN_SIZE, (zmax - zmin + 2 * BOX_PADDING) * BOX_SCALE)

    p(f"[BOX] center=({cx:.3f},{cy:.3f},{cz:.3f}) size=({sx:.3f},{sy:.3f},{sz:.3f})")
    with open(log_fp, "a", encoding="utf-8") as f:
        f.write(f"[BOX] center=({cx:.3f},{cy:.3f},{cz:.3f}) size=({sx:.3f},{sy:.3f},{sz:.3f})\n")
        f.write(f"[BOX_RAW] x[{xmin:.3f},{xmax:.3f}] y[{ymin:.3f},{ymax:.3f}] z[{zmin:.3f},{zmax:.3f}]\n")

    return cx, cy, cz, sx, sy, sz


# =============================
# Clean receptor pdbqt (critical!)
# =============================
def clean_receptor_pdbqt(raw_pdbqt: Path, cleaned_pdbqt: Path) -> bool:
    kept = 0
    with open(raw_pdbqt, "r", encoding="utf-8", errors="ignore") as fin, \
         open(cleaned_pdbqt, "w", encoding="utf-8") as fout:
        for line in fin:
            s = line.lstrip()
            if s.startswith("ATOM") or s.startswith("HETATM"):
                fout.write(s)
                kept += 1
    return cleaned_pdbqt.exists() and kept > 0


# =============================
# Docking
# =============================
_aff_re = re.compile(r"^\s*1\s+(-?\d+\.\d+)", re.MULTILINE)

def parse_affinity(text: str) -> float:
    m = _aff_re.search(text or "")
    return float(m.group(1)) if m else float("nan")


def run_qvina(rec_pdbqt: Path, lig_pdbqt: Path, out_pdbqt: Path, box, log_fp: Path):
    cx, cy, cz, sx, sy, sz = box
    cmd = [
        QVINA_BIN,
        "--receptor", str(rec_pdbqt),
        "--ligand", str(lig_pdbqt),
        "--center_x", f"{cx:.3f}",
        "--center_y", f"{cy:.3f}",
        "--center_z", f"{cz:.3f}",
        "--size_x", f"{sx:.3f}",
        "--size_y", f"{sy:.3f}",
        "--size_z", f"{sz:.3f}",
        "--exhaustiveness", str(EXHAUSTIVENESS),
        "--seed", str(SEED),
        "--out", str(out_pdbqt),
    ]
    rc, out, _ = run_cmd(cmd, log_fp, timeout=TIMEOUT)
    aff = parse_affinity(out)

    # ✅ success 定义：能解析到分数且 affinity < 0
    ok = (rc == 0) and out_pdbqt.exists() and (not math.isnan(aff)) and (aff < 0)
    return aff, ok


# =============================
# Properties (safe)
# =============================
def calc_sa(mol: Chem.Mol) -> float:
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    return 1.0 + 0.2 * rb


def lipinski(mol: Chem.Mol) -> int:
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    v = 0
    if mw > 500: v += 1
    if logp > 5: v += 1
    if hbd > 5: v += 1
    if hba > 10: v += 1
    return v


def calc_le(vina: float, mol: Chem.Mol) -> float:
    ha = mol.GetNumHeavyAtoms()
    return -vina / ha if ha > 0 and (not math.isnan(vina)) else float("nan")


def mean_ignore_nan(vals: List[float]) -> float:
    xs = [v for v in vals if v is not None and not math.isnan(v)]
    return float(sum(xs) / len(xs)) if xs else float("nan")


# =============================
# Case name mapping for mtgen layout
# =============================
def get_case_name(dataset: str, row: pd.Series) -> str:
    if dataset == "DUD-E":
        return str(row.get("entry_id", "")).strip()
    # ASB-E
    return str(row.get("pdb_id", "")).strip()


# =============================
# Main
# =============================
def main():
    if not TEST_CSV.exists():
        raise FileNotFoundError(TEST_CSV)
    if not ROOT.exists():
        raise FileNotFoundError(ROOT)

    df = pd.read_csv(TEST_CSV)
    # 有些 csv 可能没有 dataset 列（你们 test_fixed.csv 一般没有 dataset 列），这里做兼容：
    if "dataset" in df.columns:
        df = df[df["dataset"].isin(RUN_DATASETS)].copy()
    else:
        # 如果没有 dataset 列，就默认两类都可能存在：ASB-E 用 pdb_id 前缀判断；DUD-E 用 entry_id 是否存在判断
        # 但你这里已经整理成 ASB-E/DUD-E 两个目录，所以我们直接按目录是否存在来跑
        pass

    all_results: List[Dict] = []

    p("\n===== METHOD mtgen =====")

    for dataset in RUN_DATASETS:
        summaries: List[Dict] = []

        for idx, row in df.iterrows():
            case_name = get_case_name(dataset, row)
            if not case_name or case_name.lower() == "nan":
                continue

            case_dir = ROOT / dataset / case_name
            if not case_dir.exists():
                continue

            sdf_dir = case_dir / "SDF"
            if not sdf_dir.exists():
                continue

            sdfs = sorted(sdf_dir.glob("*.sdf"))
            if not sdfs:
                continue

            metrics_fp = case_dir / "metrics.csv"
            log_fp = case_dir / "run.log.txt"

            if metrics_fp.exists() and RESUME and (not OVERWRITE):
                p(f"[SKIP] {dataset}/{case_name}")
                try:
                    df_case = pd.read_csv(metrics_fp)
                    if "sdf" in df_case.columns and (df_case["sdf"] == "MEAN").any():
                        mean_row = df_case[df_case["sdf"] == "MEAN"].iloc[0].to_dict()
                    else:
                        mean_row = df_case.iloc[-1].to_dict()
                    summaries.append(mean_row)
                except Exception:
                    pass
                continue

            if OVERWRITE and metrics_fp.exists():
                metrics_fp.unlink()
            if OVERWRITE and log_fp.exists():
                log_fp.unlink()

            p(f"[RUN ] {dataset}/{case_name}")

            protein = Path(str(row.get("protein_pdb", ""))).resolve()
            if not protein.exists():
                p("   [FATAL] protein_pdb not found, skip")
                continue

            ref_lig_raw = pick_ref_ligand(row)
            if ref_lig_raw is None or (not Path(ref_lig_raw).exists()):
                p("   [FATAL] ref ligand not found in row (ref_ligand/actives_*), skip")
                continue

            # 处理 gz 参考配体：解压到临时，再用于 box
            ref_lig_path = Path(ref_lig_raw)
            tmp_ref_dir = None
            if ref_lig_path.suffix.lower() == ".gz":
                # guess suffix
                inner = ref_lig_path.name[:-3].lower()
                suffix = ".sdf" if inner.endswith(".sdf") else (".mol2" if inner.endswith(".mol2") else ".sdf")
                tmp_ref = ungzip_to_tmp(ref_lig_path, suffix=suffix)
                tmp_ref_dir = tmp_ref.parent
                ref_for_box = tmp_ref
            else:
                ref_for_box = ref_lig_path

            expected = EXPECTED_N
            sdfs_eval = sdfs[:expected]

            tmpdir = Path(tempfile.mkdtemp(prefix=f"evaltmp_mtgen_{dataset}_{case_name}_"))
            try:
                # 1) receptor pdbqt (raw -> clean)
                rec_raw = tmpdir / "rec.raw.pdbqt"
                rec_pdbqt = tmpdir / "rec.pdbqt"

                rc, _, _ = run_cmd(["obabel", "-ipdb", str(protein), "-opdbqt", "-O", str(rec_raw)], log_fp)
                if rc != 0 or (not file_ok(rec_raw)):
                    p("   [FATAL] receptor obabel failed, see run.log.txt")
                    continue

                if not clean_receptor_pdbqt(rec_raw, rec_pdbqt):
                    p("   [FATAL] receptor cleaning failed, see run.log.txt")
                    continue

                # 2) box
                box = compute_box_from_ref(ref_for_box, log_fp)

                # 3) per-mol docking + properties
                success = 0
                rows_each: List[Dict] = []

                for sdf in sdfs_eval:
                    mol = load_mol_any(sdf)

                    # ligand pdbqt
                    lig_pdbqt = tmpdir / f"{sdf.stem}.pdbqt"
                    rc, _, _ = run_cmd(
                        ["obabel", str(sdf), "-O", str(lig_pdbqt), "--partialcharge", "gasteiger"],
                        log_fp
                    )

                    if rc != 0 or (not file_ok(lig_pdbqt, min_bytes=20)):
                        vina = float("nan")
                        ok = False
                    else:
                        out_pdbqt = tmpdir / f"{sdf.stem}_out.pdbqt"
                        p(f"   docking {sdf.name}")
                        vina, ok = run_qvina(rec_pdbqt, lig_pdbqt, out_pdbqt, box, log_fp)
                        p(f"      vina={vina} success={ok}")

                    if ok:
                        success += 1

                    # --- safe properties ---
                    try:
                        qed_val = float(qed(mol)) if mol is not None else float("nan")
                    except Exception:
                        qed_val = float("nan")

                    try:
                        sa_val = float(calc_sa(mol)) if mol is not None else float("nan")
                    except Exception:
                        sa_val = float("nan")

                    try:
                        logp_val = float(Crippen.MolLogP(mol)) if mol is not None else float("nan")
                    except Exception:
                        logp_val = float("nan")

                    try:
                        lip_val = int(lipinski(mol)) if mol is not None else float("nan")
                    except Exception:
                        lip_val = float("nan")

                    try:
                        le_val = float(calc_le(vina, mol)) if mol is not None else float("nan")
                    except Exception:
                        le_val = float("nan")

                    rows_each.append({
                        "sdf": sdf.name,
                        "vina": vina,
                        "success": int(ok),
                        "QED": qed_val,
                        "SA": sa_val,
                        "LogP": logp_val,
                        "Lipinski": lip_val,
                        "LE": le_val,
                    })

                sr = min(success, expected) / float(expected)

                mean_row = {
                    "sdf": "MEAN",
                    "vina": mean_ignore_nan([r["vina"] for r in rows_each]),
                    "success": success,
                    "SR": sr,
                    "QED": mean_ignore_nan([r["QED"] for r in rows_each]),
                    "SA": mean_ignore_nan([r["SA"] for r in rows_each]),
                    "LogP": mean_ignore_nan([r["LogP"] for r in rows_each]),
                    "Lipinski": mean_ignore_nan([float(r["Lipinski"]) for r in rows_each if r["Lipinski"] is not None]),
                    "LE": mean_ignore_nan([r["LE"] for r in rows_each]),
                    "expected": expected,
                    "evaluated": len(sdfs_eval),
                    "found": len(sdfs),
                    "dataset": dataset,
                    "case": case_name,
                }

                pd.DataFrame(rows_each + [mean_row]).to_csv(metrics_fp, index=False)
                summaries.append(mean_row)

            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
                if tmp_ref_dir is not None:
                    shutil.rmtree(tmp_ref_dir, ignore_errors=True)

        # dataset summary
        if summaries:
            def mkey(k: str) -> float:
                return mean_ignore_nan([float(s.get(k, float("nan"))) for s in summaries])

            all_results.append({
                "method": "mtgen",
                "dataset": dataset,
                "SR": mkey("SR"),
                "vina": mkey("vina"),
                "QED": mkey("QED"),
                "SA": mkey("SA"),
                "LogP": mkey("LogP"),
                "Lipinski": mkey("Lipinski"),
                "LE": mkey("LE"),
                "n_cases": len(summaries),
                "expected_each": EXPECTED_N,
            })

    pd.DataFrame(all_results).to_csv(RESULT_CSV, index=False)
    p(f"\nSaved final results to {RESULT_CSV}")


if __name__ == "__main__":
    main()
