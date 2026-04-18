# -*- coding: utf-8 -*-
"""
batch_pocket_build_mirror_v3.py

功能：
- 镜像创建输出目录结构：E:\Work\data_pocket 与 E:\Work\data_selected 同构
- 在每个 data_selected 子文件夹内，用 PDB(受体)+SDF(tt_min配体) 批量截取口袋（ANY_ATOM ≤ 10Å）
- 将生成的 *_pocket10.pdb 放入 data_pocket 对应子目录
- 仅复制使用的 *_lig_tt_min.sdf[.gz] 到对应子目录
- 不复制 *_rec.pdb
- 如果截取失败，记录在 CSV 文件：E:\Work\data_pocket\batch_pocket_failed.csv
"""

import os, re, io, gzip, shutil, time, csv
from typing import Optional, Tuple, List, Dict, Set

# ============ 路径与参数 ============
INPUT_ROOT   = r"E:\Work\data_selected"
OUTPUT_ROOT  = r"E:\Work\data_pocket"
FAILED_CSV   = os.path.join(OUTPUT_ROOT, "batch_pocket_failed.csv")

POCKET_RADIUS      = 10.0   # Å，ANY_ATOM≤10
POSE_CLUSTER_RMSD  = 1.5    # Å，SDF多构象时的聚类阈值
POSE_CLUSTER_MAX   = 50     # 每个SDF最多纳入构象数
TOPK_REP           = 10     # 聚类后最多保留多少代表构象
ATOM_OUTLIER_Q     = 0.95   # 并集去掉最远5%原子（None关闭）

OVERWRITE_OUTPUT   = True   # 已存在 pocket10 是否覆盖
OVERWRITE_COPIES   = True   # 已存在 lig_tt_min.sdf 是否覆盖
# ===================================

from rdkit import Chem
from Bio.PDB import PDBParser, PDBIO, Select
import numpy as np

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

# ============ 命名解析 ============
REC_PDB_RE = re.compile(r"^([0-9A-Za-z]{4})_([A-Za-z0-9])_rec\.pdb$", re.IGNORECASE)
SDF_MIN_RE = re.compile(
    r"^([0-9A-Za-z]{4})_([A-Za-z0-9])_rec_([0-9A-Za-z]{4})_([A-Za-z0-9]+)_lig_tt_min(?:_(\d+))?\.sdf(\.gz)?$",
    re.IGNORECASE
)

def parse_rec(fn: str):
    m = REC_PDB_RE.match(fn)
    return (m.group(1).lower(), m.group(2)) if m else None

def parse_sdf_min(fn: str):
    m = SDF_MIN_RE.match(fn)
    if not m: return None
    recid, chain, ligid, proto = m.group(1).lower(), m.group(2), m.group(3).lower(), m.group(4).lower()
    return recid, chain, ligid, proto

# ============ SDF 读取与聚类并集 ============
def load_sdf_mols(path: str) -> List[Chem.Mol]:
    try:
        if path.endswith(".gz"):
            with gzip.open(path, "rb") as f:
                data = f.read()
            suppl = Chem.ForwardSDMolSupplier(io.BytesIO(data), sanitize=False, removeHs=False)
        else:
            suppl = Chem.SDMolSupplier(path, sanitize=False, removeHs=False)
        return [m for m in suppl if m is not None and m.GetNumConformers() > 0]
    except Exception:
        return []

def coords_list_from_sdf(path: str) -> List[np.ndarray]:
    mols = load_sdf_mols(path)
    out = []
    for m in mols:
        try:
            conf = m.GetConformer()
            heavy = [i for i, a in enumerate(m.GetAtoms()) if a.GetAtomicNum() > 1]
            if not heavy: continue
            xyz = np.array([[conf.GetAtomPosition(i).x,
                             conf.GetAtomPosition(i).y,
                             conf.GetAtomPosition(i).z] for i in heavy], float)
            if xyz.size: out.append(xyz)
        except Exception:
            continue
    return out

def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(0, keepdims=True)
    Qc = Q - Q.mean(0, keepdims=True)
    C = Pc.T @ Qc
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    R = V @ np.diag([1, 1, d]) @ Wt
    PR = Pc @ R
    return float(np.sqrt(((PR - Qc) ** 2).sum() / P.shape[0]))

def cluster_reps(arrs: List[np.ndarray], thr: float, max_keep: int) -> List[np.ndarray]:
    if not arrs: return []
    arrs = arrs[:max_keep] if max_keep and len(arrs) > max_keep else arrs
    reps = []
    for X in arrs:
        placed = False
        for R in reps:
            if X.shape[0] == R.shape[0] and kabsch_rmsd(X, R) < thr:
                placed = True; break
        if not placed: reps.append(X)
    return reps

def robust_union(arrs: List[np.ndarray]) -> Optional[np.ndarray]:
    if not arrs: return None
    reps = cluster_reps(arrs, POSE_CLUSTER_RMSD, POSE_CLUSTER_MAX)
    if not reps: return None
    if TOPK_REP and len(reps) > TOPK_REP:
        reps = reps[:TOPK_REP]
    X = np.concatenate(reps, axis=0)
    if ATOM_OUTLIER_Q and 0 < ATOM_OUTLIER_Q < 1.0 and X.shape[0] > 10:
        ctr = X.mean(0, keepdims=True)
        dist = np.sqrt(((X - ctr) ** 2).sum(-1))
        thr = np.quantile(dist, ATOM_OUTLIER_Q)
        X = X[dist <= thr]
    return X

# ============ 口袋截取 ============
class PocketSelect(Select):
    def __init__(self, keep_ids: Set[Tuple]):
        self.keep_ids = keep_ids
    def accept_residue(self, residue):
        ch = residue.get_parent().id
        het, resseq, icode = residue.id
        if het.strip():
            return 0
        key = (ch, int(resseq), (icode or '').strip())
        return 1 if key in self.keep_ids else 0

def residue_min_d_any(res, lig_xyz: np.ndarray) -> Optional[float]:
    coords = []
    for atom in res.get_atoms():
        elem = (atom.element or '').upper()
        if elem == 'H': continue
        coords.append(atom.get_coord())
    if not coords: return None
    X = np.array(coords, float)
    d2 = np.sum((X[:, None, :] - lig_xyz[None, :, :]) ** 2, axis=-1)
    return float(np.sqrt(np.min(d2)))

def extract_pocket_any(rec_pdb: str, lig_xyz: np.ndarray, out_pdb: str, radius: float) -> int:
    parser = PDBParser(QUIET=True)
    st = parser.get_structure("rec", rec_pdb)
    model = list(st.get_models())[0]
    keep = set()
    for ch in model:
        for res in ch:
            het, resseq, icode = res.id
            if het.strip(): continue
            dmin = residue_min_d_any(res, lig_xyz)
            if dmin is None or dmin > radius: continue
            keep.add((ch.id, int(resseq), (icode or '').strip()))
    if not keep:
        return 0
    io = PDBIO(); io.set_structure(st)
    io.save(out_pdb, PocketSelect(keep))
    return len(keep)

# ============ 工具函数 ============
def mirror_out_dir(in_dir: str) -> str:
    rel = os.path.relpath(in_dir, INPUT_ROOT)
    out_dir = os.path.normpath(os.path.join(OUTPUT_ROOT, rel))
    ensure_dir(out_dir)
    return out_dir

def copy_if_needed(src: str, dst: str, overwrite: bool):
    if not os.path.isfile(src):
        return False
    if (not overwrite) and os.path.exists(dst):
        return True
    ensure_dir(os.path.dirname(dst))
    shutil.copy2(src, dst)
    return True

# ============ 主流程 ============
def main():
    t0 = time.time()
    ensure_dir(OUTPUT_ROOT)

    # 初始化 CSV
    with open(FAILED_CSV, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["subdir", "key", "reason", "details"])

    ok_cnt = 0
    skip_cnt = 0
    copy_cnt = 0

    for dirpath, _, files in os.walk(INPUT_ROOT):
        rec_map: Dict[Tuple[str, str], str] = {}
        sdf_min_list: List[Tuple[str, Tuple[str, str, str, str]]] = []

        for fn in files:
            full = os.path.join(dirpath, fn)
            r = parse_rec(fn)
            if r:
                rec_map[(r[0], r[1])] = full
                continue
            sm = parse_sdf_min(fn)
            if sm:
                sdf_min_list.append((full, sm))
                continue

        if not rec_map and not sdf_min_list:
            continue

        out_dir = mirror_out_dir(dirpath)
        subdir_name = os.path.relpath(dirpath, INPUT_ROOT)

        for sdf_path, (recid, chain, ligid, proto) in sorted(sdf_min_list):
            rec_pdb = rec_map.get((recid, chain))
            key_tag = f"{recid}_{chain}_rec_{ligid}_{proto}"

            def record_fail(reason, details=""):
                nonlocal skip_cnt
                skip_cnt += 1
                with open(FAILED_CSV, "a", newline="", encoding="utf-8") as fcsv:
                    writer = csv.writer(fcsv)
                    writer.writerow([subdir_name, key_tag, reason, details])

            if not rec_pdb:
                record_fail("NO-REC", dirpath)
                continue

            arrs = coords_list_from_sdf(sdf_path)
            if not arrs:
                record_fail("NO-LIG-XYZ", os.path.basename(sdf_path))
                continue
            union = robust_union(arrs)
            if union is None or union.size == 0:
                record_fail("UNION-EMPTY", os.path.basename(sdf_path))
                continue

            out_pocket = os.path.join(out_dir, f"{key_tag}_lig_pocket10.pdb")
            if (not OVERWRITE_OUTPUT) and os.path.exists(out_pocket):
                ok_cnt += 1
                continue

            try:
                nres = extract_pocket_any(rec_pdb, union, out_pocket, POCKET_RADIUS)
                if nres <= 0:
                    record_fail("EMPTY-POCKET", f"半径内无残基 {os.path.basename(rec_pdb)}")
                    continue
                ok_cnt += 1
            except Exception as e:
                record_fail("EXCEPTION", str(e))
                continue

            # 复制 sdf 文件
            sdf_dst = os.path.join(out_dir, os.path.basename(sdf_path))
            if copy_if_needed(sdf_path, sdf_dst, OVERWRITE_COPIES):
                copy_cnt += 1

    dt = time.time() - t0
    print(f"\n完成：OK={ok_cnt} | FAIL={skip_cnt} | 复制sdf数={copy_cnt} | 用时={dt:.1f}s")
    print(f"输出根目录：{OUTPUT_ROOT}")
    print(f"失败CSV：{FAILED_CSV}")

if __name__ == "__main__":
    main()
