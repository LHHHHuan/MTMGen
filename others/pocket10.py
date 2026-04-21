import os, re, io, gzip, shutil, time, csv
from typing import Optional, Tuple, List, Dict, Set

# ============ Paths and parameters ============
INPUT_ROOT = r"E:\Work\data_selected"
OUTPUT_ROOT = r"E:\Work\data_pocket"
FAILED_CSV = os.path.join(OUTPUT_ROOT, "batch_pocket_failed.csv")

POCKET_RADIUS = 10.0   # Å, ANY_ATOM <= 10
POSE_CLUSTER_RMSD = 1.5   # Å, clustering threshold for multi-conformer SDF files
POSE_CLUSTER_MAX = 50   # Maximum number of conformers included per SDF
TOPK_REP = 10   # Maximum number of representative conformers kept after clustering
ATOM_OUTLIER_Q = 0.95   # Remove the farthest 5% atoms from the union; set None to disable

OVERWRITE_OUTPUT = True   # Whether to overwrite existing pocket10 files
OVERWRITE_COPIES = True   # Whether to overwrite existing lig_tt_min.sdf files
# ===================================

from rdkit import Chem
from Bio.PDB import PDBParser, PDBIO, Select
import numpy as np

def ensure_dir(p: str):
    """Create a directory if it does not already exist."""
    os.makedirs(p, exist_ok=True)

# ============ File name parsing ============
REC_PDB_RE = re.compile(r"^([0-9A-Za-z]{4})_([A-Za-z0-9])_rec\.pdb$", re.IGNORECASE)
SDF_MIN_RE = re.compile(
    r"^([0-9A-Za-z]{4})_([A-Za-z0-9])_rec_([0-9A-Za-z]{4})_([A-Za-z0-9]+)_lig_tt_min(?:_(\d+))?\.sdf(\.gz)?$",
    re.IGNORECASE
)

def parse_rec(fn: str):
    """Parse a receptor PDB filename and return (recid, chain)."""
    m = REC_PDB_RE.match(fn)
    return (m.group(1).lower(), m.group(2)) if m else None

def parse_sdf_min(fn: str):
    """Parse a tt_min ligand filename and return (recid, chain, ligid, proto)."""
    m = SDF_MIN_RE.match(fn)
    if not m:
        return None
    recid, chain, ligid, proto = m.group(1).lower(), m.group(2), m.group(3).lower(), m.group(4).lower()
    return recid, chain, ligid, proto

# ============ SDF loading, clustering, and coordinate union ============
def load_sdf_mols(path: str) -> List[Chem.Mol]:
    """Load valid molecules with conformers from an SDF or gzipped SDF file."""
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
    """Extract heavy-atom coordinates from all valid conformers in an SDF file."""
    mols = load_sdf_mols(path)
    out = []
    for m in mols:
        try:
            conf = m.GetConformer()
            heavy = [i for i, a in enumerate(m.GetAtoms()) if a.GetAtomicNum() > 1]
            if not heavy:
                continue
            xyz = np.array([[conf.GetAtomPosition(i).x,
                             conf.GetAtomPosition(i).y,
                             conf.GetAtomPosition(i).z] for i in heavy], float)
            if xyz.size:
                out.append(xyz)
        except Exception:
            continue
    return out

def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute RMSD between two coordinate sets using Kabsch alignment."""
    Pc = P - P.mean(0, keepdims=True)
    Qc = Q - Q.mean(0, keepdims=True)
    C = Pc.T @ Qc
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    R = V @ np.diag([1, 1, d]) @ Wt
    PR = Pc @ R
    return float(np.sqrt(((PR - Qc) ** 2).sum() / P.shape[0]))

def cluster_reps(arrs: List[np.ndarray], thr: float, max_keep: int) -> List[np.ndarray]:
    """Cluster conformers by RMSD and keep representative coordinate sets."""
    if not arrs:
        return []
    arrs = arrs[:max_keep] if max_keep and len(arrs) > max_keep else arrs
    reps = []
    for X in arrs:
        placed = False
        for R in reps:
            if X.shape[0] == R.shape[0] and kabsch_rmsd(X, R) < thr:
                placed = True
                break
        if not placed:
            reps.append(X)
    return reps

def robust_union(arrs: List[np.ndarray]) -> Optional[np.ndarray]:
    """Build a robust union of clustered coordinates and optionally remove far outliers."""
    if not arrs:
        return None
    reps = cluster_reps(arrs, POSE_CLUSTER_RMSD, POSE_CLUSTER_MAX)
    if not reps:
        return None
    if TOPK_REP and len(reps) > TOPK_REP:
        reps = reps[:TOPK_REP]
    X = np.concatenate(reps, axis=0)
    if ATOM_OUTLIER_Q and 0 < ATOM_OUTLIER_Q < 1.0 and X.shape[0] > 10:
        ctr = X.mean(0, keepdims=True)
        dist = np.sqrt(((X - ctr) ** 2).sum(-1))
        thr = np.quantile(dist, ATOM_OUTLIER_Q)
        X = X[dist <= thr]
    return X

# ============ Pocket extraction ============
class PocketSelect(Select):
    """Biopython selector that keeps only residues listed in keep_ids."""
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
    """Compute the minimum heavy-atom distance between one residue and ligand coordinates."""
    coords = []
    for atom in res.get_atoms():
        elem = (atom.element or '').upper()
        if elem == 'H':
            continue
        coords.append(atom.get_coord())
    if not coords:
        return None
    X = np.array(coords, float)
    d2 = np.sum((X[:, None, :] - lig_xyz[None, :, :]) ** 2, axis=-1)
    return float(np.sqrt(np.min(d2)))

def extract_pocket_any(rec_pdb: str, lig_xyz: np.ndarray, out_pdb: str, radius: float) -> int:
    """Extract receptor residues whose minimum heavy-atom distance to the ligand is within the given radius."""
    parser = PDBParser(QUIET=True)
    st = parser.get_structure("rec", rec_pdb)
    model = list(st.get_models())[0]
    keep = set()
    for ch in model:
        for res in ch:
            het, resseq, icode = res.id
            if het.strip():
                continue
            dmin = residue_min_d_any(res, lig_xyz)
            if dmin is None or dmin > radius:
                continue
            keep.add((ch.id, int(resseq), (icode or '').strip()))
    if not keep:
        return 0
    io = PDBIO()
    io.set_structure(st)
    io.save(out_pdb, PocketSelect(keep))
    return len(keep)

# ============ Utility functions ============
def mirror_out_dir(in_dir: str) -> str:
    """Create the mirrored output directory corresponding to an input subdirectory."""
    rel = os.path.relpath(in_dir, INPUT_ROOT)
    out_dir = os.path.normpath(os.path.join(OUTPUT_ROOT, rel))
    ensure_dir(out_dir)
    return out_dir

def copy_if_needed(src: str, dst: str, overwrite: bool):
    """Copy a file if it exists and if overwriting rules allow it."""
    if not os.path.isfile(src):
        return False
    if (not overwrite) and os.path.exists(dst):
        return True
    ensure_dir(os.path.dirname(dst))
    shutil.copy2(src, dst)
    return True

# ============ Main workflow ============
def main():
    """Walk through the input tree, extract ligand-centered pocket10 files, and record failures."""
    t0 = time.time()
    ensure_dir(OUTPUT_ROOT)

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
                    record_fail("EMPTY-POCKET", f"No residues found within the radius: {os.path.basename(rec_pdb)}")
                    continue
                ok_cnt += 1
            except Exception as e:
                record_fail("EXCEPTION", str(e))
                continue

            sdf_dst = os.path.join(out_dir, os.path.basename(sdf_path))
            if copy_if_needed(sdf_path, sdf_dst, OVERWRITE_COPIES):
                copy_cnt += 1

    dt = time.time() - t0
    print(f"\nDone: OK={ok_cnt} | FAIL={skip_cnt} | Copied SDF files={copy_cnt} | Time={dt:.1f}s")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Failure CSV: {FAILED_CSV}")

if __name__ == "__main__":
    main()
