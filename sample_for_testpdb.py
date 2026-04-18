# -*- coding: utf-8 -*-
"""
mtgen: batch sampling on test CSV (single-file, Python3.8)
- CSV: uses pocket_pdb first
- auto pocket center/bbox from pocket_pdb
- output: <outroot>/{DUD-E}/{entry_id}
- Length control:
    For each row, read reference ligand (ref_ligand / actives_sdf_gz / actives_mol2_gz)
    compute ref_heavy, then set:
      min_heavy = ref_heavy - delta
      max_heavy = ref_heavy + delta
    where delta = round(ref_heavy * len_ratio), capped to [2, 10]
    Generated molecules outside [min_heavy, max_heavy] are PURE DROPPED (no failed, no count).

【按你的要求的改动】
1) 只跑 DUD-E：仅处理 entry_id 非空的行
2) 不再生成 samples_数字.pt
3) 不生成多余的：只保留 samples_init.pt 与 samples_all.pt
4) --csv 不再必填：允许直接 python sample_for_testpdb.py
"""

import os
import csv
import shutil
import argparse
import warnings
import gzip
import tempfile

import numpy as np
import torch
from easydict import EasyDict
from tqdm.auto import tqdm
from rdkit import Chem

from Bio import BiopythonWarning
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Selection import unfold_entities

from utils.protein_ligand import PDBProtein
from utils.misc import seed_all, get_logger, load_config
from utils.transforms import (
    Compose,
    RefineData,
    LigandCountNeighbors,
    FeaturizeProteinAtom,
    FeaturizeLigandAtom,
    LigandMaskAll,
)
from utils.data import ProteinLigandData
from utils.reconstruct import reconstruct_from_generated_with_edges, MolReconsError
from models.maskfill import MaskFillModelVN

from sample import *  # noqa


# ========= 你原来“默认 csv(p2m)”的位置：改这里即可 =========
DEFAULT_CSV = "/mnt/inspurfs/home/lh2411041009/work/test_fixed.csv"


def _is_dude_row(row):
    """只跑 DUD-E：entry_id 非空且非 nan 才算"""
    v = str(row.get("entry_id", "")).strip()
    return (v != "") and (v.lower() != "nan")


def pick_pdb_path_from_row(row):
    """
    Priority:
      1) pocket_pdb
      2) protein_pdb
      3) complex_pdb
      4) others
    """
    for k in ["pocket_pdb", "protein_pdb", "complex_pdb", "pdb_path", "pocket_path", "pocket", "pdb"]:
        if k in row and str(row[k]).strip() != "":
            return str(row[k]).strip()
    return None


def pick_ref_ligand_path_from_row(row):
    """
    Priority:
      1) ref_ligand (ASB-E 通常有 .mol2)
      2) actives_sdf_gz (DUD-E 常见)
      3) actives_mol2_gz
    """
    for k in ["ref_ligand", "actives_sdf_gz", "actives_mol2_gz"]:
        if k in row and row[k] is not None:
            v = str(row[k]).strip()
            if v != "" and v.lower() != "nan":
                return v
    return None


def _read_first_mol_from_sdf(path):
    suppl = Chem.SDMolSupplier(path, removeHs=True)
    for m in suppl:
        if m is not None:
            return m
    return None


def _read_first_mol_from_mol2(path):
    try:
        m = Chem.MolFromMol2File(path, removeHs=True, sanitize=True)
        return m
    except Exception:
        return None


def _strip_gz_to_temp(gz_path, suffix_hint=""):
    fd, tmp_path = tempfile.mkstemp(suffix=suffix_hint if suffix_hint else "")
    os.close(fd)
    with gzip.open(gz_path, "rb") as fin, open(tmp_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    return tmp_path


def get_ref_heavy_atoms(lig_path, logger=None):
    """
    Read reference ligand and return heavy atom count.
    Supports: .mol2 / .sdf / .sdf.gz / .mol2.gz
    If cannot read, return None.
    """
    if lig_path is None:
        return None
    if not os.path.exists(lig_path):
        if logger:
            logger.warning("ref ligand path not exists: %s" % lig_path)
        return None

    p = lig_path.lower()
    tmp = None
    try:
        if p.endswith(".gz"):
            inner = p[:-3]
            suffix = ".sdf" if inner.endswith(".sdf") else (".mol2" if inner.endswith(".mol2") else "")
            tmp = _strip_gz_to_temp(lig_path, suffix_hint=suffix)
            p2 = tmp.lower()
            if p2.endswith(".sdf"):
                m = _read_first_mol_from_sdf(tmp)
            elif p2.endswith(".mol2"):
                m = _read_first_mol_from_mol2(tmp)
            else:
                m = _read_first_mol_from_sdf(tmp)
                if m is None:
                    m = _read_first_mol_from_mol2(tmp)
        else:
            if p.endswith(".sdf"):
                m = _read_first_mol_from_sdf(lig_path)
            elif p.endswith(".mol2"):
                m = _read_first_mol_from_mol2(lig_path)
            else:
                m = _read_first_mol_from_sdf(lig_path)
                if m is None:
                    m = _read_first_mol_from_mol2(lig_path)

        if m is None:
            if logger:
                logger.warning("failed to parse ref ligand: %s" % lig_path)
            return None
        return int(m.GetNumHeavyAtoms())
    finally:
        if tmp is not None:
            try:
                os.remove(tmp)
            except Exception:
                pass


def pdb_all_atoms_to_data_and_box(pdb_path, margin=2.0):
    """
    修复：RDKit PeriodicTable 报错 Element 'X' not found
    原因：Biopython 解析出的 atom.element 可能是 'X' 或空（未知元素）
    处理：尝试从 atom.element/atom.name 猜元素；猜不到或查不到周期表就跳过该原子
    """
    warnings.simplefilter("ignore", BiopythonWarning)
    ptable = Chem.GetPeriodicTable()
    parser = PDBParser(QUIET=True)
    model = parser.get_structure(None, pdb_path)[0]

    def _guess_element_symbol(atom):
        # 1) 优先用 atom.element
        e = (getattr(atom, "element", "") or "").strip()
        if e:
            e2 = e.capitalize()
            if e2.upper() != "X":
                return e2

        # 2) 用 atom name 猜
        name = (atom.get_name() or "").strip()
        if not name:
            return None

        letters = "".join([c for c in name if c.isalpha()])
        if not letters:
            return None
        letters = letters.upper()

        two = letters[:2]
        one = letters[:1]

        common_two = {
            "CL": "Cl", "BR": "Br", "NA": "Na", "MG": "Mg", "ZN": "Zn", "FE": "Fe",
            "CA": "Ca", "MN": "Mn", "CU": "Cu", "CO": "Co", "NI": "Ni", "SE": "Se",
            "CD": "Cd", "HG": "Hg", "AL": "Al", "SI": "Si", "AS": "As", "SR": "Sr",
            "CS": "Cs", "BA": "Ba", "LI": "Li", "PB": "Pb", "AG": "Ag", "AU": "Au",
            "PT": "Pt", "SN": "Sn", "SB": "Sb", "BI": "Bi", "KR": "Kr", "XE": "Xe",
            "IR": "Ir", "OS": "Os",
        }
        if two in common_two:
            return common_two[two]

        if one in {"C", "N", "O", "S", "P", "F", "I", "B", "K"}:
            return one

        return None

    coords = []
    elements = []
    is_backbone = []
    atom_to_aa_type = []

    for atom in unfold_entities(model, "A"):
        res = atom.get_parent()
        resname = res.get_resname()
        if resname == "MSE":
            resname = "MET"
        if resname not in PDBProtein.AA_NAME_NUMBER:
            continue

        element_symb = _guess_element_symbol(atom)
        if element_symb is None:
            continue
        if element_symb.upper() == "H":
            continue

        # 安全查周期表：查不到就跳过（避免 Element 'X' not found）
        try:
            atomic_num = ptable.GetAtomicNumber(element_symb)
        except Exception:
            continue
        if atomic_num <= 0:
            continue

        x, y, z = atom.get_coord()
        coords.append([x, y, z])
        elements.append(atomic_num)
        is_backbone.append(atom.get_name() in ["N", "CA", "C", "O"])
        atom_to_aa_type.append(PDBProtein.AA_NAME_NUMBER[resname])

    if len(coords) == 0:
        raise ValueError("No valid protein atoms parsed from pocket PDB: %s" % pdb_path)

    coords = torch.tensor(coords, dtype=torch.float32)
    center = coords.mean(dim=0)
    max_dev = (coords - center).abs().max().item()
    bbox_size = float(2.0 * max_dev + 2.0 * margin)

    protein_dict = EasyDict(
        {
            "element": torch.tensor(elements, dtype=torch.long),
            "pos": coords,
            "is_backbone": torch.tensor(is_backbone, dtype=torch.bool),
            "atom_to_aa_type": torch.tensor(atom_to_aa_type, dtype=torch.long),
        }
    )

    data = ProteinLigandData.from_protein_ligand_dicts(
        protein_dict=protein_dict,
        ligand_dict={
            "element": torch.empty([0], dtype=torch.long),
            "pos": torch.empty([0, 3], dtype=torch.float),
            "atom_feature": torch.empty([0, 8], dtype=torch.float),
            "bond_index": torch.empty([2, 0], dtype=torch.long),
            "bond_type": torch.empty([0], dtype=torch.long),
        },
    )
    return data, center.tolist(), bbox_size


def _safe_copy(src, dst_dir, logger=None):
    try:
        if src and os.path.exists(src):
            shutil.copyfile(src, os.path.join(dst_dir, os.path.basename(src)))
    except Exception as e:
        if logger is not None:
            logger.warning("copy failed: %s -> %s, err=%s" % (src, dst_dir, e))


def infer_num_classes_from_ckpt(ckpt):
    try:
        if "config" in ckpt and hasattr(ckpt["config"], "model") and hasattr(ckpt["config"].model, "num_classes"):
            nc = int(ckpt["config"].model.num_classes)
            if nc > 0:
                return nc
    except Exception:
        pass

    state = ckpt.get("model", None)
    if state is None:
        return None

    key = "field.classifier.1.lin_scalar.weight"
    if key in state:
        return int(state[key].shape[0])

    for k, v in state.items():
        if k.endswith("lin_scalar.weight") and ("field.classifier" in k):
            return int(v.shape[0])

    return None


def run_one_row(row_idx, row, pdb_path, config_path, device, outroot, pocket_margin, default_seed=2024):
    # ===== DUD-E ONLY =====
    if not _is_dude_row(row):
        print("[SKIP] idx=%d not DUD-E (missing entry_id)" % row_idx)
        return

    os.makedirs(outroot, exist_ok=True)
    config = load_config(config_path)

    entry_id = str(row.get("entry_id", "")).strip()
    dataset_name = "DUD-E"
    case_name = entry_id
    log_dir = os.path.join(outroot, dataset_name, case_name)
    os.makedirs(log_dir, exist_ok=True)

    done_flag = os.path.join(log_dir, "samples_all.pt")
    if os.path.exists(done_flag):
        print("[SKIP] idx=%d already finished: %s" % (row_idx, log_dir))
        return

    logger = get_logger("sample_test_%d" % row_idx, log_dir)
    logger.info("row_idx=%d" % row_idx)
    logger.info("dataset=%s case=%s" % (dataset_name, case_name))
    logger.info("pdb_path=%s" % pdb_path)
    logger.info("config=%s, device=%s" % (config_path, device))

    seed_all(getattr(config.sample, "seed", default_seed))

    _safe_copy(config_path, log_dir, logger)
    _safe_copy(pdb_path, log_dir, logger)

    # ---------- dynamic min/max by reference ligand ----------
    len_ratio = float(getattr(config.sample, "len_ratio", 0.15))

    ref_path = pick_ref_ligand_path_from_row(row)
    ref_heavy = get_ref_heavy_atoms(ref_path, logger=logger)

    fallback_min = int(getattr(config.sample, "min_heavy", 0))
    fallback_max = int(getattr(config.sample, "max_heavy", 10 ** 9))

    if ref_heavy is not None and ref_heavy > 0:
        delta = int(round(ref_heavy * len_ratio))
        delta = max(2, min(delta, 10))

        min_heavy = max(0, ref_heavy - delta)
        max_heavy = ref_heavy + delta
        logger.info("ref_ligand=%s" % str(ref_path))
        logger.info(
            "ref_heavy=%d => dynamic_range=[%d,%d] (ratio=%.3f, delta=%d)"
            % (ref_heavy, min_heavy, max_heavy, len_ratio, delta)
        )
    else:
        min_heavy, max_heavy = fallback_min, fallback_max
        logger.info("ref_ligand unavailable => fallback_range=[%d,%d]" % (min_heavy, max_heavy))

    protein_featurizer = FeaturizeProteinAtom()
    ligand_featurizer = FeaturizeLigandAtom()
    masking = LigandMaskAll()
    transform = Compose(
        [
            RefineData(),
            LigandCountNeighbors(),
            protein_featurizer,
            ligand_featurizer,
            masking,
        ]
    )

    logger.info("Loading model...")
    ckpt = torch.load(config.model.checkpoint, map_location=device)

    atom_composer = AtomComposer(
        protein_featurizer.feature_dim,
        ligand_featurizer.feature_dim,
        ckpt["config"].model.encoder.knn,
    )

    num_classes = infer_num_classes_from_ckpt(ckpt)
    if num_classes is None or int(num_classes) <= 0:
        raise RuntimeError("Cannot infer num_classes from checkpoint.")
    num_classes = int(num_classes)
    logger.info("Inferred num_classes=%d" % num_classes)

    model = MaskFillModelVN(
        ckpt["config"].model,
        num_classes=num_classes,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        num_bond_types=3,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    # ===== 只保留 init/all：如果 init 已存在就复用，否则重新 init 并保存 init =====
    init_pt = os.path.join(log_dir, "samples_init.pt")
    if os.path.exists(init_pt):
        logger.info("[RESUME] loading init pool from %s" % init_pt)
        pool = torch.load(init_pt, map_location="cpu")
    else:
        logger.info("Init from pocket_pdb (auto center/bbox)...")
        data, center, bbox_size = pdb_all_atoms_to_data_and_box(pdb_path, margin=pocket_margin)
        logger.info("auto_center=%s, auto_bbox_size=%.2f" % (center, bbox_size))

        data = transform(data)
        data = transform_data(data, atom_composer)

        pool = EasyDict(
            {
                "queue": [],
                "failed": [],
                "finished": [],
                "duplicate": [],
                "smiles": set(),
            }
        )

        init_list = get_init(
            data.to(device),
            model=model,
            transform=atom_composer,
            threshold=config.sample.threshold,
        )
        if not init_list:
            logger.error("[FAIL] get_init returned empty.")
            torch.save(pool, done_flag)
            return

        pool.queue = init_list[: config.sample.beam_size]
        torch.save(pool, init_pt)  # 只保存 init

    logger.info("Start sampling, finished=%d" % (len(pool.finished)))

    try:
        steps = 0
        while len(pool.finished) < config.sample.num_samples:
            steps += 1
            if steps > config.sample.max_steps:
                logger.warning("Reach max_steps, stop.")
                break

            queue_tmp = []
            queue_weight = []

            for data in tqdm(pool.queue, desc="row=%d step=%d" % (row_idx, steps)):
                data_next_list = get_next(
                    data.to(device),
                    model=model,
                    transform=atom_composer,
                    threshold=config.sample.threshold,
                )

                nexts = []
                for data_next in data_next_list:
                    if data_next.status == STATUS_FINISHED:
                        try:
                            rdmol = reconstruct_from_generated_with_edges(data_next)
                            mol = Chem.MolFromSmiles(Chem.MolToSmiles(rdmol))
                            if mol is None:
                                pool.failed.append(data_next)
                                continue

                            smiles = Chem.MolToSmiles(mol)
                            n_heavy = mol.GetNumHeavyAtoms()

                            # 严格丢弃长度不符合范围的（不算failed，也不计数）
                            if n_heavy < min_heavy or n_heavy > max_heavy:
                                continue

                            data_next.rdmol = rdmol
                            data_next.smiles = smiles

                            if smiles in pool.smiles:
                                pool.duplicate.append(data_next)
                            elif "." in smiles:
                                pool.failed.append(data_next)
                            else:
                                pool.finished.append(data_next)
                                pool.smiles.add(smiles)

                        except MolReconsError:
                            pool.failed.append(data_next)

                    elif data_next.status == STATUS_RUNNING:
                        nexts.append(data_next)
                    else:
                        pool.failed.append(data_next)

                queue_tmp += nexts
                if len(nexts) > 0:
                    queue_weight += [1.0 / len(nexts)] * len(nexts)

            if len(queue_tmp) == 0:
                logger.warning("queue_tmp empty -> stop.")
                break

            prob = logp_to_rank_prob(
                np.array([p.average_logp[2:] for p in queue_tmp], dtype=object),
                queue_weight,
            )
            n_tmp = len(queue_tmp)
            next_idx = np.random.choice(
                np.arange(n_tmp),
                p=prob,
                size=min(config.sample.beam_size, n_tmp),
                replace=False,
            )
            pool.queue = [queue_tmp[i] for i in next_idx]

            logger.info(
                "[Pool] Queue %d | Finished %d | Failed %d"
                % (len(pool.queue), len(pool.finished), len(pool.failed))
            )

            # ★ 按你要求：不保存任何 samples_数字.pt，也不保存 latest
            # 中间不落盘

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt: no mid-step save (by design). Re-run will reuse samples_init.pt if exists.")

    # 输出 SDF / SMILES
    sdf_dir = os.path.join(log_dir, "SDF")
    os.makedirs(sdf_dir, exist_ok=True)

    with open(os.path.join(log_dir, "SMILES.txt"), "w") as f:
        for i, d in enumerate(pool.finished):
            if hasattr(d, "smiles"):
                f.write(d.smiles + "\n")
            if hasattr(d, "rdmol"):
                Chem.MolToMolFile(d.rdmol, os.path.join(sdf_dir, "%d.sdf" % i))

    # 只保存 all
    torch.save(pool, done_flag)
    logger.info("[DONE] row_idx=%d saved to %s" % (row_idx, log_dir))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=DEFAULT_CSV)
    ap.add_argument("--config", type=str, default="./configs/sample_for_pdb.yaml")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument(
        "--outroot",
        type=str,
        default="/mnt/inspurfs/home/lh2411041009/work/mtgen/mtgen_testoutputs",
    )
    ap.add_argument("--only_idx", type=int, default=-1)
    ap.add_argument("--pocket_margin", type=float, default=2.0)
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV not found: {args.csv} (请把 DEFAULT_CSV 改成你 p2m 原来的默认 csv 路径)")

    with open(args.csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if args.only_idx >= 0:
        r = rows[args.only_idx]
        if not _is_dude_row(r):
            print("[SKIP] only_idx=%d not DUD-E (missing entry_id)" % args.only_idx)
            return

        pdb_path = pick_pdb_path_from_row(r)
        if pdb_path is None:
            raise ValueError("Row %d: no pocket_pdb/protein_pdb/complex_pdb" % args.only_idx)
        if not os.path.exists(pdb_path):
            raise FileNotFoundError("Row %d: pdb not found: %s" % (args.only_idx, pdb_path))

        run_one_row(args.only_idx, r, pdb_path, args.config, args.device, args.outroot, args.pocket_margin)
        return

    # batch: 只跑 DUD-E
    for i, r in enumerate(rows):
        if not _is_dude_row(r):
            continue

        pdb_path = pick_pdb_path_from_row(r)
        if pdb_path is None:
            print("[SKIP] row %d: no pdb path columns found" % i)
            continue
        if not os.path.exists(pdb_path):
            print("[SKIP] row %d: pdb not found: %s" % (i, pdb_path))
            continue
        try:
            run_one_row(i, r, pdb_path, args.config, args.device, args.outroot, args.pocket_margin)
        except Exception as e:
            print("[FAIL] row %d %s: %r" % (i, pdb_path, e))


if __name__ == "__main__":
    main()