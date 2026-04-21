from __future__ import annotations

import gzip
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


# =========================
# Edit these paths/settings directly
# =========================
SRC_ROOT = Path(r"E:\Work\Datasets\CrossDocked2020_v1.3")
OUT_ROOT = Path(r"E:\Work\data")
# True: remove the existing data directory and rebuild everything from scratch
# False: keep existing results and only add new cases
OVERWRITE_ALL = False


@dataclass
class PairEntry:
    case_name: str
    receptor: str          # e.g. 1m7y_A_rec
    ligand: str            # e.g. 1m7y_ppg_lig
    tt_min_path: Path
    receptor_pdb: Path

    @property
    def receptor_pdbid(self) -> str:
        return self.receptor[:4].lower()

    @property
    def ligand_pdbid(self) -> str:
        return self.ligand[:4].lower()

    @property
    def is_redock(self) -> bool:
        return self.receptor_pdbid == self.ligand_pdbid


def parse_tt_min_name(file_path: Path) -> Optional[tuple[str, str]]:
    """
    Parse a file name like:

      1m7y_A_rec_1m7y_ppg_lig_tt_min.sdf(.gz)

    into:

      receptor = 1m7y_A_rec
      ligand   = 1m7y_ppg_lig
    """
    name = file_path.name

    if name.endswith(".sdf.gz"):
        stem = name[:-7]
    elif name.endswith(".sdf"):
        stem = name[:-4]
    else:
        return None

    if not stem.endswith("_tt_min"):
        return None

    core = stem[:-7]  # remove "_tt_min"
    parts = core.split("_")

    if len(parts) < 6:
        return None
    if parts[2] != "rec" or parts[-1] != "lig":
        return None

    receptor = "_".join(parts[:3])   # 1m7y_A_rec
    ligand = "_".join(parts[3:])     # 1m7y_ppg_lig
    return receptor, ligand


def ensure_dir(path: Path) -> None:
    """
    Create the directory if it does not already exist.
    """
    path.mkdir(parents=True, exist_ok=True)


def copy_file_if_needed(src: Path, dst: Path) -> None:
    """
    Copy a file only if the destination does not already exist.
    """
    if not dst.exists():
        shutil.copy2(src, dst)


def copy_or_decompress_sdf(src: Path, dst: Path) -> None:
    """
    Copy an SDF file to the destination.
    If the source is gzipped, decompress it while copying.
    """
    if dst.exists():
        return

    if src.suffix == ".gz":
        with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    else:
        shutil.copy2(src, dst)


def find_case_entries(case_dir: Path) -> List[PairEntry]:
    """
    Collect all valid tt_min entries inside one case directory.
    """
    entries: List[PairEntry] = []

    for p in case_dir.iterdir():
        if not p.is_file():
            continue

        parsed = parse_tt_min_name(p)
        if parsed is None:
            continue

        receptor, ligand = parsed
        receptor_pdb = case_dir / f"{receptor}.pdb"

        if not receptor_pdb.exists():
            print(f"[WARN] Missing receptor PDB, skipping: {case_dir.name}/{p.name} -> {receptor_pdb.name}")
            continue

        entries.append(
            PairEntry(
                case_name=case_dir.name,
                receptor=receptor,
                ligand=ligand,
                tt_min_path=p,
                receptor_pdb=receptor_pdb,
            )
        )

    return entries


def build_case(case_dir: Path, out_root: Path) -> tuple[int, int]:
    """
    Build the output structure for one case directory.

    Returns:
      (total number of tt_min entries, number of redock main directories)
    """
    entries = find_case_entries(case_dir)
    if not entries:
        print(f"[INFO] No valid tt_min files found in this case, skipping: {case_dir.name}")
        return 0, 0

    redock_entries = [e for e in entries if e.is_redock]
    if not redock_entries:
        print(f"[WARN] No redock entries found in this case, skipping: {case_dir.name}")
        return len(entries), 0

    case_out = out_root / case_dir.name
    ensure_dir(case_out)

    ligand_to_entries: Dict[str, List[PairEntry]] = defaultdict(list)
    for e in entries:
        ligand_to_entries[e.ligand].append(e)

    built_count = 0

    for main_entry in redock_entries:
        sample_dir = case_out / f"{main_entry.receptor}_{main_entry.ligand}"
        redock_dir = sample_dir / "redock"
        crossdock_dir = sample_dir / "crossdock"
        ensure_dir(redock_dir)
        ensure_dir(crossdock_dir)

        # ========= redock =========
        redock_sdf_dst = redock_dir / f"{main_entry.receptor}_{main_entry.ligand}_tt_min.sdf"
        copy_or_decompress_sdf(main_entry.tt_min_path, redock_sdf_dst)

        redock_pdb_dst = redock_dir / f"{main_entry.receptor}.pdb"
        copy_file_if_needed(main_entry.receptor_pdb, redock_pdb_dst)

        # ========= crossdock =========
        for other in ligand_to_entries[main_entry.ligand]:
            if other.receptor == main_entry.receptor:
                continue

            cross_sdf_dst = crossdock_dir / f"{other.receptor}_{other.ligand}_tt_min.sdf"
            copy_or_decompress_sdf(other.tt_min_path, cross_sdf_dst)

            cross_pdb_dst = crossdock_dir / f"{other.receptor}.pdb"
            copy_file_if_needed(other.receptor_pdb, cross_pdb_dst)

        built_count += 1

    print(
        f"[OK] {case_dir.name} | tt_min entries: {len(entries)} | redock main directories: {built_count}"
    )
    return len(entries), built_count


def main() -> None:
    """
    Process all case directories under SRC_ROOT and build the grouped output
    structure under OUT_ROOT.
    """
    if not SRC_ROOT.exists():
        raise FileNotFoundError(f"SRC_ROOT does not exist: {SRC_ROOT}")

    if OUT_ROOT.exists() and OVERWRITE_ALL:
        shutil.rmtree(OUT_ROOT)

    ensure_dir(OUT_ROOT)

    case_dirs = sorted([p for p in SRC_ROOT.iterdir() if p.is_dir()])

    total_cases = 0
    total_entries = 0
    total_redock_dirs = 0

    for idx, case_dir in enumerate(case_dirs, start=1):
        total_cases += 1
        print(f"\n[{idx}/{len(case_dirs)}] Processing {case_dir.name}")
        n_entries, n_redock = build_case(case_dir, OUT_ROOT)
        total_entries += n_entries
        total_redock_dirs += n_redock

    print("\n========== Done ==========")
    print(f"Total number of cases: {total_cases}")
    print(f"Total number of tt_min entries: {total_entries}")
    print(f"Total number of redock main directories: {total_redock_dirs}")
    print(f"Output directory: {OUT_ROOT}")


if __name__ == "__main__":
    main()
