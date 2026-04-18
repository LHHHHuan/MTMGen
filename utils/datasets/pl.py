import os
import csv
import pickle
import lmdb
import random
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm
from collections import defaultdict

from ..protein_ligand import PDBProtein, parse_sdf_file
from ..data import ProteinLigandData, torchify_dict


# =======================
# LMDB settings
# =======================
MAP_SIZE_GB = 50
MAP_SIZE = MAP_SIZE_GB * (1024**3)

# 每多少条提交一次，避免超大事务导致 MDB_BAD_TXN
COMMIT_EVERY = 2000


def _infer_source(pocket_path: str, ligand_path: str):
    p = pocket_path.replace("\\", "/")
    l = ligand_path.replace("\\", "/")
    if "/redock/" in p or "/redock/" in l:
        return "redock"
    if "/crossdock/" in p or "/crossdock/" in l:
        return "crossdock"
    return None


class PocketLigandPairDataset(Dataset):
    """
    保持 Pocket2Mol 原始行为：__getitem__ 返回单个 ProteinLigandData
    额外：为每条样本附加 group_id_int / is_crossdock / has_pair / ref_redock_idx
    并在 dataset 内部建立 group 索引，供训练时“按需额外取其他样本”。
    """
    def __init__(self, raw_path, transform=None, csv_file=None, max_crossdock_per_call=3):
        super().__init__()
        self.raw_path = raw_path.rstrip("/")
        self.csv_file = csv_file
        self.max_crossdock_per_call = int(max_crossdock_per_call)

        self.processed_path = os.path.join(
            os.path.dirname(self.raw_path),
            os.path.basename(self.raw_path) + '_processed.lmdb'
        )
        self.name2id_path = os.path.join(
            os.path.dirname(self.raw_path),
            os.path.basename(self.raw_path) + '_name2id.pt'
        )
        self.transform = transform
        self.db = None

        # 1) 构建 LMDB（一次性）
        if not (os.path.exists(self.processed_path) and os.path.exists(self.name2id_path)):
            self._process()

        # 2) 构建 name2id（每次初始化都重建，保证和 LMDB 一致）
        self._precompute_name2id()
        self.name2id = torch.load(self.name2id_path)

        # 3) 构建 group 索引（从 CSV 的 group_id + 路径 redock/crossdock 推断）
        self._build_group_index()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['db'] = None
        return state

    def _connect_db(self):
        if self.db is None:
            self.db = lmdb.open(
                self.processed_path,
                map_size=MAP_SIZE,
                create=False,
                subdir=True,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
            with self.db.begin() as txn:
                self.keys = list(txn.cursor().iternext(values=False))

    def _process(self):
        """
        从 CSV 写入 LMDB：
        - 带 tqdm 进度条
        - 分块 commit，避免 MDB_BAD_TXN
        - LMDB 硬错误直接终止（不要当作 skip）
        """
        assert self.csv_file and os.path.exists(self.csv_file), "过滤后的 CSV 未找到"

        # 统计总行数（给 tqdm 用；两遍扫 CSV）
        with open(self.csv_file, "r") as f:
            total = sum(1 for _ in f) - 1  # header

        db = lmdb.open(
            self.processed_path,
            map_size=MAP_SIZE,
            create=True,
            readonly=False,
            subdir=True,
            lock=True,   # 写库建议 lock=True（默认），更安全
        )

        written = 0
        skipped = 0

        txn = db.begin(write=True, buffers=True)
        try:
            with open(self.csv_file, "r") as f:
                reader = csv.DictReader(f)
                pbar = tqdm(reader, total=total, desc=f"[PL] Writing LMDB (map_size={MAP_SIZE_GB}GB)")

                for i, row in enumerate(pbar):
                    pocket_fn = row["pocket_path"].replace("\\", "/")
                    ligand_fn = row["ligand_path"].replace("\\", "/")

                    try:
                        pocket_dict = PDBProtein(os.path.join(self.raw_path, pocket_fn)).to_dict_atom()
                        ligand_dict = parse_sdf_file(os.path.join(self.raw_path, ligand_fn))
                        data = ProteinLigandData.from_protein_ligand_dicts(
                            protein_dict=torchify_dict(pocket_dict),
                            ligand_dict=torchify_dict(ligand_dict)
                        )
                        data.protein_filename = pocket_fn
                        data.ligand_filename = ligand_fn

                        # 注意：key 用 CSV 行号 i，保证稳定
                        txn.put(str(i).encode(), pickle.dumps(data))
                        written += 1

                    except (lmdb.MapFullError, lmdb.BadTxnError, lmdb.Error) as e:
                        # 这是 LMDB 写入层面的硬错误：继续写也没意义
                        try:
                            txn.abort()
                        except Exception:
                            pass
                        raise RuntimeError(
                            f"[PL] LMDB write failed: {e}\n"
                            f"Likely reasons: map_size too small ({MAP_SIZE_GB}GB), disk/IO issue, or txn invalid.\n"
                            f"建议：增大 MAP_SIZE_GB 后删除半成品 LMDB 重新构建。"
                        ) from e

                    except Exception as e:
                        skipped += 1
                        # 避免刷屏：只打印前5个 + 每200个打印一次
                        if skipped <= 5 or skipped % 200 == 0:
                            print(f"[PL] Skipping {ligand_fn}: {e}")

                    # 分块提交
                    if (i + 1) % COMMIT_EVERY == 0:
                        txn.commit()
                        txn = db.begin(write=True, buffers=True)

                    pbar.set_postfix(written=written, skipped=skipped)

            txn.commit()

        finally:
            try:
                db.close()
            except Exception:
                pass

        print(f"[PL] LMDB build finished. total_rows={total} written={written} skipped={skipped}")

    def _precompute_name2id(self):
        self._connect_db()
        name2id = {}
        skipped_bad = skipped_empty = 0

        with self.db.begin() as txn:
            for idx, key in enumerate(tqdm(self.keys, "Indexing")):
                raw = txn.get(key)
                if raw is None:
                    skipped_bad += 1
                    continue
                try:
                    data = pickle.loads(raw)
                except Exception:
                    skipped_bad += 1
                    continue

                # 仅检查配体原子数 > 0
                num_atoms = 0
                if hasattr(data, 'ligand_pos') and data.ligand_pos is not None:
                    try:
                        num_atoms = int(data.ligand_pos.size(0))
                    except Exception:
                        num_atoms = 0
                elif hasattr(data, 'ligand_element') and data.ligand_element is not None:
                    try:
                        num_atoms = int(data.ligand_element.size(0))
                    except Exception:
                        try:
                            num_atoms = len(data.ligand_element)
                        except Exception:
                            num_atoms = 0

                if num_atoms <= 0:
                    skipped_empty += 1
                    continue

                name = (data.protein_filename, data.ligand_filename)
                name2id[name] = idx

        torch.save(name2id, self.name2id_path)
        print(f"[Dataset] name2id built: kept={len(name2id)} skipped_bad={skipped_bad} skipped_empty={skipped_empty}")

    def _build_group_index(self):
        """
        group_id(str) -> int
        group_members[int]['redock'/'crossdock'] -> [dataset_idx...]
        idx2group_int[idx] / idx2is_crossdock[idx] / idx2has_pair[idx] / idx2ref_redock[idx]
        """
        self.group2int = {}
        self.int2group = []
        self.group_members = defaultdict(lambda: {"redock": [], "crossdock": []})

        assert self.csv_file and os.path.exists(self.csv_file), "csv_file 不存在，无法构建 group 索引"

        missing_in_lmdb = 0
        bad_source = 0
        total_rows = 0

        with open(self.csv_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_rows += 1
                pocket_path = row["pocket_path"].replace("\\", "/")
                ligand_path = row["ligand_path"].replace("\\", "/")
                gid = row.get("group_id", None)
                if gid is None:
                    continue

                src = _infer_source(pocket_path, ligand_path)
                if src is None:
                    bad_source += 1
                    continue

                name = (pocket_path, ligand_path)
                if name not in self.name2id:
                    missing_in_lmdb += 1
                    continue

                if gid not in self.group2int:
                    self.group2int[gid] = len(self.int2group)
                    self.int2group.append(gid)
                g = self.group2int[gid]

                idx = self.name2id[name]
                self.group_members[g][src].append(idx)

        # 计算每组是否同时有 redock+crossdock
        self.group_has_pair = {}
        for g, d in self.group_members.items():
            self.group_has_pair[g] = (len(d["redock"]) > 0 and len(d["crossdock"]) > 0)

        # ===== 新增：每组 canonical redock（确定性）=====
        # 若同组多个 redock：取最小 idx 作为参考；若没有 redock：-1
        self.group_ref_redock = {}
        for g, d in self.group_members.items():
            if len(d["redock"]) > 0:
                self.group_ref_redock[g] = int(min(d["redock"]))
            else:
                self.group_ref_redock[g] = -1

        # 建 idx -> meta 映射（O(N)）
        n = len(self.keys)
        self.idx2group_int = torch.full((n,), -1, dtype=torch.long)
        self.idx2is_crossdock = torch.full((n,), -1, dtype=torch.long)
        self.idx2has_pair = torch.zeros((n,), dtype=torch.long)

        # ===== 新增：每条样本对应的 ref_redock_idx（用于 crossdock 融合）=====
        self.idx2ref_redock = torch.full((n,), -1, dtype=torch.long)

        for g, d in self.group_members.items():
            has_pair = 1 if self.group_has_pair.get(g, False) else 0
            ref_r = int(self.group_ref_redock.get(g, -1))

            for idx in d["redock"]:
                self.idx2group_int[idx] = g
                self.idx2is_crossdock[idx] = 0
                self.idx2has_pair[idx] = has_pair
                # redock 自己的参考就是自己（更直观）
                self.idx2ref_redock[idx] = int(idx)

            for idx in d["crossdock"]:
                self.idx2group_int[idx] = g
                self.idx2is_crossdock[idx] = 1
                self.idx2has_pair[idx] = has_pair
                # crossdock 的参考是同组 canonical redock（若不存在则 -1）
                self.idx2ref_redock[idx] = ref_r if ref_r >= 0 else -1

        ng = len(self.int2group)
        valid = sum(1 for g in range(ng) if self.group_has_pair.get(g, False))
        avg_r = (sum(len(self.group_members[g]["redock"]) for g in range(ng)) / ng) if ng else 0
        avg_c = (sum(len(self.group_members[g]["crossdock"]) for g in range(ng)) / ng) if ng else 0
        print(f"[PL] CSV rows={total_rows} groups={ng} valid(has redock&crossdock)={valid} avg_redock={avg_r:.2f} avg_crossdock={avg_c:.2f}")
        print(f"[PL] missing_in_lmdb={missing_in_lmdb} bad_source={bad_source}")

    # ========== 训练时“按需额外取其他样本”的接口 ==========
    def get_ref_redock_idx(self, idx: int):
        """返回该样本对应的参考 redock idx（int），无则返回 None。"""
        if idx < 0 or idx >= len(self.keys):
            return None
        r = int(self.idx2ref_redock[idx].item())
        return r if r >= 0 else None

    def sample_group_extras(self, anchor_idx: int, max_crossdock: int = None):
        """
        返回：
          - ref_redock_idx: 同组一个 redock 参考（确定性：canonical redock；若 anchor 自己是 redock，则用 anchor）
          - crossdock_idxs: 同组随机采样的 crossdock 列表（若 anchor 是 crossdock，会排除 anchor 自己）
        若该组不完整（缺 redock 或缺 crossdock），返回 (None, [])。
        """
        if max_crossdock is None:
            max_crossdock = self.max_crossdock_per_call
        max_crossdock = int(max_crossdock)

        if anchor_idx < 0 or anchor_idx >= len(self.keys):
            return None, []

        g = int(self.idx2group_int[anchor_idx].item())
        if g < 0:
            return None, []

        if not self.group_has_pair.get(g, False):
            return None, []

        redocks = self.group_members[g]["redock"]
        crossdocks = self.group_members[g]["crossdock"]
        if len(redocks) == 0 or len(crossdocks) == 0:
            return None, []

        # 参考 redock：anchor 是 redock -> 用 anchor；否则用 canonical redock（确定性）
        if anchor_idx in redocks:
            ref_redock = anchor_idx
        else:
            ref_redock = int(self.group_ref_redock.get(g, -1))
            if ref_redock < 0:
                return None, []

        # crossdock 采样池：若 anchor 自己是 crossdock，则排除自己，避免采到同一个
        pool = crossdocks
        if anchor_idx in crossdocks:
            pool = [i for i in crossdocks if i != anchor_idx]

        k = min(max_crossdock, len(pool))
        crossdock_idxs = random.sample(pool, k=k) if k > 0 else []

        return ref_redock, crossdock_idxs

    def __len__(self):
        self._connect_db()
        return len(self.keys)

    def __getitem__(self, idx):
        self._connect_db()
        key = self.keys[idx]
        data = pickle.loads(self.db.begin().get(key))
        data.id = idx

        # 注入 meta
        data.group_id_int = self.idx2group_int[idx].clone()
        data.is_crossdock = self.idx2is_crossdock[idx].clone()
        data.has_pair = self.idx2has_pair[idx].clone()

        # 新增：crossdock 融合用的参考 redock idx（redock 自己=自己；缺失=-1）
        data.ref_redock_idx = self.idx2ref_redock[idx].clone()

        if self.transform is not None:
            data = self.transform(data)

        return data


if __name__ == "__main__":
    # 测试：python -m utils.datasets.pl
    raw_path = "/mnt/inspurfs/home/lh2411041009/work/data"
    csv_file = "/mnt/inspurfs/home/lh2411041009/work/mtgen/data/data.filtered.csv"

    ds = PocketLigandPairDataset(raw_path=raw_path, csv_file=csv_file, transform=None, max_crossdock_per_call=3)
    print("总样本数:", len(ds))

    cand = [i for i in range(min(len(ds), 2000)) if int(ds.idx2has_pair[i].item()) == 1]
    print("前2000个样本中 has_pair=1 数量:", len(cand))
    if len(cand) > 0:
        i = random.choice(cand)
        d = ds[i]
        print("示例 idx:", i)
        print("  pocket:", d.protein_filename)
        print("  ligand:", d.ligand_filename)
        print("  group_id_int:", int(d.group_id_int.item()),
              "is_crossdock:", int(d.is_crossdock.item()),
              "has_pair:", int(d.has_pair.item()),
              "ref_redock_idx:", int(d.ref_redock_idx.item()))

        ref_r, xds = ds.sample_group_extras(i, max_crossdock=3)
        print("  sample_group_extras:")
        print("    ref_redock_idx:", ref_r)
        print("    crossdock_idxs :", xds)
