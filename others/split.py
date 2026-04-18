import csv
import random
import torch
from collections import defaultdict

csv_path = "/mnt/inspurfs/home/lh2411041009/work/mtgen/data/data.filtered.csv"
out_path = "/mnt/inspurfs/home/lh2411041009/work/mtgen/data/split_by_name.pt"

train_ratio = 0.8
seed = 42
random.seed(seed)

group2pairs = defaultdict(list)

with open(csv_path, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        gid = row["group_id"]
        pocket = row["pocket_path"].replace("\\", "/")
        ligand = row["ligand_path"].replace("\\", "/")
        group2pairs[gid].append((pocket, ligand))

gids = list(group2pairs.keys())
random.shuffle(gids)
n_train = int(len(gids) * train_ratio)
train_gids = set(gids[:n_train])

train_list, test_list = [], []
for gid, pairs in group2pairs.items():
    if gid in train_gids:
        train_list.extend(pairs)
    else:
        test_list.extend(pairs)

# 可选：去重（防止 CSV 有重复行）
train_list = list(dict.fromkeys(train_list))
test_list  = list(dict.fromkeys(test_list))

split = {"train": train_list, "test": test_list}
torch.save(split, out_path)

print(f"groups={len(gids)} train_groups={len(train_gids)} test_groups={len(gids)-len(train_gids)}")
print(f"train_samples={len(train_list)} test_samples={len(test_list)}")
print("saved:", out_path)
