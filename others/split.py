import csv
import random
import torch
from collections import defaultdict

# Input CSV containing grouped protein-ligand pairs.
csv_path = "/mnt/inspurfs/home/lh2411041009/work/mtgen/data/data.filtered.csv"

# Output file for the train/test split.
out_path = "/mnt/inspurfs/home/lh2411041009/work/mtgen/data/split_by_name.pt"

# Ratio of groups assigned to the training split.
train_ratio = 0.8

# Random seed for reproducible group shuffling.
seed = 42
random.seed(seed)

# Map each group_id to its list of (pocket_path, ligand_path) pairs.
group2pairs = defaultdict(list)

with open(csv_path, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        gid = row["group_id"]
        pocket = row["pocket_path"].replace("\\", "/")
        ligand = row["ligand_path"].replace("\\", "/")
        group2pairs[gid].append((pocket, ligand))

# Shuffle group IDs and split by group to avoid leakage across train and test.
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

# Optional deduplication in case the CSV contains repeated rows.
train_list = list(dict.fromkeys(train_list))
test_list = list(dict.fromkeys(test_list))

split = {"train": train_list, "test": test_list}
torch.save(split, out_path)

print(f"groups={len(gids)} train_groups={len(train_gids)} test_groups={len(gids)-len(train_gids)}")
print(f"train_samples={len(train_list)} test_samples={len(test_list)}")
print("saved:", out_path)
