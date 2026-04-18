import os
import glob
import random
import argparse
import torch
from tqdm.auto import tqdm
from rdkit import Chem
from rdkit.Chem.QED import qed
import sys
sys.path.append('.')

from utils.reconstruct import reconstruct_from_generated_with_edges
from sascorer import compute_sa_score
from evaluation.docking import *
from utils.misc import *
from evaluation.scoring_func import *


def get_crossdock_rec_and_ref_lig(data, protein_root):
    """
    根据 data.ligand_filename 找到对应 ligand 根目录。
    去掉 redock 这一层后，进入同级 crossdock。
    在 crossdock 中随机选择一个“完整 case”：
      - *_rec.pdb 存在
      - 与该 receptor 对应的参考 ligand 存在

    返回:
        receptor_pdb_path, ref_ligand_path
    """
    # 例如:
    # data.ligand_filename =
    # 1433C_TOBAC_1_256_0/3m50_A_rec_3m50_ebt_lig/redock/3m50_A_rec_3m50_ebt_lig_tt_min.sdf
    lig_dir_rel = os.path.dirname(str(data.ligand_filename))

    # 去掉最后一层 redock
    if os.path.basename(lig_dir_rel) == 'redock':
        lig_root_rel = os.path.dirname(lig_dir_rel)
    else:
        lig_root_rel = lig_dir_rel

    lig_root_abs = os.path.join(protein_root, lig_root_rel)
    crossdock_dir = os.path.join(lig_root_abs, 'crossdock')

    if not os.path.isdir(crossdock_dir):
        raise FileNotFoundError(f'crossdock dir not found: {crossdock_dir}')

    rec_candidates = sorted(glob.glob(os.path.join(crossdock_dir, '*_rec.pdb')))
    if len(rec_candidates) == 0:
        raise FileNotFoundError(f'No *_rec.pdb found in {crossdock_dir}')

    valid_pairs = []

    for receptor_pdb_path in rec_candidates:
        if not os.path.isfile(receptor_pdb_path):
            continue

        rec_base = os.path.basename(receptor_pdb_path).replace('.pdb', '')  # 例如 1o9c_A_rec

        # 优先找与该 receptor 对应的参考 ligand
        lig_patterns = [
            f'{rec_base}_*_tt_min.sdf',
            f'{rec_base}_*.sdf',
            f'{rec_base}_*_tt_min.mol2',
            f'{rec_base}_*.mol2',
        ]

        lig_candidates = []
        for pat in lig_patterns:
            lig_candidates.extend(sorted(glob.glob(os.path.join(crossdock_dir, pat))))

        lig_candidates = [
            x for x in lig_candidates
            if os.path.isfile(x)
            and ('pocket10' not in os.path.basename(x).lower())
            and (not os.path.basename(x).lower().endswith('_rec.pdb'))
            and ('receptor' not in os.path.basename(x).lower())
        ]

        if len(lig_candidates) == 0:
            continue

        # 一个 receptor 取第一个匹配的参考 ligand
        valid_pairs.append((receptor_pdb_path, lig_candidates[0]))

    if len(valid_pairs) == 0:
        raise FileNotFoundError(f'No valid crossdock (receptor, ligand) pair found in {crossdock_dir}')

    receptor_pdb_path, ref_ligand_path = random.choice(valid_pairs)
    return receptor_pdb_path, ref_ligand_path


def load_ref_ligand_as_mol(ref_ligand_path):
    ext = os.path.splitext(ref_ligand_path)[1].lower()

    mol = None
    if ext == '.sdf':
        suppl = Chem.SDMolSupplier(ref_ligand_path, removeHs=False)
        for m in suppl:
            if m is not None:
                mol = m
                break
    elif ext == '.mol2':
        mol = Chem.MolFromMol2File(ref_ligand_path, removeHs=False)
    else:
        raise ValueError(f'Unsupported ref ligand format: {ref_ligand_path}')

    if mol is None:
        raise ValueError(f'Failed to load reference ligand: {ref_ligand_path}')
    return mol


def get_mol_center(mol):
    conf = mol.GetConformer(0)
    pos = conf.GetPositions()
    center = (pos.max(0) + pos.min(0)) / 2.0
    return center


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exp_name', type=str)
    parser.add_argument('--result_root', type=str, default='./outputs')
    parser.add_argument('--protein_root', type=str, default='/mnt/inspurfs/home/lh2411041009/work/data')
    parser.add_argument('--max_samples', type=int, default=10, help='每个case最多评估多少条，默认10')
    parser.add_argument('--seed', type=int, default=None, help='随机选择crossdock case的随机种子，默认不固定')
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    exp_dir = os.path.join(args.result_root, args.exp_name)
    save_path = os.path.join(exp_dir, 'samples_all.pt')

    logger = get_logger('evaluate_c', exp_dir)
    logger.info(args)
    logger.info(save_path)

    samples = torch.load(save_path, map_location='cpu')

    finished = list(samples.finished)
    n_total = len(finished)

    # 只取最后 max_samples 条
    if args.max_samples is not None and args.max_samples > 0:
        eval_samples = finished[-args.max_samples:]
        start_idx = max(0, n_total - len(eval_samples))
    else:
        eval_samples = finished
        start_idx = 0

    logger.info('Total finished samples: %d', n_total)
    logger.info(
        'Evaluate samples: %d (from original idx %d to %d)',
        len(eval_samples),
        start_idx,
        start_idx + len(eval_samples) - 1 if len(eval_samples) > 0 else -1
    )

    sim_with_train = SimilarityWithTrain()
    results = []

    for local_i, data in enumerate(tqdm(eval_samples, desc='All')):
        orig_i = start_idx + local_i
        try:
            # 生成分子
            mol = reconstruct_from_generated_with_edges(data)

            # 找 crossdock 下的 receptor 和参考 ligand（随机有效 case）
            receptor_pdb_path, ref_ligand_path = get_crossdock_rec_and_ref_lig(
                data=data,
                protein_root=args.protein_root
            )

            logger.info('sample %d use receptor: %s', orig_i, receptor_pdb_path)
            logger.info('sample %d use ref ligand: %s', orig_i, ref_ligand_path)

            # 读取 receptor
            with open(receptor_pdb_path, 'r') as f:
                pdb_block = f.read()

            # 用参考配体设置 docking box center
            ref_mol = load_ref_ligand_as_mol(ref_ligand_path)
            center = get_mol_center(ref_mol)

            vina_task = QVinaDockingTask.from_specific_data(
                mol=mol,
                pdb_block=pdb_block,
                center=center
            )

            results.append({
                'orig_idx': orig_i,
                'mol': mol,
                'vina': vina_task.run_sync(),
                'qed': qed(mol),
                'sa': compute_sa_score(mol),
                'lipinski': obey_lipinski(mol),
                'logp': get_logp(mol),
                'receptor_pdb': receptor_pdb_path,
                'ref_ligand': ref_ligand_path,
            })

        except Exception as e:
            logger.warning('Failed %d' % orig_i)
            logger.warning(e)

    logger.info('Number of results: %d' % len(results))

    result_path = os.path.join(exp_dir, 'result_c.pt')
    torch.save(results, result_path)