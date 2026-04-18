import os
import argparse
import torch
from tqdm.auto import tqdm
from rdkit.Chem.QED import qed
import sys
sys.path.append('.')

from utils.reconstruct import reconstruct_from_generated_with_edges
from sascorer import compute_sa_score
from evaluation.docking import *
from utils.misc import *
from evaluation.scoring_func import *


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exp_name', type=str)
    parser.add_argument('--result_root', type=str, default='./outputs')
    parser.add_argument('--protein_root', type=str, default='/mnt/inspurfs/home/lh2411041009/work/data')
    parser.add_argument('--max_samples', type=int, default=10, help='每个case最多评估多少条，默认10')
    args = parser.parse_args()

    exp_dir = os.path.join(args.result_root, args.exp_name)
    save_path = os.path.join(exp_dir, 'samples_all.pt')

    logger = get_logger('evaluate', exp_dir)
    logger.info(args)
    logger.info(save_path)

    samples = torch.load(save_path, map_location='cpu')

    finished = list(samples.finished)
    n_total = len(finished)

    # 只取“最大的十个”——也就是最后10条
    if args.max_samples is not None and args.max_samples > 0:
        eval_samples = finished[-args.max_samples:]
        start_idx = max(0, n_total - len(eval_samples))
    else:
        eval_samples = finished
        start_idx = 0

    logger.info('Total finished samples: %d', n_total)
    logger.info('Evaluate samples: %d (from original idx %d to %d)',
                len(eval_samples),
                start_idx,
                start_idx + len(eval_samples) - 1 if len(eval_samples) > 0 else -1)

    sim_with_train = SimilarityWithTrain()
    results = []

    for local_i, data in enumerate(tqdm(eval_samples, desc='All')):
        orig_i = start_idx + local_i
        try:
            mol = reconstruct_from_generated_with_edges(data)
            vina_task = QVinaDockingTask.from_generated_data(data, protein_root=args.protein_root)
            results.append({
                'orig_idx': orig_i,
                'mol': mol,
                'vina': vina_task.run_sync(),
                'qed': qed(mol),
                'sa': compute_sa_score(mol),
                'lipinski': obey_lipinski(mol),
                'logp': get_logp(mol),
            })
        except Exception as e:
            logger.warning('Failed %d' % orig_i)
            logger.warning(e)

    logger.info('Number of results: %d' % len(results))

    result_path = os.path.join(exp_dir, 'results.pt')
    torch.save(results, result_path)