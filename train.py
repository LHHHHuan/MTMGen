# -*- coding: utf-8 -*-
# import sys
# sys.path.append('.')

import os
import shutil
import argparse
import random
import inspect
from tqdm.auto import tqdm

# ====== optional: reduce CUDA allocator fragmentation ======
# must be set before importing torch to fully take effect
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

# train.py 顶部：distutils 兼容
try:
    import importlib, sys
    import distutils.version
except Exception:
    import importlib, sys
    import setuptools
    _dist = importlib.import_module('setuptools._distutils')
    sys.modules['distutils'] = _dist
    sys.modules['distutils.version'] = importlib.import_module('setuptools._distutils.version')

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
import torch.utils.tensorboard
from torch_geometric.loader import DataLoader

from models.maskfill import MaskFillModelVN
from utils.datasets import *
from utils.transforms import *
from utils.misc import *
from utils.train import *


# -------------------------
# helpers
# -------------------------
def _unwrap_base_dataset(ds):
    # train_set 可能是 Subset(Subset(dataset))，一直剥到最底层 PocketLigandPairDataset
    while hasattr(ds, "dataset"):
        ds = ds.dataset
    return ds


def _compose_batch_index(batch):
    """
    node-level batch_index for compose_pos (len == compose_pos.size(0))
    优先使用 DataLoader follow_batch 产生的 compose_pos_batch。
    """
    if hasattr(batch, "compose_pos_batch") and batch.compose_pos_batch is not None:
        return batch.compose_pos_batch
    # 兜底：实在没有就当作单图（这样不会因为 batchsize 改了直接报错）
    return torch.zeros(batch.compose_pos.size(0), dtype=torch.long, device=batch.compose_pos.device)


def _is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return ("out of memory" in s) or ("cuda out of memory" in s)


def _as_float(x, default=0.0) -> float:
    """把 tensor/标量安全转成 float（防止 .item() 在非标量上炸）"""
    if x is None:
        return float(default)
    if torch.is_tensor(x):
        if x.numel() == 0:
            return float(default)
        return float(x.detach().mean().item())
    return float(x)


def _sample_neg_indices(base_dataset, anchor_g: int, anchor_idx: int, need: int, max_tries: int = 8000):
    """
    从 base_dataset 随机采样 need 个 negatives（尽量不同 group、不同 idx）
    """
    if need <= 0:
        return []
    n_total = len(base_dataset)
    out = []
    seen = {int(anchor_idx)}
    tries = 0
    while len(out) < need and tries < max_tries:
        tries += 1
        idx = random.randrange(n_total)
        if idx in seen:
            continue
        seen.add(idx)
        if anchor_g >= 0:
            try:
                g2 = int(base_dataset.idx2group_int[idx].item())
                if g2 == anchor_g:
                    continue
            except Exception:
                pass
        out.append(idx)
    return out


def _load_compose_tensors_from_dataset_idx(base_dataset, ds_idx: int, device: torch.device):
    """
    只把做 pocket embedding 需要的字段搬到 GPU，避免 data.to(device) 把一堆字段全搬上去导致峰值显存更高。
    返回：compose_feature, compose_pos, idx_protein, compose_knn_edge_index, compose_knn_edge_feature
    """
    d = base_dataset[int(ds_idx)]  # CPU 上的 Data（transform 已执行）
    return (
        d.compose_feature.float().to(device, non_blocking=True),
        d.compose_pos.to(device, non_blocking=True),
        d.idx_protein_in_compose.to(device, non_blocking=True),
        d.compose_knn_edge_index.to(device, non_blocking=True),
        d.compose_knn_edge_feature.to(device, non_blocking=True),
    )


def _maybe_skip_by_nodes(compose_pos: torch.Tensor, max_nodes: int) -> bool:
    if max_nodes is None or max_nodes <= 0:
        return False
    try:
        return int(compose_pos.size(0)) > int(max_nodes)
    except Exception:
        return False


def _supports_kw(fn, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
        return (name in sig.parameters)
    except Exception:
        return False


# -------------------------
# main
# -------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/train.yaml')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--logdir', type=str, default='./logs')
    parser.add_argument('--ckpt', type=str, default='./ckpt/pretrained_Pocket2Mol.pt')
    parser.add_argument('--resume', action='store_true', help='resume training from --ckpt (load optimizer/scheduler/iteration)')
    args = parser.parse_args()

    # Load configs
    config = load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    seed_all(config.train.seed)

    if config.train.use_apex:
        from apex import amp

    # -------- log_dir / ckpt_dir (resume-friendly) --------
    if args.resume and (args.ckpt is not None) and os.path.isfile(args.ckpt):
        ckpt_abs = os.path.abspath(args.ckpt)
        ckpt_dir = os.path.dirname(ckpt_abs)
        log_dir = os.path.dirname(ckpt_dir)
    else:
        log_dir = get_new_log_dir(args.logdir, prefix=config_name)
        ckpt_dir = os.path.join(log_dir, 'checkpoints')

    os.makedirs(ckpt_dir, exist_ok=True)

    logger = get_logger('train', log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)

    logger.info(args)
    logger.info(config)

    # 只有非 resume 时才复制配置/模型，避免覆盖旧 run
    if not args.resume:
        try:
            shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
        except Exception as e:
            logger.warning(f"copy config failed: {e}")
        try:
            shutil.copytree('./models', os.path.join(log_dir, 'models'))
        except Exception as e:
            logger.warning(f"copy models failed: {e}")

    # Transforms
    protein_featurizer = FeaturizeProteinAtom()
    ligand_featurizer = FeaturizeLigandAtom()
    masking = get_mask(config.train.transform.mask)
    composer = AtomComposer(protein_featurizer.feature_dim, ligand_featurizer.feature_dim, config.model.encoder.knn)

    edge_sampler = EdgeSample(config.train.transform.edgesampler)
    cfg_ctr_tf = config.train.transform.contrastive
    contrastive_sampler = ContrastiveSample(
        cfg_ctr_tf.num_real, cfg_ctr_tf.num_fake,
        cfg_ctr_tf.pos_real_std, cfg_ctr_tf.pos_fake_std,
        config.model.field.knn
    )

    transform = Compose([
        RefineData(),
        LigandCountNeighbors(),
        protein_featurizer,
        ligand_featurizer,
        masking,
        composer,
        FocalBuilder(),
        edge_sampler,
        contrastive_sampler,
    ])

    # Datasets and loaders
    logger.info('Loading dataset...')
    dataset, subsets = get_dataset(
        config=config.dataset,
        transform=transform,
    )
    train_set, val_set = subsets['train'], subsets['test']

    # ===== Contrastive (your added) config =====
    ctr_cfg = getattr(config.train, "contrastive", None)
    ctr_enable = bool(getattr(ctr_cfg, "enable", False)) if ctr_cfg is not None else False
    ctr_num_neg = int(getattr(ctr_cfg, "num_neg", 0)) if ctr_cfg is not None else 0
    ctr_weight = float(getattr(ctr_cfg, "weight", 0.0)) if ctr_cfg is not None else 0.0
    ctr_tau = float(getattr(ctr_cfg, "tau", 0.1)) if ctr_cfg is not None else 0.1
    ctr_fp16 = bool(getattr(ctr_cfg, "fp16", True)) if ctr_cfg is not None else True
    ctr_max_nodes = int(getattr(ctr_cfg, "max_nodes", 0)) if ctr_cfg is not None else 0  # 0=不限制
    ctr_max_tries = int(getattr(ctr_cfg, "max_tries", 8000)) if ctr_cfg is not None else 8000
    max_anchor_per_batch = int(getattr(ctr_cfg, "max_anchor_per_batch", 1)) if ctr_cfg is not None else 1

    base_dataset = _unwrap_base_dataset(train_set)
    has_group_sampling = hasattr(base_dataset, "sample_group_extras")
    logger.info(f"[Contrastive] enable={ctr_enable} weight={ctr_weight} num_neg={ctr_num_neg} "
                f"| fp16={ctr_fp16} max_nodes={ctr_max_nodes} max_anchor_per_batch={max_anchor_per_batch} "
                f"| has_group_sampling={has_group_sampling}")

    # ===== Fusion config =====
    fusion_cfg = getattr(config.train, "fusion", None)
    fusion_enable = bool(getattr(fusion_cfg, "enable", False)) if fusion_cfg is not None else False
    fusion_scale = float(getattr(fusion_cfg, "scale", 1.0)) if fusion_cfg is not None else 1.0

    # ★ batch_size>1 时需要 compose_pos_batch
    follow_batch = ['compose_pos']
    collate_exclude_keys = ['ligand_nbh_list']

    train_iterator = inf_iterator(DataLoader(
        train_set,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        pin_memory=config.train.pin_memory,
        follow_batch=follow_batch,
        exclude_keys=collate_exclude_keys,
    ))

    val_loader = DataLoader(
        val_set,
        config.train.batch_size,
        shuffle=False,
        follow_batch=follow_batch,
        exclude_keys=collate_exclude_keys,
    )

    # Model
    logger.info('Building model...')
    if config.model.vn == 'vn':
        model = MaskFillModelVN(
            config.model,
            num_classes=contrastive_sampler.num_elements,
            num_bond_types=edge_sampler.num_bond_types,
            protein_atom_feature_dim=protein_featurizer.feature_dim,
            ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ).to(args.device)

    print('Num of parameters is', np.sum([p.numel() for p in model.parameters()]))

    # detect supports fusion kwargs by signature (robust)
    supports_cond_pocket = _supports_kw(model.get_loss, "cond_pocket") and _supports_kw(model.get_loss, "compose_batch_index")
    logger.info(f"[Fusion] enable={fusion_enable} | get_loss_supports_cond_pocket={supports_cond_pocket}")

    # Optimizer and scheduler
    optimizer = get_optimizer(config.train.optimizer, model)
    scheduler = get_scheduler(config.train.scheduler, optimizer)

    if config.train.use_apex:
        model, optimizer = amp.initialize(model, optimizer, opt_level='O1')

    # -------- resume / load ckpt --------
    start_it = 1
    best_val = float("inf")
    best_it = 0

    # 如果 resume：优先尝试读取当前 run 的 best.pt
    best_path = os.path.join(ckpt_dir, "best.pt")
    if args.resume and os.path.isfile(best_path):
        try:
            best_data = torch.load(best_path, map_location="cpu")
            if isinstance(best_data, dict):
                best_val = float(best_data.get("best_val", best_val))
                best_it = int(best_data.get("best_it", best_it))
            logger.info(f"[Resume] loaded best.pt: best_val={best_val:.6f}, best_it={best_it}")
        except Exception as e:
            logger.warning(f"[Resume] failed to load best.pt: {e}")

    if args.ckpt is not None and os.path.isfile(args.ckpt):
        logger.info(f"Loading checkpoint: {args.ckpt}")
        ckpt_data = torch.load(args.ckpt, map_location='cpu')

        # model always
        if isinstance(ckpt_data, dict) and ('model' in ckpt_data):
            model.load_state_dict(ckpt_data['model'], strict=False)
        else:
            # 兼容某些只存 state_dict 的情况
            try:
                model.load_state_dict(ckpt_data, strict=False)
            except Exception:
                logger.error("Unknown checkpoint format. Expect dict with key 'model'.")
                raise

        if args.resume and isinstance(ckpt_data, dict):
            # optimizer/scheduler/iteration（有就恢复，没有就跳过）
            if 'optimizer' in ckpt_data:
                try:
                    optimizer.load_state_dict(ckpt_data['optimizer'])
                except Exception as e:
                    logger.warning(f"[Resume] optimizer state load failed: {e}")
            else:
                logger.warning("[Resume] checkpoint has no optimizer state.")

            if 'scheduler' in ckpt_data:
                try:
                    scheduler.load_state_dict(ckpt_data['scheduler'])
                except Exception as e:
                    logger.warning(f"[Resume] scheduler state load failed: {e}")
            else:
                logger.warning("[Resume] checkpoint has no scheduler state.")

            if 'iteration' in ckpt_data:
                try:
                    start_it = int(ckpt_data['iteration']) + 1
                except Exception:
                    start_it = 1

            # 若你之后把 best_val/best_it 也写进普通 ckpt，这里也能恢复
            if 'best_val' in ckpt_data:
                try:
                    best_val = float(ckpt_data.get('best_val', best_val))
                    best_it = int(ckpt_data.get('best_it', best_it))
                except Exception:
                    pass

            logger.info(f"[Resume] start_it={start_it}, best_val={best_val:.6f}, best_it={best_it}")
        else:
            logger.info("[Finetune] only load model weights; start_it=1")

    else:
        logger.info("No checkpoint file provided or file not found; train from scratch.")

    def _embed_from_compose_tensors(compose_feature, compose_pos, idx_protein,
                                   compose_knn_edge_index, compose_knn_edge_feature, batch_index):
        if not hasattr(model, "get_pocket_embedding"):
            return None
        with torch.no_grad():  # ★ 对比学习/融合不建图
            if args.device.startswith("cuda") and ctr_fp16:
                with torch.cuda.amp.autocast(True):
                    z = model.get_pocket_embedding(
                        compose_feature=compose_feature,
                        compose_pos=compose_pos,
                        idx_protein=idx_protein,
                        compose_knn_edge_index=compose_knn_edge_index,
                        compose_knn_edge_feature=compose_knn_edge_feature,
                        batch_index=batch_index,
                    )
            else:
                z = model.get_pocket_embedding(
                    compose_feature=compose_feature,
                    compose_pos=compose_pos,
                    idx_protein=idx_protein,
                    compose_knn_edge_index=compose_knn_edge_index,
                    compose_knn_edge_feature=compose_knn_edge_feature,
                    batch_index=batch_index,
                )
        return z

    def _build_fusion_cond(batch, it: int):
        """
        对 batch 中每个图：若为 crossdock 且 has_pair=1，则取其同组 redock 的 pocket embedding 作为 cond_pocket。
        返回 cond_pocket: [B, D] 或 None
        """
        if (not fusion_enable) or (not supports_cond_pocket) or (not has_group_sampling):
            return None

        has_pair = getattr(batch, "has_pair", None)
        is_crossdock = getattr(batch, "is_crossdock", None)
        ids = getattr(batch, "id", None)
        if has_pair is None or is_crossdock is None or ids is None:
            return None

        B = int(ids.size(0))
        cond_list = [None] * B

        for j in range(B):
            if int(has_pair[j].item()) != 1 or int(is_crossdock[j].item()) != 1:
                continue

            anchor_idx = int(ids[j].item())
            try:
                # 取该 crossdock 同组的 redock
                try:
                    ref_redock, _ = base_dataset.sample_group_extras(anchor_idx, max_crossdock=0)
                except TypeError:
                    ref_redock, _ = base_dataset.sample_group_extras(anchor_idx)

                if ref_redock is None:
                    continue

                cf, cp, ip, ei, ef = _load_compose_tensors_from_dataset_idx(
                    base_dataset, ref_redock, device=batch.compose_pos.device
                )
                if _maybe_skip_by_nodes(cp, max_nodes=ctr_max_nodes) and ctr_max_nodes > 0:
                    continue

                bidx = torch.zeros(cp.size(0), dtype=torch.long, device=cp.device)
                z = _embed_from_compose_tensors(cf, cp, ip, ei, ef, bidx)
                if z is not None and z.numel() > 0:
                    cond_list[j] = (z.detach() * fusion_scale).float()

            except RuntimeError as e:
                if _is_oom(e):
                    logger.warning(f"[Fusion] skip ref_redock due to CUDA OOM (anchor={anchor_idx})")
                    if args.device.startswith("cuda"):
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                else:
                    raise
            except Exception as e:
                logger.warning(f"[Fusion] skip (anchor={anchor_idx}): {e}")
            finally:
                try:
                    del cf, cp, ip, ei, ef
                except Exception:
                    pass

        if all(c is None for c in cond_list):
            return None

        # pack to [B, D]
        D = None
        for c in cond_list:
            if c is not None:
                D = int(c.size(-1))
                break
        if D is None:
            return None

        out = batch.compose_pos.new_zeros((B, D))
        for j, c in enumerate(cond_list):
            if c is not None:
                out[j] = c.view(-1)
        return out

    def train(it):
        optimizer.zero_grad()
        batch = next(train_iterator).to(args.device)

        compose_noise = torch.randn_like(batch.compose_pos) * config.train.pos_noise_std

        # ===== fusion cond_pocket =====
        cond_pocket = _build_fusion_cond(batch, it)
        compose_batch_index = _compose_batch_index(batch)

        # ===== main loss =====
        loss_kwargs = dict(
            pos_real=batch.pos_real,
            y_real=batch.cls_real.long(),
            pos_fake=batch.pos_fake,

            edge_index_real=torch.stack([batch.real_compose_edge_index_0, batch.real_compose_edge_index_1], dim=0),
            edge_label=batch.real_compose_edge_type,

            index_real_cps_edge_for_atten=batch.index_real_cps_edge_for_atten,
            tri_edge_index=batch.tri_edge_index,
            tri_edge_feat=batch.tri_edge_feat,

            compose_feature=batch.compose_feature.float(),
            compose_pos=batch.compose_pos + compose_noise,
            idx_ligand=batch.idx_ligand_ctx_in_compose,
            idx_protein=batch.idx_protein_in_compose,

            y_frontier=batch.ligand_frontier,
            idx_focal=batch.idx_focal_in_compose,
            pos_generate=batch.pos_generate,
            idx_protein_all_mask=batch.idx_protein_all_mask,
            y_protein_frontier=batch.y_protein_frontier,

            compose_knn_edge_index=batch.compose_knn_edge_index,
            compose_knn_edge_feature=batch.compose_knn_edge_feature,
            real_compose_knn_edge_index=torch.stack([batch.real_compose_knn_edge_index_0, batch.real_compose_knn_edge_index_1], dim=0),
            fake_compose_knn_edge_index=torch.stack([batch.fake_compose_knn_edge_index_0, batch.fake_compose_knn_edge_index_1], dim=0),
        )
        if (cond_pocket is not None) and supports_cond_pocket:
            loss_kwargs.update(dict(cond_pocket=cond_pocket, compose_batch_index=compose_batch_index))

        loss, loss_frontier, loss_pos, loss_cls, loss_edge, loss_real, loss_fake, loss_surf = model.get_loss(**loss_kwargs)

        # ================== Contrastive loss (robust to batch_size change) ==================
        loss_ctr = torch.zeros((), device=args.device)  # 标量
        ctr_logs = []

        if ctr_enable and has_group_sampling and ctr_num_neg > 0 and hasattr(model, "get_pocket_embedding"):
            has_pair = getattr(batch, "has_pair", None)
            is_crossdock = getattr(batch, "is_crossdock", None)
            batch_graph_id = getattr(batch, "id", None)
            group_id_int = getattr(batch, "group_id_int", None)

            if has_pair is not None and is_crossdock is not None and batch_graph_id is not None:
                B = int(batch_graph_id.size(0))

                # 1) 当前 batch embedding（必须 [B,D]，否则直接跳过对比学习，不报错）
                try:
                    z_batch = _embed_from_compose_tensors(
                        compose_feature=batch.compose_feature.float(),
                        compose_pos=batch.compose_pos,
                        idx_protein=batch.idx_protein_in_compose,
                        compose_knn_edge_index=batch.compose_knn_edge_index,
                        compose_knn_edge_feature=batch.compose_knn_edge_feature,
                        batch_index=compose_batch_index,
                    )
                except RuntimeError as e:
                    if _is_oom(e):
                        logger.warning("[CTR] OOM when computing z_batch -> skip ctr this iter")
                        if args.device.startswith("cuda"):
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                        z_batch = None
                    else:
                        raise

                if z_batch is not None and torch.is_tensor(z_batch) and z_batch.dim() == 2 and z_batch.size(0) == B:
                    z_batch = F.normalize(z_batch, dim=-1)

                    # 2) 找到 redock anchors（可限制最多几个）
                    anchor_js = []
                    for j in range(B):
                        if int(has_pair[j].item()) == 1 and int(is_crossdock[j].item()) == 0:
                            anchor_js.append(j)
                    anchor_js = anchor_js[:max(1, int(max_anchor_per_batch))]

                    loss_list = []
                    for anchor_j in anchor_js:
                        anchor_idx = int(batch_graph_id[anchor_j].item())
                        anchor_g = int(group_id_int[anchor_j].item()) if group_id_int is not None else -1
                        a = z_batch[anchor_j:anchor_j + 1]  # [1,D]
                        if a.numel() == 0:
                            continue

                        # positives: same-group crossdock
                        try:
                            try:
                                _, crossdock_idxs = base_dataset.sample_group_extras(anchor_idx, max_crossdock=ctr_num_neg)
                            except TypeError:
                                _, crossdock_idxs = base_dataset.sample_group_extras(anchor_idx)
                        except Exception as e:
                            logger.warning(f"[CTR] sample_group_extras failed: {e}")
                            continue

                        if crossdock_idxs is None or len(crossdock_idxs) == 0:
                            continue

                        pos_list = []
                        for xd_idx in list(crossdock_idxs):
                            try:
                                cf, cp, ip, ei, ef = _load_compose_tensors_from_dataset_idx(
                                    base_dataset, int(xd_idx), device=batch.compose_pos.device
                                )
                                if _maybe_skip_by_nodes(cp, max_nodes=ctr_max_nodes) and ctr_max_nodes > 0:
                                    continue
                                bidx = torch.zeros(cp.size(0), dtype=torch.long, device=cp.device)
                                z_pos = _embed_from_compose_tensors(cf, cp, ip, ei, ef, bidx)  # [1,D]
                                if z_pos is not None and z_pos.numel() > 0:
                                    pos_list.append(F.normalize(z_pos, dim=-1))
                            except RuntimeError as e:
                                if _is_oom(e):
                                    logger.warning(f"[CTR] skip positive xd_idx={xd_idx}: CUDA OOM")
                                    if args.device.startswith("cuda"):
                                        try:
                                            torch.cuda.empty_cache()
                                        except Exception:
                                            pass
                                    continue
                                raise
                            except Exception as e:
                                logger.warning(f"[CTR] skip positive xd_idx={xd_idx}: {e}")
                                continue
                            finally:
                                try:
                                    del cf, cp, ip, ei, ef
                                except Exception:
                                    pass

                        if len(pos_list) == 0:
                            continue
                        P = torch.cat(pos_list, dim=0)  # [K,D]

                        # negatives: in-batch + dataset fill
                        N_list = []

                        # (A) in-batch negatives
                        if B > 1:
                            neg_mask = torch.ones((B,), dtype=torch.bool, device=args.device)
                            neg_mask[anchor_j] = False
                            if group_id_int is not None:
                                same_g = (group_id_int.to(args.device) == anchor_g)
                                neg_mask = neg_mask & (~same_g)
                            N_in = z_batch[neg_mask]
                            if N_in.numel() > 0:
                                N_list.append(N_in)

                        n_in = int(N_list[0].size(0)) if len(N_list) > 0 else 0
                        need = max(int(ctr_num_neg) - n_in, 0)

                        # (B) dataset negatives fill
                        if need > 0:
                            neg_ids = _sample_neg_indices(
                                base_dataset,
                                anchor_g=anchor_g,
                                anchor_idx=anchor_idx,
                                need=need,
                                max_tries=ctr_max_tries,
                            )
                            for neg_idx in neg_ids:
                                try:
                                    cf, cp, ip, ei, ef = _load_compose_tensors_from_dataset_idx(
                                        base_dataset, int(neg_idx), device=batch.compose_pos.device
                                    )
                                    if _maybe_skip_by_nodes(cp, max_nodes=ctr_max_nodes) and ctr_max_nodes > 0:
                                        continue
                                    bidx = torch.zeros(cp.size(0), dtype=torch.long, device=cp.device)
                                    z_neg = _embed_from_compose_tensors(cf, cp, ip, ei, ef, bidx)  # [1,D]
                                    if z_neg is not None and z_neg.numel() > 0:
                                        N_list.append(F.normalize(z_neg, dim=-1))
                                except RuntimeError as e:
                                    if _is_oom(e):
                                        logger.warning(f"[CTR] skip negative neg_idx={neg_idx}: CUDA OOM")
                                        if args.device.startswith("cuda"):
                                            try:
                                                torch.cuda.empty_cache()
                                            except Exception:
                                                pass
                                        continue
                                    raise
                                except Exception as e:
                                    logger.warning(f"[CTR] skip negative neg_idx={neg_idx}: {e}")
                                    continue
                                finally:
                                    try:
                                        del cf, cp, ip, ei, ef
                                    except Exception:
                                        pass

                        if len(N_list) > 0:
                            N = torch.cat(N_list, dim=0)  # [M,D]
                            C = torch.cat([P, N], dim=0)  # [K+M,D]
                        else:
                            C = P

                        # InfoNCE (multi-positive)
                        logits = (C @ a.t()).reshape(-1) / float(ctr_tau)  # 强制 1D
                        log_den = torch.logsumexp(logits, dim=0)
                        log_num = torch.logsumexp(logits[:P.size(0)], dim=0)
                        loss_j = -(log_num - log_den)  # 标量

                        if torch.isfinite(loss_j):
                            loss_list.append(loss_j)
                            ctr_logs.append((int(P.size(0)), int(C.size(0) - P.size(0)), _as_float(loss_j)))

                    if len(loss_list) > 0:
                        loss_ctr = torch.stack(loss_list).mean()  # ★ 永远标量

        if (it % 10 == 0) and (len(ctr_logs) > 0):
            p_k, n_k, lval = ctr_logs[0]
            logger.info(f"[CTR] it={it} | P={p_k} | N={n_k} | loss_ctr={lval:.6f}")
        # ================== end contrastive ==================

        loss_total = loss + ctr_weight * loss_ctr

        if not torch.isfinite(loss_total):
            logger.warning(f"[Train] Iter {it} loss_total not finite: main={_as_float(loss):.6f} ctr={_as_float(loss_ctr):.6f}; skip step.")
            return

        if config.train.use_apex:
            with amp.scale_loss(loss_total, optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            loss_total.backward()

        orig_grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()

        logger.info(
            '[Train] Iter %d | LossTot %.6f | LossMain %.6f | Loss(Ctr) %.6f | '
            'Loss(Fron) %.6f | Loss(Pos) %.6f | Loss(Cls) %.6f | Loss(Edge) %.6f | '
            'Loss(Real) %.6f | Loss(Fake) %.6f | Loss(Surf) %.6f' % (
                it,
                _as_float(loss_total),
                _as_float(loss),
                _as_float(loss_ctr),
                _as_float(loss_frontier),
                _as_float(loss_pos),
                _as_float(loss_cls),
                _as_float(loss_edge),
                _as_float(loss_real),
                _as_float(loss_fake),
                _as_float(loss_surf),
            )
        )

        writer.add_scalar('train/loss', _as_float(loss), it)
        writer.add_scalar('train/loss_fron', _as_float(loss_frontier), it)
        writer.add_scalar('train/loss_pos', _as_float(loss_pos), it)
        writer.add_scalar('train/loss_cls', _as_float(loss_cls), it)
        writer.add_scalar('train/loss_edge', _as_float(loss_edge), it)
        writer.add_scalar('train/loss_real', _as_float(loss_real), it)
        writer.add_scalar('train/loss_fake', _as_float(loss_fake), it)
        writer.add_scalar('train/loss_surf', _as_float(loss_surf), it)
        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
        writer.add_scalar('train/grad', _as_float(orig_grad_norm), it)
        writer.add_scalar('train/loss_total', _as_float(loss_total), it)
        writer.add_scalar('train/loss_ctr', _as_float(loss_ctr), it)
        writer.flush()

    def validate(it):
        sum_loss, sum_n = np.zeros(5 + 2 + 1), 0
        with torch.no_grad():
            model.eval()
            for batch in tqdm(val_loader, desc='Validate'):
                batch = batch.to(args.device)

                cond_pocket = _build_fusion_cond(batch, it)
                compose_batch_index = _compose_batch_index(batch)

                loss_kwargs = dict(
                    pos_real=batch.pos_real,
                    y_real=batch.cls_real.long(),
                    pos_fake=batch.pos_fake,

                    edge_index_real=torch.stack([batch.real_compose_edge_index_0, batch.real_compose_edge_index_1], dim=0),
                    edge_label=batch.real_compose_edge_type,

                    index_real_cps_edge_for_atten=batch.index_real_cps_edge_for_atten,
                    tri_edge_index=batch.tri_edge_index,
                    tri_edge_feat=batch.tri_edge_feat,

                    compose_feature=batch.compose_feature.float(),
                    compose_pos=batch.compose_pos,
                    idx_ligand=batch.idx_ligand_ctx_in_compose,
                    idx_protein=batch.idx_protein_in_compose,

                    y_frontier=batch.ligand_frontier,
                    idx_focal=batch.idx_focal_in_compose,
                    pos_generate=batch.pos_generate,
                    idx_protein_all_mask=batch.idx_protein_all_mask,
                    y_protein_frontier=batch.y_protein_frontier,

                    compose_knn_edge_index=batch.compose_knn_edge_index,
                    compose_knn_edge_feature=batch.compose_knn_edge_feature,
                    real_compose_knn_edge_index=torch.stack([batch.real_compose_knn_edge_index_0, batch.real_compose_knn_edge_index_1], dim=0),
                    fake_compose_knn_edge_index=torch.stack([batch.fake_compose_knn_edge_index_0, batch.fake_compose_knn_edge_index_1], dim=0),
                )
                if (cond_pocket is not None) and supports_cond_pocket:
                    loss_kwargs.update(dict(cond_pocket=cond_pocket, compose_batch_index=compose_batch_index))

                loss_list = model.get_loss(**loss_kwargs)
                sum_loss = sum_loss + np.array([torch.nan_to_num(l).item() for l in loss_list])
                sum_n += 1

        avg_loss = sum_loss / max(sum_n, 1)

        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss[0])
        elif config.train.scheduler.type == 'warmup_plateau':
            scheduler.step_ReduceLROnPlateau(avg_loss[0])
        else:
            scheduler.step()

        logger.info(
            '[Validate]  Iter %d | Loss %.6f | Loss(Fron) %.6f | Loss(Pos) %.6f | '
            'Loss(Cls) %.6f | Loss(Edge) %.6f | Loss(Real) %.6f | Loss(Fake) %.6f | '
            'Loss(Surf) %.6f',
            it, *avg_loss
        )

        writer.add_scalar('val/loss', avg_loss[0], it)
        writer.add_scalar('val/loss_fron', avg_loss[1], it)
        writer.add_scalar('val/loss_pos', avg_loss[2], it)
        writer.add_scalar('val/loss_cls', avg_loss[3], it)
        writer.add_scalar('val/loss_edge', avg_loss[4], it)
        writer.add_scalar('val/loss_real', avg_loss[5], it)
        writer.add_scalar('val/loss_fake', avg_loss[6], it)
        writer.add_scalar('val/loss_surf', avg_loss[7], it)
        writer.flush()
        return avg_loss

    # -------------------------
    # train loop (resume-safe) + best.pt
    # -------------------------
    try:
        model.train()
        for it in range(int(start_it), int(config.train.max_iters) + 1):
            try:
                train(it)
            except RuntimeError as e:
                logger.error('Runtime Error ' + str(e))
                if _is_oom(e) and args.device.startswith("cuda"):
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

            if it % config.train.val_freq == 0 or it == config.train.max_iters:
                avg_loss = validate(it)

                # save regular checkpoint
                ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
                torch.save({
                    'config': config,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'iteration': it,
                    'best_val': float(best_val),
                    'best_it': int(best_it),
                }, ckpt_path)

                # save best.pt (by val loss)
                cur_val = float(avg_loss[0])
                if np.isfinite(cur_val) and (cur_val < best_val):
                    best_val = cur_val
                    best_it = int(it)
                    best_out = os.path.join(ckpt_dir, 'best.pt')
                    torch.save({
                        'config': config,
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'iteration': it,
                        'best_val': float(best_val),
                        'best_it': int(best_it),
                    }, best_out)
                    logger.info(f"[Best] update best.pt @it={best_it} best_val={best_val:.6f}")

                model.train()

    except KeyboardInterrupt:
        logger.info('Terminating...')
