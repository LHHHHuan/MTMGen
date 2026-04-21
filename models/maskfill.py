import torch
import torch.nn as nn
from torch.nn import Module
from torch.nn import functional as F

from .encoders import get_encoder_vn
from .fields import get_field_vn
from .common import *
from .embedding import AtomEmbedding
from .frontier import FrontierLayerVN
from .position import PositionPredictor
from utils.misc import unique


class MaskFillModelVN(Module):
    """
    Main mask-fill model with vector-neuron representations.
    Supports optional pocket-conditioned feature fusion.
    """

    def __init__(self, config, num_classes, num_bond_types, protein_atom_feature_dim, ligand_atom_feature_dim):
        super().__init__()
        self.config = config
        self.num_bond_types = num_bond_types

        self.emb_dim = [config.hidden_channels, config.hidden_channels_vec]
        self.protein_atom_emb = AtomEmbedding(protein_atom_feature_dim, 1, *self.emb_dim)
        self.ligand_atom_emb = AtomEmbedding(ligand_atom_feature_dim, 1, *self.emb_dim)

        self.encoder = get_encoder_vn(config.encoder)
        in_sca, in_vec = self.encoder.out_sca, self.encoder.out_vec
        self._in_sca, self._in_vec = int(in_sca), int(in_vec)

        self.field = get_field_vn(
            config.field,
            num_classes=num_classes,
            num_bond_types=num_bond_types,
            in_sca=in_sca,
            in_vec=in_vec
        )

        self.frontier_pred = FrontierLayerVN(
            in_sca=in_sca,
            in_vec=in_vec,
            hidden_dim_sca=128,
            hidden_dim_vec=32
        )

        self.pos_predictor = PositionPredictor(
            in_sca=in_sca,
            in_vec=in_vec,
            num_filters=[config.position.num_filters] * 2,
            n_component=config.position.n_component
        )

        self.smooth_cross_entropy = SmoothCrossEntropyLoss(reduction='mean', smoothing=0.1)
        self.bceloss_with_logits = nn.BCEWithLogitsLoss()

        # Flag indicating whether this model supports pocket-conditioned fusion.
        self.supports_pocket_cond = True

        fusion_cfg = getattr(config, "fusion", None)
        self.fusion_strength_default = float(getattr(fusion_cfg, "strength", 1.0)) if fusion_cfg is not None else 1.0
        hidden = int(getattr(fusion_cfg, "hidden", 256)) if fusion_cfg is not None else 256

        # Pocket embedding dimension is scalar channels plus vector channels
        # after reducing vector features to norms.
        self.pocket_emb_dim = self._in_sca + self._in_vec

        # Output layout:
        # - scalar scale
        # - scalar shift
        # - optional vector scale
        out_dim = 2 * self._in_sca + (self._in_vec if self._in_vec > 0 else 0)

        # These parameters are only used when pocket_cond is provided.
        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.pocket_emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    # =========================
    # Contrastive / embedding utilities
    # =========================
    def _node_attr_to_tensor(self, node_attr):
        """
        Convert node attributes into a pure tensor of shape [N, D].

        Supported formats:
        - (scalar, vector)
        - dict with keys such as 'sca' and 'vec'
        - object with attributes .sca and .vec
        - already a tensor

        Vector features are reduced to norms before concatenation.
        """
        if isinstance(node_attr, (tuple, list)) and len(node_attr) == 2:
            h_sca, h_vec = node_attr
            if h_vec is not None and torch.is_tensor(h_vec) and h_vec.dim() >= 2:
                if h_vec.size(-1) == 3:
                    h_vec_n = torch.linalg.norm(h_vec, dim=-1)
                elif h_vec.size(-2) == 3:
                    h_vec_n = torch.linalg.norm(h_vec, dim=-2)
                else:
                    h_vec_n = h_vec.flatten(1)
                return torch.cat([h_sca, h_vec_n], dim=-1)
            return h_sca

        if isinstance(node_attr, dict):
            h_sca = node_attr.get("sca", None)
            h_vec = node_attr.get("vec", None)
            if h_sca is None:
                for v in node_attr.values():
                    if torch.is_tensor(v):
                        return v
                raise ValueError("node_attr dict has no tensor fields.")
            if h_vec is not None and torch.is_tensor(h_vec) and h_vec.dim() >= 2:
                if h_vec.size(-1) == 3:
                    h_vec_n = torch.linalg.norm(h_vec, dim=-1)
                elif h_vec.size(-2) == 3:
                    h_vec_n = torch.linalg.norm(h_vec, dim=-2)
                else:
                    h_vec_n = h_vec.flatten(1)
                return torch.cat([h_sca, h_vec_n], dim=-1)
            return h_sca

        if hasattr(node_attr, "sca") and hasattr(node_attr, "vec"):
            h_sca, h_vec = node_attr.sca, node_attr.vec
            if h_vec is not None and torch.is_tensor(h_vec) and h_vec.dim() >= 2:
                if h_vec.size(-1) == 3:
                    h_vec_n = torch.linalg.norm(h_vec, dim=-1)
                elif h_vec.size(-2) == 3:
                    h_vec_n = torch.linalg.norm(h_vec, dim=-2)
                else:
                    h_vec_n = h_vec.flatten(1)
                return torch.cat([h_sca, h_vec_n], dim=-1)
            return h_sca

        if torch.is_tensor(node_attr):
            return node_attr

        raise TypeError(f"Unsupported node_attr type: {type(node_attr)}")

    def _scatter_mean(self, x, index, dim_size: int):
        """
        Compute mean pooling with explicit index_add for compatibility.
        """
        index = index.long()
        out = x.new_zeros((dim_size, x.size(-1)))
        out.index_add_(0, index, x)
        cnt = x.new_zeros((dim_size, 1))
        ones = x.new_ones((x.size(0), 1))
        cnt.index_add_(0, index, ones)
        return out / cnt.clamp_min(1.0)

    def _apply_pocket_condition(self, h_compose, compose_batch_index, pocket_cond, cond_strength=None):
        """
        Fuse a per-graph pocket condition vector into compose features.

        Args:
            h_compose:
                Compose node features in (scalar, vector) form.
            compose_batch_index:
                Batch index for compose nodes. If invalid, defaults to all zeros.
            pocket_cond:
                Pocket condition tensor with shape [B, D] or [D].
                D must match in_sca + in_vec.
            cond_strength:
                Fusion strength. If None, use the default configured strength.

        Returns:
            Conditioned compose features in (scalar, vector) form.
        """
        if pocket_cond is None:
            return h_compose

        if cond_strength is None:
            cond_strength = self.fusion_strength_default
        cond_strength = float(cond_strength)
        if cond_strength == 0.0:
            return h_compose

        if isinstance(h_compose, (tuple, list)) and len(h_compose) == 2:
            h_sca, h_vec = h_compose
        elif hasattr(h_compose, "sca") and hasattr(h_compose, "vec"):
            h_sca, h_vec = h_compose.sca, h_compose.vec
        else:
            return h_compose

        device = h_sca.device
        N = h_sca.size(0)

        if compose_batch_index is None or (not torch.is_tensor(compose_batch_index)) or compose_batch_index.numel() != N:
            compose_batch_index = torch.zeros((N,), dtype=torch.long, device=device)
        else:
            compose_batch_index = compose_batch_index.to(device).long()

        if pocket_cond.dim() == 1:
            pocket_cond = pocket_cond.unsqueeze(0)
        pocket_cond = pocket_cond.to(device)

        B = int(compose_batch_index.max().item()) + 1 if compose_batch_index.numel() > 0 else pocket_cond.size(0)
        if pocket_cond.size(0) == 1 and B > 1:
            pocket_cond = pocket_cond.repeat(B, 1)

        # Skip conditioning if the input dimension does not match.
        if pocket_cond.size(-1) != self.pocket_emb_dim:
            return (h_sca, h_vec)

        g = self.fusion_mlp(pocket_cond)
        in_sca = self._in_sca
        scale_s = torch.tanh(g[:, :in_sca])
        shift_s = g[:, in_sca:2 * in_sca]

        h_sca = h_sca * (1.0 + cond_strength * scale_s[compose_batch_index]) + cond_strength * shift_s[compose_batch_index]

        if (h_vec is not None) and torch.is_tensor(h_vec) and (self._in_vec > 0) and (g.size(-1) > 2 * in_sca):
            s_vec = torch.tanh(g[:, 2 * in_sca:])
            h_vec = h_vec * (1.0 + cond_strength * s_vec[compose_batch_index].unsqueeze(-1))

        return (h_sca, h_vec)

    @torch.no_grad()
    def get_pocket_embedding(
        self,
        compose_feature,
        compose_pos,
        idx_protein,
        compose_knn_edge_index,
        compose_knn_edge_feature,
        batch_index,
        idx_ligand=None,
        pool="mean",
    ):
        """
        Compute one pocket embedding per graph.

        The returned embedding has shape [B, D], where
        D = in_sca + in_vec, with vector channels converted to norms.
        """
        device = compose_pos.device
        if idx_ligand is None:
            idx_ligand = torch.empty(0, dtype=torch.long, device=device)
        if idx_protein is None:
            idx_protein = torch.empty(0, dtype=torch.long, device=device)

        if batch_index is None or (not torch.is_tensor(batch_index)) or batch_index.numel() != compose_pos.size(0):
            batch_index = torch.zeros((compose_pos.size(0),), dtype=torch.long, device=device)
        else:
            batch_index = batch_index.to(device).long()

        h_compose = embed_compose(
            compose_feature, compose_pos, idx_ligand, idx_protein,
            self.ligand_atom_emb, self.protein_atom_emb, self.emb_dim
        )
        h_compose = self.encoder(
            node_attr=h_compose,
            pos=compose_pos,
            edge_index=compose_knn_edge_index,
            edge_feature=compose_knn_edge_feature,
        )

        h_node = self._node_attr_to_tensor(h_compose)

        # Pool only protein nodes if protein indices are provided.
        if idx_protein.numel() == 0:
            mask = torch.ones((h_node.size(0),), dtype=torch.bool, device=device)
        else:
            mask = torch.zeros((h_node.size(0),), dtype=torch.bool, device=device)
            mask[idx_protein.long()] = True

        h_p = h_node[mask]
        b_p = batch_index[mask].long()

        B = int(batch_index.max().item()) + 1 if batch_index.numel() > 0 else 1
        if pool == "mean":
            z = self._scatter_mean(h_p, b_p, dim_size=B)
        else:
            z = self._scatter_mean(h_p, b_p, dim_size=B)
        return z

    # =========================
    # Sampling
    # =========================
    def sample_init(
        self,
        compose_feature,
        compose_pos,
        idx_protein,
        compose_knn_edge_index,
        compose_knn_edge_feature,
        n_samples_pos=-1,
        n_samples_atom=-1,
        pocket_cond=None,
        compose_batch_index=None,
        cond_strength=None,
    ):
        """
        Initial sampling step when there is no ligand context yet.
        """
        idx_ligand = torch.empty(0).to(idx_protein)
        focal_resutls = self.sample_focal(
            compose_feature, compose_pos, idx_ligand, idx_protein,
            compose_knn_edge_index, compose_knn_edge_feature,
            pocket_cond=pocket_cond,
            compose_batch_index=compose_batch_index,
            cond_strength=cond_strength,
        )
        if focal_resutls[0]:
            has_frontier, idx_frontier, p_frontier, idx_focal_in_compose, p_focal, h_compose = focal_resutls
            pos_generated, pdf_pos, idx_parent, abs_pos_mu, pos_sigma, pos_pi = self.sample_position(
                h_compose, compose_pos, idx_focal_in_compose, n_samples=n_samples_pos,
            )
            idx_focal_in_compose, p_focal = idx_focal_in_compose[idx_parent], p_focal[idx_parent]
            element_pred, element_prob, has_atom_prob, idx_parent = self.sample_init_element(
                pos_generated, h_compose, compose_pos, n_samples=n_samples_atom
            )
            pos_generated, pdf_pos, idx_focal_in_compose, p_focal = (
                pos_generated[idx_parent], pdf_pos[idx_parent], idx_focal_in_compose[idx_parent], p_focal[idx_parent]
            )
            return (
                has_frontier, idx_frontier, p_frontier,
                idx_focal_in_compose, p_focal,
                pos_generated, pdf_pos, abs_pos_mu, pos_sigma, pos_pi,
                element_pred, element_prob, has_atom_prob,
            )
        else:
            return (False,)

    def sample(
        self,
        compose_feature,
        compose_pos,
        idx_ligand,
        idx_protein,
        compose_knn_edge_index,
        compose_knn_edge_feature,
        ligand_context_bond_index,
        ligand_context_bond_type,
        n_samples_pos=-1,
        n_samples_atom=-1,
        frontier_threshold=0,
        pocket_cond=None,
        compose_batch_index=None,
        cond_strength=None,
    ):
        """
        Sampling step with an existing ligand context.
        """
        focal_resutls = self.sample_focal(
            compose_feature, compose_pos, idx_ligand, idx_protein,
            compose_knn_edge_index, compose_knn_edge_feature,
            frontier_threshold=frontier_threshold,
            pocket_cond=pocket_cond,
            compose_batch_index=compose_batch_index,
            cond_strength=cond_strength,
        )
        if focal_resutls[0]:
            has_frontier, idx_frontier, p_frontier, idx_focal_in_compose, p_focal, h_compose = focal_resutls
            pos_generated, pdf_pos, idx_parent, abs_pos_mu, pos_sigma, pos_pi = self.sample_position(
                h_compose, compose_pos, idx_focal_in_compose, n_samples=n_samples_pos
            )
            idx_focal_in_compose, p_focal = idx_focal_in_compose[idx_parent], p_focal[idx_parent]
            element_pred, element_prob, has_atom_prob, idx_parent, bond_index, bond_type, bond_prob = self.sample_element_and_bond(
                pos_generated, h_compose, compose_pos, idx_ligand,
                ligand_context_bond_index, ligand_context_bond_type,
                n_samples=n_samples_atom
            )
            pos_generated, pdf_pos, idx_focal_in_compose, p_focal = (
                pos_generated[idx_parent], pdf_pos[idx_parent], idx_focal_in_compose[idx_parent], p_focal[idx_parent]
            )
            return (
                has_frontier, idx_frontier, p_frontier,
                idx_focal_in_compose, p_focal,
                pos_generated, pdf_pos, abs_pos_mu, pos_sigma, pos_pi,
                element_pred, element_prob, has_atom_prob,
                bond_index, bond_type, bond_prob
            )
        else:
            return (False,)

    def sample_focal(
        self,
        compose_feature,
        compose_pos,
        idx_ligand,
        idx_protein,
        compose_knn_edge_index,
        compose_knn_edge_feature,
        n_samples=-1,
        frontier_threshold=0,
        pocket_cond=None,
        compose_batch_index=None,
        cond_strength=None,
    ):
        """
        Predict focal/frontier nodes for the next atom placement.
        """
        h_compose = embed_compose(
            compose_feature, compose_pos, idx_ligand, idx_protein,
            self.ligand_atom_emb, self.protein_atom_emb, self.emb_dim
        )
        h_compose = self.encoder(
            node_attr=h_compose,
            pos=compose_pos,
            edge_index=compose_knn_edge_index,
            edge_feature=compose_knn_edge_feature,
        )

        # Optional crossdock <- redock fusion.
        h_compose = self._apply_pocket_condition(h_compose, compose_batch_index, pocket_cond, cond_strength)

        if len(idx_ligand) == 0:
            idx_ligand = idx_protein

        y_frontier_pred = self.frontier_pred(
            h_compose,
            idx_ligand,
        )[:, 0]

        ind_frontier = (y_frontier_pred > frontier_threshold)
        has_frontier = torch.sum(ind_frontier) > 0
        frontier_scale = 1

        if has_frontier:
            idx_frontier = idx_ligand[ind_frontier]
            p_frontier = torch.sigmoid(y_frontier_pred[ind_frontier])
            if n_samples > 0:
                p_frontier_in_compose = torch.zeros(len(compose_pos), dtype=torch.float32, device=compose_pos.device)
                p_frontier_in_compose_sf = torch.zeros_like(p_frontier_in_compose)
                p_frontier_in_compose_sf[idx_frontier] = F.softmax(p_frontier / frontier_scale, dim=0)
                p_frontier_in_compose[idx_frontier] = p_frontier
                idx_focal_in_compose = p_frontier_in_compose_sf.multinomial(num_samples=n_samples, replacement=True)
                p_focal = p_frontier_in_compose[idx_focal_in_compose]
            else:
                idx_focal_in_compose = torch.nonzero(ind_frontier)[:, 0]
                p_focal = p_frontier

            return (has_frontier, idx_frontier, p_frontier, idx_focal_in_compose, p_focal, h_compose)
        else:
            return (has_frontier, h_compose)

    def sample_position(self, h_compose, compose_pos, idx_focal_in_compose, n_samples=-1):
        """
        Predict candidate positions from focal nodes using the MDN position head.
        """
        n_focals = len(idx_focal_in_compose)
        relative_pos_mu, abs_pos_mu, pos_sigma, pos_pi = self.pos_predictor(
            h_compose,
            idx_focal_in_compose,
            compose_pos,
        )
        if n_samples < 0:
            pos_generated = self.pos_predictor.get_maximum(abs_pos_mu, pos_sigma, pos_pi)
            n_candidate_samples = pos_generated.size(1)
            pos_generated = torch.reshape(pos_generated, [-1, 3])
            pdf_pos = self.pos_predictor.get_mdn_probability(
                mu=torch.repeat_interleave(abs_pos_mu, repeats=n_candidate_samples, dim=0),
                sigma=torch.repeat_interleave(pos_sigma, repeats=n_candidate_samples, dim=0),
                pi=torch.repeat_interleave(pos_pi, repeats=n_candidate_samples, dim=0),
                pos_target=pos_generated
            )
            idx_parent = torch.repeat_interleave(
                torch.arange(n_focals, device=compose_pos.device),
                repeats=n_candidate_samples,
                dim=0
            )
            return (pos_generated, pdf_pos, idx_parent, abs_pos_mu, pos_sigma, pos_pi)

        # Keep the original behavior: the n_samples > 0 branch is not implemented.
        return (None, None, None, abs_pos_mu, pos_sigma, pos_pi)

    def sample_element_and_bond(
        self,
        pos_generated,
        h_compose,
        compose_pos,
        idx_ligand,
        ligand_bond_index,
        ligand_bond_type,
        n_samples
    ):
        """
        Predict atom types and bond types for generated positions.
        """
        device = pos_generated.device
        n_query = len(pos_generated)
        n_context = len(idx_ligand)
        y_query_pred, edge_pred = self.query_position(
            pos_query=pos_generated,
            h_compose=h_compose,
            compose_pos=compose_pos,
            idx_ligand=idx_ligand,
            ligand_bond_index=ligand_bond_index,
            ligand_bond_type=ligand_bond_type
        )

        if n_samples < 0:
            has_atom_prob = 1 - 1 / (1 + torch.exp(y_query_pred).sum(-1))
            y_query_pred = F.softmax(y_query_pred, dim=-1)
            element_pred = y_query_pred.argmax(dim=-1)
            element_prob = y_query_pred[torch.arange(len(y_query_pred), device=device), element_pred]
            idx_parent = torch.arange(n_query, device=device)
        else:
            has_atom_prob = (1 - 1 / (1 + torch.exp(y_query_pred).sum(-1)))
            has_atom_prob = torch.repeat_interleave(has_atom_prob, n_samples, dim=0)
            y_query_pred = F.softmax(y_query_pred, dim=-1)
            element_pred = y_query_pred.multinomial(n_samples, replacement=True).reshape(-1)
            idx_parent = torch.repeat_interleave(torch.arange(n_query, device=device), n_samples, dim=0)
            element_prob = y_query_pred[idx_parent, element_pred]

        if n_samples < 0:
            all_edge_type = torch.argmax(edge_pred, dim=-1)
            bond_index = torch.stack(torch.where(all_edge_type > 0), dim=0)
            bond_type = all_edge_type[bond_index[0], bond_index[1]]
            bond_prob = F.softmax(edge_pred, dim=-1)[bond_index[0], bond_index[1], bond_type]
        else:
            edge_pred = F.softmax(edge_pred, dim=-1)
            edge_pred_flat = edge_pred.reshape([n_query * n_context, -1])
            all_edge_type = edge_pred_flat.multinomial(n_samples, replacement=True)
            all_edge_type = all_edge_type.reshape([n_query, n_context, n_samples])
            all_edge_type = all_edge_type.transpose(1, 2)
            all_edge_type = all_edge_type.reshape([n_query * n_samples, n_context])

            id_element_and_bond = torch.cat([idx_parent.unsqueeze(-1), element_pred.unsqueeze(-1), all_edge_type], dim=1)
            id_element_and_bond, index_unique = unique(id_element_and_bond, dim=0)

            element_pred = element_pred[index_unique]
            element_prob = element_prob[index_unique]
            has_atom_prob = has_atom_prob[index_unique]
            idx_parent = idx_parent[index_unique]

            all_edge_type = all_edge_type[index_unique]
            bond_index = torch.stack(torch.where(all_edge_type > 0), dim=0)
            bond_type = all_edge_type[bond_index[0], bond_index[1]]
            bond_prob = edge_pred[idx_parent[bond_index[0]], bond_index[1], bond_type]

        return (element_pred, element_prob, has_atom_prob, idx_parent, bond_index, bond_type, bond_prob)

    def sample_init_element(self, pos_generated, h_compose, compose_pos, n_samples):
        """
        Predict atom types for the initial sampling stage.
        """
        device = pos_generated.device
        n_query = len(pos_generated)
        query_compose_knn_edge_index = knn(x=compose_pos, y=pos_generated, k=self.config.field.knn, num_workers=16)
        y_query_pred, _ = self.field(
            pos_query=pos_generated,
            edge_index_query=[],
            pos_compose=compose_pos,
            node_attr_compose=h_compose,
            edge_index_q_cps_knn=query_compose_knn_edge_index,
        )
        if n_samples < 0:
            has_atom_prob = 1 - 1 / (1 + torch.exp(y_query_pred).sum(-1))
            y_query_pred = F.softmax(y_query_pred, dim=-1)
            element_pred = y_query_pred.argmax(dim=-1)
            element_prob = y_query_pred[torch.arange(len(y_query_pred), device=device), element_pred]
            idx_parent = torch.arange(n_query, device=device)
        else:
            has_atom_prob = (1 - 1 / (1 + torch.exp(y_query_pred).sum(-1)))
            has_atom_prob = torch.repeat_interleave(has_atom_prob, n_samples, dim=0)
            y_query_pred = F.softmax(y_query_pred, dim=-1)
            element_pred = y_query_pred.multinomial(n_samples, replacement=True).reshape(-1)
            idx_parent = torch.repeat_interleave(torch.arange(n_query, device=device), n_samples, dim=0)
            element_prob = y_query_pred[idx_parent, element_pred]
            identifier = torch.stack([idx_parent, element_pred], dim=1)
            identifier, index_unique = unique(identifier, dim=0)
            element_pred = element_pred[index_unique]
            element_prob = element_prob[index_unique]
            has_atom_prob = has_atom_prob[index_unique]
            idx_parent = idx_parent[index_unique]

        return (element_pred, element_prob, has_atom_prob, idx_parent)

    # =========================
    # Training loss
    # =========================
    def get_loss(
        self,
        pos_real, y_real, pos_fake,
        index_real_cps_edge_for_atten, tri_edge_index, tri_edge_feat,
        edge_index_real, edge_label,
        compose_feature, compose_pos, idx_ligand, idx_protein,
        y_frontier,
        idx_focal, pos_generate,
        idx_protein_all_mask, y_protein_frontier,
        compose_knn_edge_index, compose_knn_edge_feature,
        real_compose_knn_edge_index, fake_compose_knn_edge_index,
        pocket_cond=None,
        compose_batch_index=None,
        cond_strength=None,
    ):
        """
        Compute the full training loss, including frontier, position,
        class, edge, energy, and protein-surface terms.
        """
        h_compose = embed_compose(
            compose_feature, compose_pos, idx_ligand, idx_protein,
            self.ligand_atom_emb, self.protein_atom_emb, self.emb_dim
        )
        h_compose = self.encoder(
            node_attr=h_compose,
            pos=compose_pos,
            edge_index=compose_knn_edge_index,
            edge_feature=compose_knn_edge_feature,
        )

        # Optional crossdock <- redock fusion.
        h_compose = self._apply_pocket_condition(h_compose, compose_batch_index, pocket_cond, cond_strength)

        y_protein_frontier_pred = self.frontier_pred(
            h_compose,
            idx_protein_all_mask
        )

        y_frontier_pred = self.frontier_pred(
            h_compose,
            idx_ligand,
        )

        relative_pos_mu, abs_pos_mu, pos_sigma, pos_pi = self.pos_predictor(
            h_compose,
            idx_focal,
            compose_pos,
        )

        y_real_pred, edge_pred = self.field(
            pos_query=pos_real,
            edge_index_query=edge_index_real,
            pos_compose=compose_pos,
            node_attr_compose=h_compose,
            edge_index_q_cps_knn=real_compose_knn_edge_index,
            index_real_cps_edge_for_atten=index_real_cps_edge_for_atten,
            tri_edge_index=tri_edge_index,
            tri_edge_feat=tri_edge_feat
        )

        y_fake_pred, _ = self.field(
            pos_query=pos_fake,
            edge_index_query=[],
            pos_compose=compose_pos,
            node_attr_compose=h_compose,
            edge_index_q_cps_knn=fake_compose_knn_edge_index,
        )

        loss_surf = F.binary_cross_entropy_with_logits(
            input=y_protein_frontier_pred,
            target=y_protein_frontier.view(-1, 1).float()
        ).clamp_max(10.)

        loss_frontier = F.binary_cross_entropy_with_logits(
            input=y_frontier_pred,
            target=y_frontier.view(-1, 1).float()
        ).clamp_max(10.)

        loss_pos = -torch.log(
            self.pos_predictor.get_mdn_probability(abs_pos_mu, pos_sigma, pos_pi, pos_generate) + 1e-16
        ).mean().clamp_max(10.)

        loss_cls = self.smooth_cross_entropy(y_real_pred, y_real.argmax(-1)).clamp_max(10.)
        loss_edge = F.cross_entropy(edge_pred, edge_label).clamp_max(10.)

        energy_real = -1 * torch.logsumexp(y_real_pred, dim=-1)
        energy_fake = -1 * torch.logsumexp(y_fake_pred, dim=-1)
        energy_real = torch.clamp_max(energy_real, 40)
        energy_fake = torch.clamp_min(energy_fake, -40)

        loss_real = self.bceloss_with_logits(-energy_real, torch.ones_like(energy_real)).clamp_max(10.)
        loss_fake = self.bceloss_with_logits(-energy_fake, torch.zeros_like(energy_fake)).clamp_max(10.)

        loss = (
            torch.nan_to_num(loss_frontier)
            + torch.nan_to_num(loss_pos)
            + torch.nan_to_num(loss_cls)
            + torch.nan_to_num(loss_edge)
            + torch.nan_to_num(loss_real)
            + torch.nan_to_num(loss_fake)
            + torch.nan_to_num(loss_surf)
        )

        return loss, loss_frontier, loss_pos, loss_cls, loss_edge, loss_real, loss_fake, torch.nan_to_num(loss_surf)

    # =========================
    # Query helpers
    # =========================
    def query_position(self, pos_query, h_compose, compose_pos, idx_ligand, ligand_bond_index, ligand_bond_type):
        """
        Query atom and bond predictions for a set of candidate positions.
        """
        device = pos_query.device

        edge_index_query = torch.stack(
            torch.meshgrid(
                torch.arange(len(pos_query), dtype=torch.int64, device=device),
                torch.arange(len(idx_ligand), dtype=torch.int64, device=device),
                indexing='ij'
            ),
            dim=0
        ).reshape(2, -1)

        query_compose_knn_edge_index = knn(x=compose_pos, y=pos_query, k=self.config.field.knn, num_workers=16)
        index_real_cps_edge_for_atten, tri_edge_index, tri_edge_feat = self.get_tri_edges(
            edge_index_query=edge_index_query,
            pos_query=pos_query,
            idx_ligand=idx_ligand,
            ligand_bond_index=ligand_bond_index,
            ligand_bond_type=ligand_bond_type
        )

        y_real_pred, edge_pred = self.field(
            pos_query=pos_query,
            edge_index_query=edge_index_query,
            pos_compose=compose_pos,
            node_attr_compose=h_compose,
            edge_index_q_cps_knn=query_compose_knn_edge_index,
            index_real_cps_edge_for_atten=index_real_cps_edge_for_atten,
            tri_edge_index=tri_edge_index,
            tri_edge_feat=tri_edge_feat
        )
        edge_pred = edge_pred.reshape(len(pos_query), len(idx_ligand), self.num_bond_types + 1)
        return y_real_pred, edge_pred

    def get_tri_edges(self, edge_index_query, pos_query, idx_ligand, ligand_bond_index, ligand_bond_type):
        """
        Build triangle-edge features used by the edge-attention mechanism.
        """
        device = pos_query.device
        row, col = edge_index_query
        acc_num_edges = 0
        index_real_cps_edge_i_list, index_real_cps_edge_j_list = [], []

        for node in torch.arange(pos_query.size(0), device=device):
            num_edges = (row == node).sum()
            index_edge_i = torch.arange(num_edges, dtype=torch.long, device=device) + acc_num_edges
            index_edge_i, index_edge_j = torch.meshgrid(index_edge_i, index_edge_i, indexing='ij')
            index_edge_i, index_edge_j = index_edge_i.flatten(), index_edge_j.flatten()
            index_real_cps_edge_i_list.append(index_edge_i)
            index_real_cps_edge_j_list.append(index_edge_j)
            acc_num_edges += int(num_edges.item())

        index_real_cps_edge_i = torch.cat(index_real_cps_edge_i_list, dim=0)
        index_real_cps_edge_j = torch.cat(index_real_cps_edge_j_list, dim=0)

        node_a_cps_tri_edge = col[index_real_cps_edge_i]
        node_b_cps_tri_edge = col[index_real_cps_edge_j]

        n_context = len(idx_ligand)
        ligand_bond_index = ligand_bond_index.to(device)
        ligand_bond_type = ligand_bond_type.to(device)

        adj_mat = (torch.zeros([n_context, n_context], dtype=torch.long, device=device)
                   - torch.eye(n_context, dtype=torch.long, device=device))
        adj_mat[ligand_bond_index[0], ligand_bond_index[1]] = ligand_bond_type

        tri_edge_type = adj_mat[node_a_cps_tri_edge, node_b_cps_tri_edge]
        tri_edge_feat = (tri_edge_type.view([-1, 1]) == torch.tensor([[-1, 0, 1, 2, 3]], device=device)).long()

        index_real_cps_edge_for_atten = torch.stack([index_real_cps_edge_i, index_real_cps_edge_j], dim=0)
        tri_edge_index = torch.stack([node_a_cps_tri_edge, node_b_cps_tri_edge], dim=0)
        return index_real_cps_edge_for_atten, tri_edge_index, tri_edge_feat
