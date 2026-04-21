import torch
import torch.nn.functional as F
from torch.nn import Module, Linear, LeakyReLU
import numpy as np
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from math import pi as PI

EPS = 1e-6


class MessageModule(Module):
    """
    Message passing module that combines node and edge scalar-vector features.
    """

    def __init__(self, node_sca, node_vec, edge_sca, edge_vec, out_sca, out_vec, cutoff=10.):
        super().__init__()
        hid_sca, hid_vec = edge_sca, edge_vec
        self.cutoff = cutoff

        self.node_gvlinear = GVLinear(node_sca, node_vec, out_sca, out_vec)
        self.edge_gvp = GVPerceptronVN(edge_sca, edge_vec, hid_sca, hid_vec)

        self.sca_linear = Linear(hid_sca, out_sca)
        self.e2n_linear = Linear(hid_sca, out_vec)
        self.n2e_linear = Linear(out_sca, out_vec)
        self.edge_vnlinear = VNLinear(hid_vec, out_vec)

        self.out_gvlienar = GVLinear(out_sca, out_vec, out_sca, out_vec)

    def forward(self, node_features, edge_features, edge_index_node, dist_ij=None, annealing=False):
        """
        Compute messages from node and edge features.

        Args:
            node_features: Tuple of node scalar and vector features.
            edge_features: Tuple of edge scalar and vector features.
            edge_index_node: Indices selecting source nodes for edges.
            dist_ij: Pairwise distances for optional cutoff annealing.
            annealing: Whether to apply cosine cutoff scaling.

        Returns:
            Updated scalar and vector messages.
        """
        node_scalar, node_vector = self.node_gvlinear(node_features)
        node_scalar, node_vector = node_scalar[edge_index_node], node_vector[edge_index_node]
        edge_scalar, edge_vector = self.edge_gvp(edge_features)

        y_scalar = node_scalar * self.sca_linear(edge_scalar)
        y_node_vector = self.e2n_linear(edge_scalar).unsqueeze(-1) * node_vector
        y_edge_vector = self.n2e_linear(node_scalar).unsqueeze(-1) * self.edge_vnlinear(edge_vector)
        y_vector = y_node_vector + y_edge_vector

        output = self.out_gvlienar((y_scalar, y_vector))

        if annealing:
            C = 0.5 * (torch.cos(dist_ij * PI / self.cutoff) + 1.0)
            C = C * (dist_ij <= self.cutoff) * (dist_ij >= 0.0)
            output = [output[0] * C.view(-1, 1), output[1] * C.view(-1, 1, 1)]
        return output


class GVPerceptronVN(Module):
    """
    Scalar-vector perceptron block with separate scalar and vector activations.
    """

    def __init__(self, in_scalar, in_vector, out_scalar, out_vector):
        super().__init__()
        self.gv_linear = GVLinear(in_scalar, in_vector, out_scalar, out_vector)
        self.act_sca = LeakyReLU()
        self.act_vec = VNLeakyReLU(out_vector)

    def forward(self, x):
        """
        Apply linear projection followed by scalar and vector nonlinearities.
        """
        sca, vec = self.gv_linear(x)
        vec = self.act_vec(vec)
        sca = self.act_sca(sca)
        return sca, vec


class GVLinear(Module):
    """
    Linear block for jointly transforming scalar and vector features.
    """

    def __init__(self, in_scalar, in_vector, out_scalar, out_vector):
        super().__init__()
        dim_hid = max(in_vector, out_vector)

        self.lin_vector = VNLinear(in_vector, dim_hid, bias=False)
        self.lin_vector2 = VNLinear(dim_hid, out_vector, bias=False)

        self.scalar_to_vector_gates = Linear(out_scalar, out_vector)
        self.lin_scalar = Linear(in_scalar + dim_hid, out_scalar, bias=False)

    def forward(self, features):
        """
        Transform scalar and vector inputs jointly.

        Args:
            features: Tuple of (scalar_features, vector_features).

        Returns:
            Tuple of transformed (scalar_features, vector_features).
        """
        feat_scalar, feat_vector = features
        feat_vector_inter = self.lin_vector(feat_vector)
        feat_vector_norm = torch.norm(feat_vector_inter, p=2, dim=-1)
        feat_scalar_cat = torch.cat([feat_vector_norm, feat_scalar], dim=-1)

        out_scalar = self.lin_scalar(feat_scalar_cat)
        out_vector = self.lin_vector2(feat_vector_inter)

        gating = torch.sigmoid(self.scalar_to_vector_gates(out_scalar)).unsqueeze(dim=-1)
        out_vector = gating * out_vector
        return out_scalar, out_vector


class VNLinear(nn.Module):
    """
    Linear layer operating on vector-neuron features.
    """

    def __init__(self, in_channels, out_channels, *args, **kwargs):
        super(VNLinear, self).__init__()
        self.map_to_feat = nn.Linear(in_channels, out_channels, *args, **kwargs)

    def forward(self, x):
        """
        Apply a linear mapping on the feature dimension of vector inputs.

        Args:
            x: Vector features with shape [..., N_feat, 3].

        Returns:
            Transformed vector features.
        """
        x_out = self.map_to_feat(x.transpose(-2, -1)).transpose(-2, -1)
        return x_out


class VNLeakyReLU(nn.Module):
    """
    LeakyReLU-style nonlinearity for vector-neuron features.
    """

    def __init__(self, in_channels, share_nonlinearity=False, negative_slope=0.01):
        super(VNLeakyReLU, self).__init__()
        if share_nonlinearity is True:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, in_channels, bias=False)
        self.negative_slope = negative_slope

    def forward(self, x):
        """
        Apply vector-valued leaky nonlinearity.

        Args:
            x: Vector features with shape [..., N_feat, 3].

        Returns:
            Activated vector features.
        """
        d = self.map_to_dir(x.transpose(-2, -1)).transpose(-2, -1)
        dotprod = (x * d).sum(-1, keepdim=True)
        mask = (dotprod >= 0).to(x.dtype)
        d_norm_sq = (d * d).sum(-1, keepdim=True)
        x_out = (
            self.negative_slope * x +
            (1 - self.negative_slope) * (mask * x + (1 - mask) * (x - (dotprod / (d_norm_sq + EPS)) * d))
        )
        return x_out


def mean_pool(x, dim=-1, keepdim=False):
    """
    Compute the mean along a given dimension.
    """
    return x.mean(dim=dim, keepdim=keepdim)
