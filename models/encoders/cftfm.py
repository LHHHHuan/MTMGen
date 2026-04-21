import torch
from torch.nn import Module, ModuleList, LeakyReLU, LayerNorm
from torch_scatter import scatter_sum
from math import pi as PI

from models.common import GaussianSmearing, EdgeExpansion
from models.invariant import GVLinear, VNLeakyReLU, MessageModule


class CFTransformerEncoderVN(Module):
    """
    Continuous-filter transformer encoder with vector-neuron features.
    """

    def __init__(
        self,
        hidden_channels=[256, 64],
        edge_channels=64,
        num_edge_types=4,
        key_channels=128,
        num_heads=4,
        num_interactions=6,
        k=32,
        cutoff=10.0,
    ):
        super().__init__()

        self.hidden_channels = hidden_channels
        self.edge_channels = edge_channels
        self.key_channels = key_channels
        self.num_heads = num_heads
        self.num_interactions = num_interactions
        self.k = k
        self.cutoff = cutoff

        self.interactions = ModuleList()
        for _ in range(num_interactions):
            block = AttentionInteractionBlockVN(
                hidden_channels=hidden_channels,
                edge_channels=edge_channels,
                num_edge_types=num_edge_types,
                key_channels=key_channels,
                num_heads=num_heads,
                cutoff=cutoff,
            )
            self.interactions.append(block)

    @property
    def out_sca(self):
        """Return the output scalar channel dimension."""
        return self.hidden_channels[0]

    @property
    def out_vec(self):
        """Return the output vector channel dimension."""
        return self.hidden_channels[1]

    def forward(self, node_attr, pos, edge_index, edge_feature):
        """
        Run stacked interaction blocks over node features.

        Args:
            node_attr: Tuple of scalar and vector node features.
            pos: Node coordinates.
            edge_index: Edge index tensor of shape (2, E).
            edge_feature: Edge feature tensor.

        Returns:
            Updated scalar and vector node features.
        """
        edge_vector = pos[edge_index[0]] - pos[edge_index[1]]

        h = list(node_attr)
        for interaction in self.interactions:
            delta_h = interaction(h, edge_index, edge_feature, edge_vector)
            h[0] = h[0] + delta_h[0]
            h[1] = h[1] + delta_h[1]
        return h


class AttentionInteractionBlockVN(Module):
    """
    Single interaction block for scalar-vector message passing.
    """

    def __init__(self, hidden_channels, edge_channels, num_edge_types, key_channels, num_heads=1, cutoff=10.0):
        super().__init__()
        self.num_heads = num_heads

        # Encode distance with Gaussian basis expansion.
        self.distance_expansion = GaussianSmearing(
            stop=cutoff,
            num_gaussians=edge_channels - num_edge_types,
        )

        # Encode edge directions or relative vectors.
        self.vector_expansion = EdgeExpansion(edge_channels)

        # Message passing module operating on scalar and vector channels.
        self.message_module = MessageModule(
            hidden_channels[0],
            hidden_channels[1],
            edge_channels,
            edge_channels,
            hidden_channels[0],
            hidden_channels[1],
            cutoff,
        )

        # Linear projection for the centroid node representation.
        self.centroid_lin = GVLinear(
            hidden_channels[0],
            hidden_channels[1],
            hidden_channels[0],
            hidden_channels[1],
        )

        self.act_sca = LeakyReLU()
        self.act_vec = VNLeakyReLU(hidden_channels[1])

        # Output transform after aggregation and normalization.
        self.out_transform = GVLinear(
            hidden_channels[0],
            hidden_channels[1],
            hidden_channels[0],
            hidden_channels[1],
        )

        self.layernorm_sca = LayerNorm([hidden_channels[0]])
        self.layernorm_vec = LayerNorm([hidden_channels[1], 3])

    def forward(self, x, edge_index, edge_feature, edge_vector):
        """
        Apply one interaction step.

        Args:
            x: Node features as (scalar, vector), where scalar has shape (N, C)
               and vector has shape (N, C, 3).
            edge_index: Edge index tensor of shape (2, E).
            edge_feature: Edge attributes.
            edge_vector: Relative edge vectors.

        Returns:
            Updated scalar and vector features.
        """
        scalar, vector = x
        N = scalar.size(0)
        row, col = edge_index

        # Build scalar and vector edge features from distances and directions.
        edge_dist = torch.norm(edge_vector, dim=-1, p=2)
        edge_sca_feat = torch.cat([self.distance_expansion(edge_dist), edge_feature], dim=-1)
        edge_vec_feat = self.vector_expansion(edge_vector)

        msg_j_sca, msg_j_vec = self.message_module(
            x,
            (edge_sca_feat, edge_vec_feat),
            col,
            edge_dist,
            annealing=True,
        )

        # Aggregate incoming messages to each destination node.
        aggr_msg_sca = scatter_sum(msg_j_sca, row, dim=0, dim_size=N)
        aggr_msg_vec = scatter_sum(msg_j_vec, row, dim=0, dim_size=N)

        x_out_sca, x_out_vec = self.centroid_lin(x)
        out_sca = x_out_sca + aggr_msg_sca
        out_vec = x_out_vec + aggr_msg_vec

        # Normalize scalar and vector channels separately.
        out_sca = self.layernorm_sca(out_sca)
        out_vec = self.layernorm_vec(out_vec)

        # Apply nonlinearities and final projection.
        out = self.out_transform((self.act_sca(out_sca), self.act_vec(out_vec)))
        return out
