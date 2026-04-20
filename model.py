import torch
import torch.nn as nn
import torch.nn.functional as F
from prunable_nn import PrunableLinear

class PrunableMLP(nn.Module):
    def __init__(
        self, input_dim=3 * 32 * 32, num_classes=10, hidden_dims=None, dropout=0.2
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512, 256]
        dims = [input_dim] + hidden_dims + [num_classes]
        self.layers = nn.ModuleList([
            PrunableLinear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(dim) for dim in hidden_dims])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.norms[i](x)
                x = F.relu(x)
                x = self.dropout(x)
        return x

    def get_all_gates(self):
        # Returns all sigmoid-transformed gates as one detached CPU tensor.
        gates = []
        for layer in self.layers:
            if isinstance(layer, PrunableLinear):
                gates.append(torch.sigmoid(layer.gate_scores).detach().cpu().flatten())
        return torch.cat(gates)

    def sparsity_loss(self):
        return sum(layer.gates().sum() for layer in self.layers)
