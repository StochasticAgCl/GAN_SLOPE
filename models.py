import torch
import torch.nn as nn
from entmax import Sparsemax
from torch.utils.data import Dataset


class AmyData(Dataset):
    """Tensor dataset wrapper for amyloid feature matrices."""

    def __init__(self, data):
        self.data = torch.tensor(data, dtype=torch.float)

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        return self.data[idx]


class Generator(nn.Module):
    """Generate a non-negative amyloid delta and return the future sample."""

    def __init__(
        self,
        seq_len: int,
        z_dim: int = 68,
        hidden: int = 256,
        nonneg: str = "softmax",
        correct: float = 3.4,
        temper: float = 2,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.z_dim = z_dim
        self.nonneg = nonneg
        self.correct = correct
        self.temper = nn.Parameter(torch.tensor(temper, dtype=torch.float32), requires_grad=False)
        in_dim = seq_len + z_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(hidden, seq_len),
        )
        self.sparse_layer = Sparsemax(dim=-1)
        if nonneg not in (
            "softplus",
            "relu",
            "sigmoid",
            "softmax",
            "sparsemax",
            "gelu_sum",
            "sumfix",
            "leaky_relu",
        ):
            raise ValueError(
                "nonneg must be 'softplus', 'relu', 'sigmoid', 'softmax', "
                "'sparsemax', 'gelu_sum', 'sumfix', or 'leaky_relu'"
            )

    def forward(self, z, x_cond, return_delta=False):
        h = torch.cat([x_cond, z], dim=1)
        delta = self.net(h)
        if self.nonneg == "sigmoid":
            delta = torch.nn.functional.sigmoid(delta) * self.correct
        elif self.nonneg == "softplus":
            delta = torch.nn.functional.softplus(delta) * self.correct
        elif self.nonneg == "softmax":
            delta = torch.nn.functional.softmax(delta * self.temper, dim=-1) * self.correct
        elif self.nonneg == "sparsemax":
            delta = self.sparse_layer(delta) * self.correct
        elif self.nonneg == "gelu_sum":
            delta = gelu_sum(delta) * self.correct
        elif self.nonneg == "sumfix":
            delta = sumfix(delta) * self.correct
        elif self.nonneg == "leaky_relu":
            delta = torch.nn.functional.leaky_relu(delta)
        else:
            delta = torch.relu(delta)

        x_fake = x_cond + delta
        return (x_fake, delta) if return_delta else x_fake


class Discriminator(nn.Module):
    """Score a candidate future amyloid vector."""

    def __init__(self, seq_len: int, hidden: int = 256, dropout=0.1):
        super().__init__()
        in_dim = seq_len
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_candidate):
        h = x_candidate
        logit = self.net(h)
        return logit.squeeze(1)


def sumfix(x, C=1, dim=-1):
    n = x.size(dim)
    return x - x.mean(dim, keepdim=True) + C / n


def gelu_sum(x, C=1, dim=-1):
    h = torch.nn.functional.gelu(x)
    return sumfix(h, C, dim)

