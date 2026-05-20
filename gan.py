import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import TrainConfig
from models import AmyData, Discriminator, Generator


def train_cgan(cfg: TrainConfig, data, load=False):
    """Train the conditional GAN."""
    cond_set = AmyData(data)
    real_set = AmyData(data)
    cond_loader = DataLoader(cond_set, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=0)
    real_loader = DataLoader(real_set, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=0)

    G = Generator(
        seq_len=cfg.seq_len,
        z_dim=cfg.z_dim,
        hidden=cfg.g_hidden,
        nonneg=cfg.nonneg,
        correct=cfg.nonneg_correct,
        temper=cfg.temper_softmax,
    ).to(cfg.device)
    D = Discriminator(seq_len=cfg.seq_len, hidden=cfg.d_hidden).to(cfg.device)

    if load:
        G.load_state_dict(torch.load("generator.pth"))
        D.load_state_dict(torch.load("discriminator.pth"))
        return G, D

    opt_g = torch.optim.Adam(G.parameters(), lr=cfg.g_lr, betas=cfg.betas, weight_decay=1e-4)
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg.d_lr, betas=cfg.betas, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    def real_label(bsz):
        high = 1.0 - cfg.label_smoothing if cfg.label_smoothing > 0 else 1.0
        return torch.full((bsz,), high, device=cfg.device)

    def fake_label(bsz):
        return torch.zeros(bsz, device=cfg.device)

    for epoch in range(1, cfg.epochs + 1):
        G.train()
        D.train()
        total_d, total_g = 0.0, 0.0

        freeze_D = (cfg.stop_d_after_epoch is not None) and (epoch > cfg.stop_d_after_epoch)
        if freeze_D:
            for p in D.parameters():
                p.requires_grad_(False)

        for cond, real in zip(cond_loader, real_loader):
            cond = cond.to(cfg.device)
            real = real.to(cfg.device)
            real = real + torch.randn_like(real) * cfg.real_noise_sigma
            random_temper = torch.empty(real.shape[0]).uniform_(1, 2).to(cfg.device)
            bogus = torch.softmax(torch.randn_like(real) * random_temper.unsqueeze(1), dim=-1) * cfg.nonneg_correct + real
            bsz = cond.size(0)

            if not freeze_D:
                for _ in range(cfg.d_updates_per_step):
                    z = torch.randn(bsz, cfg.z_dim, device=cfg.device)
                    with torch.no_grad():
                        fake = G(z, cond)

                    D_real = D(real)
                    D_fake = D(fake)
                    D_bogus = D(bogus)

                    loss_d_real = bce(D_real, real_label(bsz))
                    loss_d_fake = bce(D_fake, fake_label(bsz))
                    loss_d_bogus = bce(D_bogus, fake_label(bsz))
                    loss_d = 0.5 * loss_d_real + 0.25 * (loss_d_fake + loss_d_bogus)

                    opt_d.zero_grad(set_to_none=True)
                    loss_d.backward()
                    if cfg.grad_clip:
                        torch.nn.utils.clip_grad_norm_(D.parameters(), cfg.grad_clip)
                    opt_d.step()

            z = torch.randn(bsz, cfg.z_dim, device=cfg.device)
            fake, delta = G.forward(z, cond, return_delta=True)
            D_fake = D(fake)

            def sum_not_too_small_loss(y, tau=1.0):
                s = y.sum(dim=-1)
                return torch.relu(tau - s).pow(2).mean()

            if cfg.nonneg == "leaky_relu" or cfg.nonneg == "relu":
                loss_g = bce(D_fake, real_label(bsz)) + cfg.relu_restrict * sum_not_too_small_loss(
                    delta,
                    cfg.nonneg_correct,
                )
            else:
                loss_g = bce(D_fake, real_label(bsz))

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(G.parameters(), cfg.grad_clip)
            opt_g.step()

            total_d += loss_d.item() * bsz
            total_g += loss_g.item() * bsz

        n = len(cond_loader.dataset) // cfg.batch_size * cfg.batch_size
        print(f"[Epoch {epoch:02d}] D_loss={total_d/n:.4f} | G_loss={total_g/n:.4f}")

    return G, D, total_d / n, total_g / n


@torch.no_grad()
def generate_future(G: Generator, cond_batch: torch.Tensor, n_samples: int = 1, z_dim: int = 68, device=None):
    """Generate future feature vectors for a conditioning batch."""
    device = device or next(G.parameters()).device
    cond_batch = cond_batch.to(device)
    outs = []
    for _ in range(n_samples):
        z = torch.randn(cond_batch.size(0), z_dim, device=device)
        x_fake = G(z, cond_batch, return_delta=False)
        outs.append(x_fake)
    return outs


def build_knn_tensor(X_train_tensor, k):
    """Build a k-nearest-neighbor tensor."""
    dists = torch.cdist(X_train_tensor, X_train_tensor, p=2)
    _, knn_indices = torch.topk(dists, k=k + 1, largest=False)
    return X_train_tensor[knn_indices]
