from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = (z1 @ z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
    return loss


def cluster_supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    z = F.normalize(z, dim=-1)
    sim = (z @ z.t()) / temperature
    batch_size = z.size(0)
    logits_mask = ~torch.eye(batch_size, dtype=torch.bool, device=z.device)
    sim_exp = torch.exp(sim) * logits_mask.float()
    losses = []
    for i in range(batch_size):
        li = labels[i]
        pos_mask = (labels == li) & logits_mask[i]
        pos_sum = sim_exp[i][pos_mask].sum()
        denom = sim_exp[i].sum()
        if pos_sum.item() > 0 and denom.item() > 0:
            losses.append(-torch.log(pos_sum / denom))
    if len(losses) == 0:
        return torch.tensor(0.0, device=z.device)
    return torch.stack(losses).mean()


class SingleModalClusterEncoder(nn.Module):
    def __init__(
        self,
        base_emb: np.ndarray,
        mask: np.ndarray,
        cluster_labels: np.ndarray,
        n_clusters_eff: int,
        out_dim: int,
        cluster_dim: int = 32,
        dropout: float = 0.1,
        trainable_base: bool = True,
    ):
        super().__init__()
        self.num = base_emb.shape[0]
        self.in_dim = base_emb.shape[1]
        self.emb = nn.Embedding.from_pretrained(torch.tensor(base_emb, dtype=torch.float32), freeze=not trainable_base)
        self.register_buffer("mask", torch.tensor(mask.reshape(-1), dtype=torch.float32))
        self.register_buffer("clabel", torch.tensor(cluster_labels.reshape(-1), dtype=torch.long))
        self.unknown_id = int(n_clusters_eff)
        self.cluster = nn.Embedding(n_clusters_eff + 1, cluster_dim)
        self.pad = nn.Parameter(torch.zeros(self.in_dim), requires_grad=True)
        self.proj = nn.Sequential(
            nn.Linear(self.in_dim + cluster_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, ids: torch.LongTensor) -> torch.Tensor:
        ids = ids.clamp(0, self.num - 1)
        x = self.emb(ids)
        m = self.mask[ids].unsqueeze(-1)
        x = x * m + self.pad.to(ids.device) * (1.0 - m)
        c = self.clabel[ids].clamp(0, self.unknown_id)
        cemb = self.cluster(c)
        return self.proj(torch.cat([x, cemb], dim=-1))


class TwoModalClusterEncoder(nn.Module):
    def __init__(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
        mask1: np.ndarray,
        mask2: np.ndarray,
        clabel1: np.ndarray,
        clabel2: np.ndarray,
        k1: int,
        k2: int,
        out_dim: int,
        cluster_dim: int = 32,
        dropout: float = 0.1,
        trainable_base: bool = True,
    ):
        super().__init__()
        self.num = emb1.shape[0]
        self.d1 = emb1.shape[1]
        self.d2 = emb2.shape[1]

        self.emb1 = nn.Embedding.from_pretrained(torch.tensor(emb1, dtype=torch.float32), freeze=not trainable_base)
        self.emb2 = nn.Embedding.from_pretrained(torch.tensor(emb2, dtype=torch.float32), freeze=not trainable_base)

        self.register_buffer("mask1", torch.tensor(mask1.reshape(-1), dtype=torch.float32))
        self.register_buffer("mask2", torch.tensor(mask2.reshape(-1), dtype=torch.float32))
        self.register_buffer("clabel1", torch.tensor(clabel1.reshape(-1), dtype=torch.long))
        self.register_buffer("clabel2", torch.tensor(clabel2.reshape(-1), dtype=torch.long))

        self.unknown1 = int(k1)
        self.unknown2 = int(k2)
        self.cluster1 = nn.Embedding(k1 + 1, cluster_dim)
        self.cluster2 = nn.Embedding(k2 + 1, cluster_dim)

        self.pad1 = nn.Parameter(torch.zeros(self.d1), requires_grad=True)
        self.pad2 = nn.Parameter(torch.zeros(self.d2), requires_grad=True)
        self.enc1 = nn.Sequential(
            nn.Linear(self.d1 + cluster_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )
        self.enc2 = nn.Sequential(
            nn.Linear(self.d2 + cluster_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )
        self.fuse_both = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )
        self.map1 = nn.Linear(out_dim, out_dim)
        self.map2 = nn.Linear(out_dim, out_dim)
        self.pad_f = nn.Parameter(torch.zeros(out_dim), requires_grad=True)

    def forward(self, ids: torch.LongTensor):
        dev = ids.device
        ids = ids.clamp(0, self.num - 1)

        x1 = self.emb1(ids)
        m1 = self.mask1[ids].unsqueeze(-1)
        x1 = x1 * m1 + self.pad1.to(dev) * (1.0 - m1)
        c1 = self.clabel1[ids].clamp(0, self.unknown1)
        z1 = self.enc1(torch.cat([x1, self.cluster1(c1)], dim=-1))

        x2 = self.emb2(ids)
        m2 = self.mask2[ids].unsqueeze(-1)
        x2 = x2 * m2 + self.pad2.to(dev) * (1.0 - m2)
        c2 = self.clabel2[ids].clamp(0, self.unknown2)
        z2 = self.enc2(torch.cat([x2, self.cluster2(c2)], dim=-1))

        has1 = (m1 > 0.5).float()
        has2 = (m2 > 0.5).float()
        both = has1 * has2
        only1 = has1 * (1.0 - has2)
        only2 = (1.0 - has1) * has2
        none = (1.0 - has1) * (1.0 - has2)
        fused = (
            both * self.fuse_both(torch.cat([z1, z2], dim=-1))
            + only1 * self.map1(z1)
            + only2 * self.map2(z2)
            + none * self.pad_f.to(dev)
        )
        valid_both = both.squeeze(-1)
        return fused, z1, z2, valid_both


class HyperGraphData:
    def __init__(self, num_nc: int, num_drug: int, num_dis: int, tri_train: List[Tuple[int, int, int]], device):
        self.num_nc = num_nc
        self.num_drug = num_drug
        self.num_dis = num_dis
        if len(tri_train) == 0:
            self.nc = torch.empty((0,), dtype=torch.long, device=device)
            self.dr = torch.empty((0,), dtype=torch.long, device=device)
            self.ds = torch.empty((0,), dtype=torch.long, device=device)
        else:
            self.nc = torch.tensor([t[0] for t in tri_train], dtype=torch.long, device=device)
            self.dr = torch.tensor([t[1] for t in tri_train], dtype=torch.long, device=device)
            self.ds = torch.tensor([t[2] for t in tri_train], dtype=torch.long, device=device)
        self.device = device


class HyperTriadConv(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.Wn = nn.Linear(dim, dim, bias=False)
        self.Wd = nn.Linear(dim, dim, bias=False)
        self.Ws = nn.Linear(dim, dim, bias=False)
        self.Un_self = nn.Linear(dim, dim)
        self.Ud_self = nn.Linear(dim, dim)
        self.Us_self = nn.Linear(dim, dim)
        self.Un_hyp = nn.Linear(dim, dim)
        self.Ud_hyp = nn.Linear(dim, dim)
        self.Us_hyp = nn.Linear(dim, dim)
        self.ln_n = nn.LayerNorm(dim)
        self.ln_d = nn.LayerNorm(dim)
        self.ln_s = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    @staticmethod
    def _mean_aggregate(num_nodes: int, idx: torch.Tensor, he: torch.Tensor) -> torch.Tensor:
        dev = he.device
        dim = he.size(-1)
        out = torch.zeros((num_nodes, dim), dtype=he.dtype, device=dev)
        cnt = torch.zeros((num_nodes,), dtype=he.dtype, device=dev)
        if idx.numel() == 0:
            return out
        out.index_add_(0, idx, he)
        cnt.index_add_(0, idx, torch.ones_like(idx, dtype=he.dtype))
        cnt = cnt.clamp(min=1.0).unsqueeze(-1)
        return out / cnt

    def forward(self, h_nc: torch.Tensor, h_dr: torch.Tensor, h_ds: torch.Tensor, hg: HyperGraphData):
        if hg.nc.numel() == 0:
            hn = self.ln_n(h_nc + self.act(self.Un_self(h_nc)))
            hd = self.ln_d(h_dr + self.act(self.Ud_self(h_dr)))
            hs = self.ln_s(h_ds + self.act(self.Us_self(h_ds)))
            return self.dropout(hn), self.dropout(hd), self.dropout(hs)
        he = (self.Wn(h_nc[hg.nc]) + self.Wd(h_dr[hg.dr]) + self.Ws(h_ds[hg.ds])) / 3.0
        agg_nc = self._mean_aggregate(hg.num_nc, hg.nc, he)
        agg_dr = self._mean_aggregate(hg.num_drug, hg.dr, he)
        agg_ds = self._mean_aggregate(hg.num_dis, hg.ds, he)
        hn = self.ln_n(h_nc + self.act(self.Un_self(h_nc) + self.Un_hyp(agg_nc)))
        hd = self.ln_d(h_dr + self.act(self.Ud_self(h_dr) + self.Ud_hyp(agg_dr)))
        hs = self.ln_s(h_ds + self.act(self.Us_self(h_ds) + self.Us_hyp(agg_ds)))
        return self.dropout(hn), self.dropout(hd), self.dropout(hs)


class PairGraphData:
    def __init__(self, num_nc: int, num_drug: int, num_dis: int, tri_train: List[Tuple[int, int, int]], device):
        self.num_nc = num_nc
        self.num_drug = num_drug
        self.num_dis = num_dis
        self.device = device
        nc_dr_set: Set[Tuple[int, int]] = set()
        dr_ds_set: Set[Tuple[int, int]] = set()
        nc_ds_set: Set[Tuple[int, int]] = set()
        for n, d, s in tri_train:
            nc_dr_set.add((n, d))
            dr_ds_set.add((d, s))
            nc_ds_set.add((n, s))
        self.nc_dr_src, self.nc_dr_dst = self._to_tensors(nc_dr_set, device)
        self.dr_ds_src, self.dr_ds_dst = self._to_tensors(dr_ds_set, device)
        self.nc_ds_src, self.nc_ds_dst = self._to_tensors(nc_ds_set, device)

    @staticmethod
    def _to_tensors(pairs: Set[Tuple[int, int]], device):
        if len(pairs) == 0:
            return torch.empty((0,), dtype=torch.long, device=device), torch.empty((0,), dtype=torch.long, device=device)
        src = torch.tensor([a for (a, _) in pairs], dtype=torch.long, device=device)
        dst = torch.tensor([b for (_, b) in pairs], dtype=torch.long, device=device)
        return src, dst


class BipartiteMeanConv(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.W_src = nn.Linear(dim, dim, bias=False)
        self.W_dst = nn.Linear(dim, dim, bias=False)
        self.U_src_self = nn.Linear(dim, dim)
        self.U_dst_self = nn.Linear(dim, dim)
        self.U_src_nei = nn.Linear(dim, dim)
        self.U_dst_nei = nn.Linear(dim, dim)
        self.ln_src = nn.LayerNorm(dim)
        self.ln_dst = nn.LayerNorm(dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _mean_agg(num_nodes: int, idx: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        dev = msg.device
        dim = msg.size(-1)
        out = torch.zeros((num_nodes, dim), dtype=msg.dtype, device=dev)
        cnt = torch.zeros((num_nodes,), dtype=msg.dtype, device=dev)
        if idx.numel() == 0:
            return out
        out.index_add_(0, idx, msg)
        cnt.index_add_(0, idx, torch.ones_like(idx, dtype=msg.dtype))
        return out / cnt.clamp(min=1.0).unsqueeze(-1)

    def forward(
        self,
        h_src: torch.Tensor,
        h_dst: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        num_src: int,
        num_dst: int,
    ):
        if src_idx.numel() == 0:
            h_src2 = self.ln_src(h_src + self.act(self.U_src_self(h_src)))
            h_dst2 = self.ln_dst(h_dst + self.act(self.U_dst_self(h_dst)))
            return self.drop(h_src2), self.drop(h_dst2)
        msg_to_dst = self.W_src(h_src[src_idx])
        agg_dst = self._mean_agg(num_dst, dst_idx, msg_to_dst)
        msg_to_src = self.W_dst(h_dst[dst_idx])
        agg_src = self._mean_agg(num_src, src_idx, msg_to_src)
        h_src2 = self.ln_src(h_src + self.act(self.U_src_self(h_src) + self.U_src_nei(agg_src)))
        h_dst2 = self.ln_dst(h_dst + self.act(self.U_dst_self(h_dst) + self.U_dst_nei(agg_dst)))
        return self.drop(h_src2), self.drop(h_dst2)


class GatedSoftmaxFusion(nn.Module):
    def __init__(self, dim: int, n_views: int, dropout: float = 0.1):
        super().__init__()
        self.n_views = n_views
        self.scorer = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1, bias=False))
        self.proj = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n_views)])
        self.drop = nn.Dropout(dropout)

    def forward(self, views: List[torch.Tensor]) -> torch.Tensor:
        assert len(views) == self.n_views
        stack = torch.stack(views, dim=1)
        scores = self.scorer(stack).squeeze(-1)
        alpha = torch.softmax(scores, dim=1)
        proj_views = [self.proj[i](views[i]) for i in range(self.n_views)]
        proj_stack = torch.stack(proj_views, dim=1)
        fused = torch.sum(alpha.unsqueeze(-1) * proj_stack, dim=1)
        return self.drop(fused)


class BilinearEdgeDecoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(dim, dim))
        nn.init.xavier_uniform_(self.W)

    def forward(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        return torch.sum((z_u @ self.W) * z_v, dim=-1)


def make_edge_head(dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(dim * 4, 256), nn.ReLU(), nn.Linear(256, 1))

