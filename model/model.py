from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from model.components import (
    BilinearEdgeDecoder,
    BipartiteMeanConv,
    GatedSoftmaxFusion,
    HyperGraphData,
    HyperTriadConv,
    PairGraphData,
    SingleModalClusterEncoder,
    TwoModalClusterEncoder,
    cluster_supcon_loss,
    make_edge_head,
    nt_xent_loss,
)


class NcDrOnlyClusterHyperModel(nn.Module):
    def __init__(
        self,
        nc_emb,
        nc_mask,
        nc_clabel,
        nc_k,
        drug_text,
        drug_ecfp,
        drug_text_mask,
        drug_ecfp_mask,
        dr_clabel_text,
        dr_clabel_ecfp,
        dr_kt,
        dr_ke,
        dis_text,
        dis_struct,
        dis_text_mask,
        dis_struct_mask,
        ds_clabel_text,
        ds_clabel_struct,
        ds_kt,
        ds_ks,
        num_nc: int,
        num_drug: int,
        num_dis: int,
        dim: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
        cluster_dim: int = 32,
        trainable_base: bool = True,
    ):
        super().__init__()
        self.num_nc = num_nc
        self.num_drug = num_drug
        self.num_dis = num_dis

        self.enc_nc = SingleModalClusterEncoder(
            nc_emb, nc_mask, nc_clabel, nc_k, out_dim=dim, cluster_dim=cluster_dim, dropout=dropout, trainable_base=trainable_base
        )
        self.enc_dr = TwoModalClusterEncoder(
            drug_text,
            drug_ecfp,
            drug_text_mask,
            drug_ecfp_mask,
            dr_clabel_text,
            dr_clabel_ecfp,
            dr_kt,
            dr_ke,
            out_dim=dim,
            cluster_dim=cluster_dim,
            dropout=dropout,
            trainable_base=trainable_base,
        )
        self.enc_ds = TwoModalClusterEncoder(
            dis_text,
            dis_struct,
            dis_text_mask,
            dis_struct_mask,
            ds_clabel_text,
            ds_clabel_struct,
            ds_kt,
            ds_ks,
            out_dim=dim,
            cluster_dim=cluster_dim,
            dropout=dropout,
            trainable_base=trainable_base,
        )

        self.hyper_layers = nn.ModuleList([HyperTriadConv(dim=dim, dropout=dropout) for _ in range(n_layers)])
        self.nc_dr_layers = nn.ModuleList([BipartiteMeanConv(dim=dim, dropout=dropout) for _ in range(n_layers)])
        self.dr_ds_layers = nn.ModuleList([BipartiteMeanConv(dim=dim, dropout=dropout) for _ in range(n_layers)])
        self.nc_ds_layers = nn.ModuleList([BipartiteMeanConv(dim=dim, dropout=dropout) for _ in range(n_layers)])
        self.fuse_nc = GatedSoftmaxFusion(dim=dim, n_views=4, dropout=dropout)
        self.fuse_dr = GatedSoftmaxFusion(dim=dim, n_views=4, dropout=dropout)
        self.fuse_ds = GatedSoftmaxFusion(dim=dim, n_views=4, dropout=dropout)
        self.head_nc_dr = make_edge_head(dim)
        self.bilin_nc_dr = BilinearEdgeDecoder(dim)
        self.alpha_nc_dr = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("drug_text_cluster", torch.tensor(dr_clabel_text.reshape(-1), dtype=torch.long))

    def forward(self, hg: HyperGraphData, pg: PairGraphData) -> Dict[str, torch.Tensor]:
        dev = next(self.parameters()).device
        nc_ids = torch.arange(self.num_nc, device=dev)
        dr_ids = torch.arange(self.num_drug, device=dev)
        ds_ids = torch.arange(self.num_dis, device=dev)

        z_nc0 = self.enc_nc(nc_ids)
        z_dr0, z_dr_m1, z_dr_m2, dr_both = self.enc_dr(dr_ids)
        z_ds0, _, _, _ = self.enc_ds(ds_ids)

        h_n_h, h_d_h, h_s_h = z_nc0, z_dr0, z_ds0
        for layer in self.hyper_layers:
            h_n_h, h_d_h, h_s_h = layer(h_n_h, h_d_h, h_s_h, hg)

        h_n_nd, h_d_nd = z_nc0, z_dr0
        for layer in self.nc_dr_layers:
            h_n_nd, h_d_nd = layer(h_n_nd, h_d_nd, pg.nc_dr_src, pg.nc_dr_dst, num_src=pg.num_nc, num_dst=pg.num_drug)

        h_d_ds, h_s_ds = z_dr0, z_ds0
        for layer in self.dr_ds_layers:
            h_d_ds, h_s_ds = layer(h_d_ds, h_s_ds, pg.dr_ds_src, pg.dr_ds_dst, num_src=pg.num_drug, num_dst=pg.num_dis)

        h_n_ns, h_s_ns = z_nc0, z_ds0
        for layer in self.nc_ds_layers:
            h_n_ns, h_s_ns = layer(h_n_ns, h_s_ns, pg.nc_ds_src, pg.nc_ds_dst, num_src=pg.num_nc, num_dst=pg.num_dis)

        h_nc = self.fuse_nc([h_n_h, h_n_nd, h_n_ns, z_nc0])
        h_dr = self.fuse_dr([h_d_h, h_d_nd, h_d_ds, z_dr0])
        h_ds = self.fuse_ds([h_s_h, h_s_ds, h_s_ns, z_ds0])
        return {
            "ncRNA": h_nc,
            "drug": h_dr,
            "disease": h_ds,
            "_drug_m1": z_dr_m1,
            "_drug_m2": z_dr_m2,
            "_drug_both": dr_both,
            "_drug_pre": z_dr0,
        }

    def edge_logits_nc_dr(self, h: Dict[str, torch.Tensor], edges: List[Tuple[int, int]]) -> torch.Tensor:
        dev = next(self.parameters()).device
        if len(edges) == 0:
            return torch.empty((0,), dtype=torch.float32, device=dev)
        a = torch.tensor([e[0] for e in edges], dtype=torch.long, device=dev)
        b = torch.tensor([e[1] for e in edges], dtype=torch.long, device=dev)
        z1, z2 = h["ncRNA"][a], h["drug"][b]
        alpha = torch.sigmoid(self.alpha_nc_dr)
        feat = torch.cat([z1, z2, torch.abs(z1 - z2), z1 * z2], dim=-1)
        score_mlp = self.head_nc_dr(feat).squeeze(-1)
        score_bilin = self.bilin_nc_dr(z1, z2)
        return alpha * score_bilin + (1.0 - alpha) * score_mlp

    def contrastive_alignment_loss_drug_only(
        self,
        h: Dict[str, torch.Tensor],
        train_drug_mask: torch.Tensor,
        max_nodes: int,
        temperature: float,
        w_ntxent: float,
        w_supcon: float,
    ) -> torch.Tensor:
        dev = next(self.parameters()).device
        loss = torch.tensor(0.0, device=dev)
        both = h["_drug_both"] > 0.5
        valid = both & train_drug_mask.to(dev)
        idx = torch.where(valid)[0]
        if idx.numel() > 1:
            if idx.numel() > max_nodes:
                perm = torch.randperm(idx.numel(), device=dev)[:max_nodes]
                idx = idx[perm]
            z1 = h["_drug_m1"][idx]
            z2 = h["_drug_m2"][idx]
            loss = loss + w_ntxent * nt_xent_loss(z1, z2, temperature=temperature)
            z_pre = h["_drug_pre"][idx]
            lab = self.drug_text_cluster[idx].to(dev)
            loss = loss + w_supcon * cluster_supcon_loss(z_pre, lab, temperature=temperature)
        return loss
