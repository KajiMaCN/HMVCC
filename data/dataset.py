from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from config import DatasetPaths
from utils.logger import Logger


def _align_entity(
    logger: Logger,
    entity_name: str,
    names: List[str],
    arrays: List[np.ndarray],
) -> Tuple[List[str], List[np.ndarray]]:
    sizes = [len(names)] + [arr.shape[0] for arr in arrays]
    min_len = int(min(sizes))
    max_len = int(max(sizes))
    if min_len != max_len:
        logger.info(f"[Warn] {entity_name} rows mismatch {sizes}, truncating all to {min_len}.")
    names_aligned = names[:min_len]
    arrays_aligned = [arr[:min_len] for arr in arrays]
    return names_aligned, arrays_aligned


def run_kmeans_labels(
    emb: np.ndarray,
    mask: np.ndarray,
    n_clusters: int,
    seed: int,
    batch_size: int = 4096,
) -> Tuple[np.ndarray, int]:
    n_rows = emb.shape[0]
    mask = mask.astype(np.float32).reshape(-1)
    valid_idx = np.where(mask > 0.5)[0]
    if len(valid_idx) == 0:
        return np.full((n_rows,), fill_value=0, dtype=np.int64), 1

    k_eff = int(min(max(2, n_clusters), len(valid_idx)))
    x = emb[valid_idx]
    km = MiniBatchKMeans(
        n_clusters=k_eff,
        random_state=seed,
        batch_size=min(batch_size, max(256, len(valid_idx))),
        n_init="auto",
    )
    km.fit(x)
    labels = np.full((n_rows,), fill_value=k_eff, dtype=np.int64)
    labels_valid = km.predict(x).astype(np.int64)
    labels[valid_idx] = labels_valid
    return labels, k_eff


@dataclass
class DataBundle:
    num_nc: int
    num_drug: int
    num_dis: int
    nc_emb: np.ndarray
    nc_mask: np.ndarray
    drug_text: np.ndarray
    drug_ecfp: np.ndarray
    drug_text_mask: np.ndarray
    drug_ecfp_mask: np.ndarray
    dis_text: np.ndarray
    dis_struct: np.ndarray
    dis_text_mask: np.ndarray
    dis_struct_mask: np.ndarray
    triads_pos: List[Tuple[int, int, int]]
    edges_nc_dr_all: List[Tuple[int, int]]
    pos_set_nc_dr_all: Set[Tuple[int, int]]


def load_data_and_prepare(
    logger: Logger,
    n_clusters: int,
    seed: int,
    paths: DatasetPaths,
) -> Tuple[DataBundle, Dict[str, np.ndarray]]:
    df = pd.read_csv(paths.triples_csv)
    need_cols = ["ncRNA_Name", "Drug_Name", "Disease", "Effect"]
    for col in need_cols:
        if col not in df.columns:
            raise ValueError(f"missing column: {col}")
    df = df[df["Effect"].isin(["resistant", "sensitive"])].dropna().reset_index(drop=True)
    logger.info(f"valid triads rows: {len(df)}")

    nc_emb = np.load(paths.nc_emb_npy)
    nc_mask = np.load(paths.nc_mask_npy)
    nc_list = pd.read_csv(paths.nc_list_csv)["ncRNA_Name"].tolist()
    nc_list, (nc_emb, nc_mask) = _align_entity(logger, "ncRNA", nc_list, [nc_emb, nc_mask])
    nc2id = {name: i for i, name in enumerate(nc_list)}
    num_nc = len(nc_list)

    drug_text = np.load(paths.drug_text_npy)
    drug_ecfp = np.load(paths.drug_ecfp_npy)
    drug_text_mask = np.load(paths.drug_text_mask_npy)
    drug_ecfp_mask = np.load(paths.drug_ecfp_mask_npy)
    drug_list = pd.read_csv(paths.drug_list_csv)["Drug_Name"].tolist()
    drug_list, (drug_text, drug_ecfp, drug_text_mask, drug_ecfp_mask) = _align_entity(
        logger, "drug", drug_list, [drug_text, drug_ecfp, drug_text_mask, drug_ecfp_mask]
    )
    drug2id = {name: i for i, name in enumerate(drug_list)}
    num_drug = len(drug_list)

    dis_text = np.load(paths.disease_text_npy)
    dis_struct = np.load(paths.disease_struct_npy)
    dis_text_mask = np.load(paths.disease_text_mask_npy)
    dis_struct_mask = np.load(paths.disease_struct_mask_npy)
    disease_list = pd.read_csv(paths.disease_list_csv)["Disease"].tolist()
    disease_list, (dis_text, dis_struct, dis_text_mask, dis_struct_mask) = _align_entity(
        logger, "disease", disease_list, [dis_text, dis_struct, dis_text_mask, dis_struct_mask]
    )
    disease2id = {name: i for i, name in enumerate(disease_list)}
    num_dis = len(disease_list)

    logger.info("[Clustering] MiniBatchKMeans on each modality ...")
    nc_clabel, nc_k = run_kmeans_labels(nc_emb, nc_mask, n_clusters, seed=seed + 11)
    dr_clabel_text, dr_kt = run_kmeans_labels(drug_text, drug_text_mask, n_clusters, seed=seed + 21)
    dr_clabel_ecfp, dr_ke = run_kmeans_labels(drug_ecfp, drug_ecfp_mask, n_clusters, seed=seed + 22)
    ds_clabel_text, ds_kt = run_kmeans_labels(dis_text, dis_text_mask, n_clusters, seed=seed + 31)
    ds_clabel_struct, ds_ks = run_kmeans_labels(dis_struct, dis_struct_mask, n_clusters, seed=seed + 32)
    logger.info(f"  ncRNA: K={nc_k}")
    logger.info(f"  drug : K_text={dr_kt}, K_ecfp={dr_ke}")
    logger.info(f"  dis  : K_text={ds_kt}, K_struct={ds_ks}")

    triads_pos: List[Tuple[int, int, int]] = []
    edges_nc_dr_all: Set[Tuple[int, int]] = set()
    for _, row in df.iterrows():
        n_name = row["ncRNA_Name"]
        d_name = row["Drug_Name"]
        s_name = row["Disease"]
        if n_name not in nc2id or d_name not in drug2id or s_name not in disease2id:
            continue
        n_id = nc2id[n_name]
        d_id = drug2id[d_name]
        s_id = disease2id[s_name]
        triads_pos.append((n_id, d_id, s_id))
        edges_nc_dr_all.add((n_id, d_id))

    edges_nc_dr_list = list(edges_nc_dr_all)
    pos_set_nc_dr_all = set(edges_nc_dr_list)
    logger.info(f"positive triads count: {len(triads_pos)}")
    logger.info(f"global ncRNA-drug positive edges: {len(edges_nc_dr_list)}")

    bundle = DataBundle(
        num_nc=num_nc,
        num_drug=num_drug,
        num_dis=num_dis,
        nc_emb=nc_emb,
        nc_mask=nc_mask,
        drug_text=drug_text,
        drug_ecfp=drug_ecfp,
        drug_text_mask=drug_text_mask,
        drug_ecfp_mask=drug_ecfp_mask,
        dis_text=dis_text,
        dis_struct=dis_struct,
        dis_text_mask=dis_text_mask,
        dis_struct_mask=dis_struct_mask,
        triads_pos=triads_pos,
        edges_nc_dr_all=edges_nc_dr_list,
        pos_set_nc_dr_all=pos_set_nc_dr_all,
    )
    clabels = dict(
        nc_clabel=nc_clabel,
        nc_K=nc_k,
        dr_clabel_text=dr_clabel_text,
        dr_Kt=dr_kt,
        dr_clabel_ecfp=dr_clabel_ecfp,
        dr_Ke=dr_ke,
        ds_clabel_text=ds_clabel_text,
        ds_Kt=ds_kt,
        ds_clabel_struct=ds_clabel_struct,
        ds_Ks=ds_ks,
    )
    return bundle, clabels
