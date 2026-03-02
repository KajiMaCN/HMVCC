import argparse
import os
from dataclasses import dataclass
from typing import Dict, Any, Iterable


DATASET_HP_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "ncRNADrug": {
        "dim": 256,
        "n_layers": 1,
        "dropout": 0.38510025422937066,
        "lr": 0.0013966555911246192,
        "wd": 4.636072638183381e-05,
        "neg_ratio": 1,
        "n_clusters": 16,
        "cluster_dim": 64,
        "lambda_align": 0.02269555397886748,
        "align_temp": 0.11483886643553606,
        "align_batch_nodes": 2048,
        "align_w_ntxent": 1.6868767153303483,
        "align_w_supcon": 0.40639565967049934,
        "trainable_base": 1,
    },
    "NoncoRNA": {
        "dim": 256,
        "n_layers": 1,
        "dropout": 0.35334161308092904,
        "lr": 0.0006118053041797357,
        "wd": 1.3469836356979558e-05,
        "neg_ratio": 1,
        "n_clusters": 128,
        "cluster_dim": 64,
        "lambda_align": 0.0176758800880015,
        "align_temp": 0.1799966323435375,
        "align_batch_nodes": 512,
        "align_w_ntxent": 0.7840659633957777,
        "align_w_supcon": 0.7404608975945299,
        "trainable_base": 0,
    },
}


@dataclass
class DatasetPaths:
    dataset_root: str
    triples_csv: str
    nc_list_csv: str
    nc_emb_npy: str
    nc_mask_npy: str
    drug_list_csv: str
    drug_text_npy: str
    drug_text_mask_npy: str
    drug_ecfp_npy: str
    drug_ecfp_mask_npy: str
    disease_list_csv: str
    disease_text_npy: str
    disease_text_mask_npy: str
    disease_struct_npy: str
    disease_struct_mask_npy: str


def build_dataset_paths(dataset: str, dataset_root: str = None) -> DatasetPaths:
    if dataset_root:
        root = os.path.normpath(dataset_root)
    else:
        root = os.path.normpath(os.path.join("Datasets", dataset))
    return DatasetPaths(
        dataset_root=root,
        triples_csv=os.path.join(root, "triples.csv"),
        nc_list_csv=os.path.join(root, "ncRNA", "unique_ncRNA.csv"),
        nc_emb_npy=os.path.join(root, "ncRNA", "ncRNA_rnafm_sequence_embeddings.npy"),
        nc_mask_npy=os.path.join(root, "ncRNA", "ncRNA_rnafm_sequence_mask.npy"),
        drug_list_csv=os.path.join(root, "drug", "unique_drug.csv"),
        drug_text_npy=os.path.join(root, "drug", "drug_pubmedbert_description.npy"),
        drug_text_mask_npy=os.path.join(root, "drug", "drug_pubmedbert_description_mask.npy"),
        drug_ecfp_npy=os.path.join(root, "drug", "drug_rdkit_ecfp_smiles.npy"),
        drug_ecfp_mask_npy=os.path.join(root, "drug", "drug_rdkit_ecfp_smiles_mask.npy"),
        disease_list_csv=os.path.join(root, "disease", "unique_disease_mesh.csv"),
        disease_text_npy=os.path.join(root, "disease", "mesh_disease_summary_pubmedbert.npy"),
        disease_text_mask_npy=os.path.join(root, "disease", "mesh_disease_summary_pubmedbert_mask.npy"),
        disease_struct_npy=os.path.join(root, "disease", "mesh_disease_structure_embeddings.npy"),
        disease_struct_mask_npy=os.path.join(root, "disease", "mesh_disease_structure_mask.npy"),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="ncRNADrug", choices=["ncRNADrug", "NoncoRNA"])
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs",
    )

    parser.add_argument("--kf", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--thresh", type=float, default=0.5)
    parser.add_argument("--batch_edge", type=int, default=20000)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-5)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--neg_ratio", type=int, default=1)

    parser.add_argument("--lambda_align", type=float, default=0.05)
    parser.add_argument("--align_temp", type=float, default=0.2)
    parser.add_argument("--align_batch_nodes", type=int, default=4096)
    parser.add_argument("--align_w_ntxent", type=float, default=1.0)
    parser.add_argument("--align_w_supcon", type=float, default=0.5)

    parser.add_argument("--n_clusters", type=int, default=64)
    parser.add_argument("--cluster_dim", type=int, default=32)
    parser.add_argument("--trainable_base", type=int, default=0)

    parser.add_argument("--optuna_trials", type=int, default=0)
    parser.add_argument("--optuna_sampler", type=str, default="tpe", choices=["tpe", "random"])
    parser.add_argument("--optuna_objective", type=str, default="composite", choices=["composite", "auc"])
    return parser


def apply_dataset_hparam_defaults(args, argv: Iterable[str]):
    defaults = DATASET_HP_DEFAULTS.get(args.dataset, {})
    provided = set()
    for tok in argv:
        if tok.startswith("--"):
            key = tok[2:].split("=")[0].replace("-", "_")
            provided.add(key)
    for key, value in defaults.items():
        if key not in provided:
            setattr(args, key, value)
    return args
