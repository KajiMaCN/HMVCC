import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold

from data.dataset import DataBundle
from model.components import HyperGraphData, PairGraphData
from model.model import NcDrOnlyClusterHyperModel
from utils.common import GLOBAL_SEED, ensure_dir, sample_pos, split_train_val
from utils.logger import Logger


def _format_metrics(metrics: Dict[str, float]) -> str:
    keys = ["AUC", "AUPR", "ACC", "Precision", "Recall", "F1", "MCC"]
    return " | ".join([f"{k}={metrics[k]:.4f}" for k in keys])


def neg_sample_edges_nc_dr(
    n_neg: int,
    seed: int,
    pos_set: Set[Tuple[int, int]],
    num_nc: int,
    num_drug: int,
) -> List[Tuple[int, int]]:
    rng = np.random.RandomState(seed)
    neg = []
    tries = 0
    while len(neg) < n_neg:
        a = int(rng.randint(0, num_nc))
        b = int(rng.randint(0, num_drug))
        if (a, b) not in pos_set:
            neg.append((a, b))
        tries += 1
        if tries > n_neg * 250:
            break
    return neg


def metric_from_logits(
    logits_pos: torch.Tensor,
    logits_neg: torch.Tensor,
    thresh: float,
    logger: Optional[Logger] = None,
) -> Dict[str, float]:
    y_true = torch.cat([torch.ones_like(logits_pos), torch.zeros_like(logits_neg)], dim=0).detach().cpu().numpy()
    y_score = torch.sigmoid(torch.cat([logits_pos, logits_neg], dim=0)).detach().cpu().numpy()
    nan_cnt = int(np.isnan(y_score).sum())
    if nan_cnt > 0:
        if logger is not None:
            logger.info(f"[Warn] y_score contains NaN: {nan_cnt}, applying nan_to_num.")
        y_score = np.nan_to_num(y_score, nan=0.0, posinf=1.0, neginf=0.0)
    auc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else 0.0
    aupr = average_precision_score(y_true, y_score) if len(np.unique(y_true)) > 1 else 0.0
    y_pred = (y_score >= thresh).astype(np.int64)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0.0
    return {
        "AUC": float(auc),
        "AUPR": float(aupr),
        "ACC": float(acc),
        "Precision": float(prec),
        "Recall": float(rec),
        "F1": float(f1),
        "MCC": float(mcc),
    }


@torch.no_grad()
def eval_nc_dr(
    model,
    hypergraph,
    pairgraph,
    edges_pos: List[Tuple[int, int]],
    seed: int,
    pos_set_all: Set[Tuple[int, int]],
    num_nc: int,
    num_drug: int,
    neg_ratio: int,
    thresh: float,
    logger: Optional[Logger] = None,
    return_scores: bool = False,
):
    model.eval()
    h = model(hypergraph, pairgraph)
    n_pos = len(edges_pos)
    n_neg = n_pos * neg_ratio
    edges_neg = neg_sample_edges_nc_dr(n_neg, seed=seed, pos_set=pos_set_all, num_nc=num_nc, num_drug=num_drug)
    logits_pos = model.edge_logits_nc_dr(h, edges_pos)
    logits_neg = model.edge_logits_nc_dr(h, edges_neg)
    metrics = metric_from_logits(logits_pos, logits_neg, thresh=thresh, logger=logger)
    if not return_scores:
        return metrics
    y_true = torch.cat([torch.ones_like(logits_pos), torch.zeros_like(logits_neg)], dim=0).detach().cpu().numpy()
    y_score = torch.sigmoid(torch.cat([logits_pos, logits_neg], dim=0)).detach().cpu().numpy()
    y_score = np.nan_to_num(y_score, nan=0.0, posinf=1.0, neginf=0.0)
    return metrics, y_true, y_score


@dataclass
class HParams:
    lr: float
    wd: float
    dim: int
    dropout: float
    n_layers: int
    neg_ratio: int
    lambda_align: float
    align_temp: float
    align_batch_nodes: int
    align_w_ntxent: float
    align_w_supcon: float
    cluster_dim: int
    trainable_base: int


def train_one_fold(
    fold: int,
    args,
    hp: HParams,
    bundle: DataBundle,
    clabels: Dict[str, np.ndarray],
    device,
    logger: Logger,
    fold_out_dir: str,
    kf_splits,
):
    ensure_dir(fold_out_dir)
    edges_nc_dr_all = bundle.edges_nc_dr_all
    triads_pos = bundle.triads_pos

    tr_i, te_i = kf_splits[fold]
    edges_train_all = [edges_nc_dr_all[i] for i in tr_i]
    edges_test = [edges_nc_dr_all[i] for i in te_i]
    edges_train, edges_val = split_train_val(edges_train_all, args.val_ratio, seed=GLOBAL_SEED + 1000 + fold)

    set_train_edges = set(edges_train)
    set_val_edges = set(edges_val)
    set_test_edges = set(edges_test)
    tri_train = [t for t in triads_pos if (t[0], t[1]) in set_train_edges]
    tri_val = [t for t in triads_pos if (t[0], t[1]) in set_val_edges]
    tri_test = [t for t in triads_pos if (t[0], t[1]) in set_test_edges]
    logger.info(f"[Fold {fold+1}] edges: train={len(edges_train)} val={len(edges_val)} test={len(edges_test)}")
    logger.info(f"[Fold {fold+1}] triads mapped: tri_train={len(tri_train)} tri_val={len(tri_val)} tri_test={len(tri_test)}")

    train_drugs = sorted(list({d for (_, d, _) in tri_train}))
    train_drug_mask = torch.zeros((bundle.num_drug,), dtype=torch.bool, device=device)
    if len(train_drugs) > 0:
        train_drug_mask[torch.tensor(train_drugs, dtype=torch.long, device=device)] = True

    hg = HyperGraphData(bundle.num_nc, bundle.num_drug, bundle.num_dis, tri_train, device=device)
    pg = PairGraphData(bundle.num_nc, bundle.num_drug, bundle.num_dis, tri_train, device=device)
    model = NcDrOnlyClusterHyperModel(
        bundle.nc_emb,
        bundle.nc_mask,
        clabels["nc_clabel"],
        int(clabels["nc_K"]),
        bundle.drug_text,
        bundle.drug_ecfp,
        bundle.drug_text_mask,
        bundle.drug_ecfp_mask,
        clabels["dr_clabel_text"],
        clabels["dr_clabel_ecfp"],
        int(clabels["dr_Kt"]),
        int(clabels["dr_Ke"]),
        bundle.dis_text,
        bundle.dis_struct,
        bundle.dis_text_mask,
        bundle.dis_struct_mask,
        clabels["ds_clabel_text"],
        clabels["ds_clabel_struct"],
        int(clabels["ds_Kt"]),
        int(clabels["ds_Ks"]),
        num_nc=bundle.num_nc,
        num_drug=bundle.num_drug,
        num_dis=bundle.num_dis,
        dim=hp.dim,
        n_layers=hp.n_layers,
        dropout=hp.dropout,
        cluster_dim=hp.cluster_dim,
        trainable_base=(hp.trainable_base == 1),
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=hp.lr, weight_decay=hp.wd)
    bce = nn.BCEWithLogitsLoss()
    best_val_auc = -1.0
    best_state = None
    bad_count = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        h = model(hg, pg)
        pos = sample_pos(edges_train, min(args.batch_edge, len(edges_train)), seed=GLOBAL_SEED + fold * 100000 + epoch + 20)
        neg = neg_sample_edges_nc_dr(
            len(pos) * hp.neg_ratio,
            seed=GLOBAL_SEED + fold * 100000 + epoch + 2200,
            pos_set=bundle.pos_set_nc_dr_all,
            num_nc=bundle.num_nc,
            num_drug=bundle.num_drug,
        )
        lp = model.edge_logits_nc_dr(h, pos)
        ln = model.edge_logits_nc_dr(h, neg)
        loss_sup = bce(lp, torch.ones_like(lp)) + bce(ln, torch.zeros_like(ln))
        loss_align = torch.tensor(0.0, device=device)
        if hp.lambda_align > 0:
            loss_align = model.contrastive_alignment_loss_drug_only(
                h,
                train_drug_mask=train_drug_mask,
                max_nodes=hp.align_batch_nodes,
                temperature=hp.align_temp,
                w_ntxent=hp.align_w_ntxent,
                w_supcon=hp.align_w_supcon,
            )
        loss = loss_sup + hp.lambda_align * loss_align
        loss.backward()
        opt.step()

        if epoch == 1 or epoch % args.eval_every == 0:
            v = eval_nc_dr(
                model,
                hg,
                pg,
                edges_val,
                seed=GLOBAL_SEED + 91000 + fold * 1000 + epoch,
                pos_set_all=bundle.pos_set_nc_dr_all,
                num_nc=bundle.num_nc,
                num_drug=bundle.num_drug,
                neg_ratio=hp.neg_ratio,
                thresh=args.thresh,
                logger=logger,
                return_scores=False,
            )
            logger.info(f"[Fold {fold+1}] Ep {epoch:04d} | Loss={loss.item():.6f}")
            if v["AUC"] > best_val_auc:
                best_val_auc = float(v["AUC"])
                best_state = {k: vv.detach().cpu().clone() for k, vv in model.state_dict().items()}
                bad_count = 0
            else:
                bad_count += 1
                if bad_count >= args.patience:
                    logger.info(f"[Fold {fold+1}] EarlyStop at epoch={epoch}, best_val_auc={best_val_auc:.4f}")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_metrics = eval_nc_dr(
        model,
        hg,
        pg,
        edges_val,
        seed=GLOBAL_SEED + 999000 + fold,
        pos_set_all=bundle.pos_set_nc_dr_all,
        num_nc=bundle.num_nc,
        num_drug=bundle.num_drug,
        neg_ratio=hp.neg_ratio,
        thresh=args.thresh,
        logger=logger,
        return_scores=False,
    )
    logger.info(f"[Fold {fold+1}] Final VAL | {_format_metrics(val_metrics)}")

    test_metrics, y_true, y_score = eval_nc_dr(
        model,
        hg,
        pg,
        edges_test,
        seed=GLOBAL_SEED + 101000 + fold,
        pos_set_all=bundle.pos_set_nc_dr_all,
        num_nc=bundle.num_nc,
        num_drug=bundle.num_drug,
        neg_ratio=hp.neg_ratio,
        thresh=args.thresh,
        logger=logger,
        return_scores=True,
    )
    logger.info(f"[Fold {fold+1}] Final TEST | {_format_metrics(test_metrics)}")
    pr_chance = float(np.mean(y_true))

    fpr, tpr, roc_th = roc_curve(y_true, y_score)
    prec, rec, pr_th = precision_recall_curve(y_true, y_score)
    pd.DataFrame({"fold": np.full_like(fpr, fill_value=fold + 1, dtype=object), "fpr": fpr, "tpr": tpr, "threshold": roc_th}).to_csv(
        os.path.join(fold_out_dir, "roc_curve.csv"), index=False, encoding="utf-8-sig"
    )
    l_val = len(prec)
    pr_th_pad = np.full((l_val,), np.nan, dtype=float)
    pr_th_pad[: len(pr_th)] = pr_th
    pd.DataFrame(
        {"fold": np.full((l_val,), fold + 1, dtype=object), "recall": rec, "precision": prec, "threshold": pr_th_pad}
    ).to_csv(os.path.join(fold_out_dir, "pr_curve.csv"), index=False, encoding="utf-8-sig")
    return val_metrics, test_metrics, (fpr, tpr), (rec, prec), pr_chance


def merge_and_save_mean_curves(
    out_dir: str,
    roc_curves: List[Tuple[np.ndarray, np.ndarray]],
    pr_curves: List[Tuple[np.ndarray, np.ndarray]],
    fold_test: List[Dict[str, float]],
    pr_chances: List[float],
    logger: Logger,
) -> None:
    roc_grid = np.linspace(0.0, 1.0, 1001)
    pr_grid = np.linspace(0.0, 1.0, 1001)
    roc_rows = []
    pr_rows = []

    interp_tprs = []
    for i, (fpr, tpr) in enumerate(roc_curves):
        roc_rows.append(pd.DataFrame({"fold": i + 1, "fpr": fpr, "tpr": tpr}))
        tpr_i = np.interp(roc_grid, fpr, tpr)
        tpr_i[0] = 0.0
        tpr_i[-1] = 1.0
        interp_tprs.append(tpr_i)
    interp_tprs_arr = np.stack(interp_tprs, axis=0)
    mean_tpr = np.mean(interp_tprs_arr, axis=0)
    std_tpr = np.std(interp_tprs_arr, axis=0)
    roc_rows.append(pd.DataFrame({"fold": "mean", "fpr": roc_grid, "tpr": mean_tpr}))

    interp_precs = []
    for i, (rec, prec) in enumerate(pr_curves):
        pr_rows.append(pd.DataFrame({"fold": i + 1, "recall": rec, "precision": prec}))
        order = np.argsort(rec)
        rec_sorted = rec[order]
        prec_sorted = prec[order]
        prec_i = np.interp(pr_grid, rec_sorted, prec_sorted)
        interp_precs.append(prec_i)
    interp_precs_arr = np.stack(interp_precs, axis=0)
    mean_prec = np.mean(interp_precs_arr, axis=0)
    std_prec = np.std(interp_precs_arr, axis=0)
    pr_rows.append(pd.DataFrame({"fold": "mean", "recall": pr_grid, "precision": mean_prec}))

    roc_all = pd.concat(roc_rows, ignore_index=True)
    pr_all = pd.concat(pr_rows, ignore_index=True)
    roc_all.to_csv(os.path.join(out_dir, "roc_all_folds_and_mean.csv"), index=False, encoding="utf-8-sig")
    pr_all.to_csv(os.path.join(out_dir, "pr_all_folds_and_mean.csv"), index=False, encoding="utf-8-sig")
    logger.info("Saved merged ROC/PR CSV: roc_all_folds_and_mean.csv, pr_all_folds_and_mean.csv")

    fold_auc = [m["AUC"] for m in fold_test]
    fold_aupr = [m["AUPR"] for m in fold_test]
    auc_mean = float(np.mean(fold_auc))
    auc_std = float(np.std(fold_auc))
    aupr_mean = float(np.mean(fold_aupr))
    aupr_std = float(np.std(fold_aupr))

    plt.figure()
    for i, (fpr, tpr) in enumerate(roc_curves):
        plt.plot(fpr, tpr, label=f"Fold {i+1} (AUC={fold_auc[i]:.4f})")
    plt.plot(roc_grid, roc_grid, "--", color="gray", label="Chance")
    plt.plot(roc_grid, mean_tpr, linewidth=2.2, label=f"Mean (AUC={auc_mean:.4f}±{auc_std:.4f})")
    plt.fill_between(
        roc_grid,
        np.clip(mean_tpr - std_tpr, 0.0, 1.0),
        np.clip(mean_tpr + std_tpr, 0.0, 1.0),
        alpha=0.2,
        label="Mean±Std",
    )
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curves (Test)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curves_test.png"), dpi=200)
    plt.close()

    chance_pr = float(np.mean(pr_chances)) if len(pr_chances) > 0 else 0.5
    plt.figure()
    for i, (rec, prec) in enumerate(pr_curves):
        plt.plot(rec, prec, label=f"Fold {i+1} (AUPR={fold_aupr[i]:.4f})")
    plt.hlines(y=chance_pr, xmin=0.0, xmax=1.0, linestyles="--", colors="gray", label=f"Chance ({chance_pr:.4f})")
    plt.plot(pr_grid, mean_prec, linewidth=2.2, label=f"Mean (AUPR={aupr_mean:.4f}±{aupr_std:.4f})")
    plt.fill_between(
        pr_grid,
        np.clip(mean_prec - std_prec, 0.0, 1.0),
        np.clip(mean_prec + std_prec, 0.0, 1.0),
        alpha=0.2,
        label="Mean±Std",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curves (Test)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curves_test.png"), dpi=200)
    plt.close()
    logger.info("Saved ROC/PR plots: roc_curves_test.png, pr_curves_test.png")


def run_5fold(
    args,
    hp: HParams,
    out_dir: str,
    logger: Logger,
    bundle: DataBundle,
    clabels: Dict[str, np.ndarray],
    device,
    mode: str,
):
    ensure_dir(out_dir)
    kf = KFold(n_splits=args.kf, shuffle=True, random_state=GLOBAL_SEED + 7)
    splits = list(kf.split(np.arange(len(bundle.edges_nc_dr_all))))
    fold_val = []
    fold_test = []
    roc_curves = []
    pr_curves = []
    pr_chances = []

    for fold in range(args.kf):
        fold_out_dir = os.path.join(out_dir, f"fold_{fold+1}")
        val_m, test_m, roc_xy, pr_xy, pr_chance = train_one_fold(
            fold=fold,
            args=args,
            hp=hp,
            bundle=bundle,
            clabels=clabels,
            device=device,
            logger=logger,
            fold_out_dir=fold_out_dir,
            kf_splits=splits,
        )
        fold_val.append(val_m)
        fold_test.append(test_m)
        if roc_xy is not None and pr_xy is not None:
            roc_curves.append(roc_xy)
            pr_curves.append(pr_xy)
        pr_chances.append(pr_chance)

    val_auc_mean = float(np.mean([m["AUC"] for m in fold_val]))
    test_auc_mean = float(np.mean([m["AUC"] for m in fold_test]))
    pd.DataFrame(
        [
            {
                "fold": i + 1,
                **{f"val_{k.lower()}": v for k, v in fold_val[i].items()},
                **{f"test_{k.lower()}": v for k, v in fold_test[i].items()},
            }
            for i in range(args.kf)
        ]
    ).to_csv(os.path.join(out_dir, "fold_metrics.csv"), index=False, encoding="utf-8-sig")

    if mode == "final":
        metrics = ["AUC", "AUPR", "ACC", "Precision", "Recall", "F1", "MCC"]
        rows = []
        for i in range(args.kf):
            r = {"fold": i + 1}
            for m in metrics:
                r[m] = fold_test[i][m]
            rows.append(r)
        mean_row = {"fold": "mean"}
        std_row = {"fold": "std"}
        for m in metrics:
            vals = [fold_test[i][m] for i in range(args.kf)]
            mean_row[m] = float(np.mean(vals))
            std_row[m] = float(np.std(vals))
        rows.append(mean_row)
        rows.append(std_row)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "test_metrics_5fold.csv"), index=False, encoding="utf-8-sig")

        summary_rows = []
        for m in metrics:
            vals = [fold_test[i][m] for i in range(args.kf)]
            summary_rows.append(
                {
                    "metric": m,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "mean_pm_std": f"{float(np.mean(vals)):.4f}±{float(np.std(vals)):.4f}",
                }
            )
        pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "test_metrics_summary_mean_std.csv"), index=False, encoding="utf-8-sig")

        logger.info("[5Fold TEST Summary] mean±std")
        for r in summary_rows:
            logger.info(f"  {r['metric']}: {r['mean_pm_std']}")

        merge_and_save_mean_curves(out_dir, roc_curves, pr_curves, fold_test, pr_chances, logger)
    return val_auc_mean, test_auc_mean, fold_val, fold_test

