import json
import os
from typing import Dict, List

import numpy as np
import torch

from config import DatasetPaths
from data.dataset import load_data_and_prepare
from utils.common import GLOBAL_SEED, ensure_dir
from utils.logger import Logger
from train.engine import HParams, run_5fold


def composite_val_score(fold_val: List[Dict[str, float]]) -> float:
    if len(fold_val) == 0:
        return 0.0
    auc = float(np.mean([m["AUC"] for m in fold_val]))
    aupr = float(np.mean([m["AUPR"] for m in fold_val]))
    f1 = float(np.mean([m["F1"] for m in fold_val]))
    mcc = float(np.mean([m["MCC"] for m in fold_val]))
    acc = float(np.mean([m["ACC"] for m in fold_val]))
    return 0.35 * auc + 0.35 * aupr + 0.15 * f1 + 0.10 * mcc + 0.05 * acc


def run_optuna(args, base_out_dir: str, logger: Logger, paths: DatasetPaths) -> None:
    import optuna

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[Device] {device}")

    opt_dir = os.path.join(base_out_dir, "optuna")
    ensure_dir(opt_dir)
    ensure_dir(os.path.join(opt_dir, "trials"))

    def objective(trial: optuna.Trial):
        dim = trial.suggest_categorical("dim", [64, 128, 256])
        n_layers = trial.suggest_int("n_layers", 1, 3)
        dropout = trial.suggest_float("dropout", 0.0, 0.4)
        lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
        wd = trial.suggest_float("wd", 1e-6, 1e-3, log=True)
        neg_ratio = trial.suggest_categorical("neg_ratio", [1, 2, 3, 5])
        n_clusters = trial.suggest_categorical("n_clusters", [16, 32, 64, 128])
        cluster_dim = trial.suggest_categorical("cluster_dim", [16, 32, 64])
        lambda_align = trial.suggest_float("lambda_align", 0.0, 0.2)
        align_temp = trial.suggest_float("align_temp", 0.07, 0.5)
        align_batch_nodes = trial.suggest_categorical("align_batch_nodes", [512, 1024, 2048, 4096])
        align_w_ntxent = trial.suggest_float("align_w_ntxent", 0.2, 2.0)
        align_w_supcon = trial.suggest_float("align_w_supcon", 0.0, 1.5)
        trainable_base = trial.suggest_categorical("trainable_base", [0, 1])

        trial_dir = os.path.join(opt_dir, "runs", f"trial_{trial.number:05d}")
        ensure_dir(trial_dir)
        trial_logger = Logger(os.path.join(trial_dir, "trial.log"))
        try:
            trial_logger.info(f"[Trial {trial.number}] params={trial.params}")
            bundle, clabels = load_data_and_prepare(
                trial_logger,
                n_clusters=n_clusters,
                seed=GLOBAL_SEED + 1234 + trial.number,
                paths=paths,
            )
            hp = HParams(
                lr=lr,
                wd=wd,
                dim=dim,
                dropout=dropout,
                n_layers=n_layers,
                neg_ratio=int(neg_ratio),
                lambda_align=lambda_align,
                align_temp=align_temp,
                align_batch_nodes=int(align_batch_nodes),
                align_w_ntxent=align_w_ntxent,
                align_w_supcon=align_w_supcon,
                cluster_dim=int(cluster_dim),
                trainable_base=int(trainable_base),
            )
            val_auc_mean, test_auc_mean, fold_val, _ = run_5fold(
                args=args,
                hp=hp,
                out_dir=trial_dir,
                logger=trial_logger,
                bundle=bundle,
                clabels=clabels,
                device=device,
                mode="optuna",
            )
            fold_val_auc = [m["AUC"] for m in fold_val]
            val_composite = composite_val_score(fold_val)
            trial.set_user_attr("fold_val_auc", fold_val_auc)
            trial.set_user_attr("mean_val_auc", float(val_auc_mean))
            trial.set_user_attr("mean_val_composite", float(val_composite))
            trial.set_user_attr("mean_test_auc_dbg", float(test_auc_mean))

            if args.optuna_objective == "composite":
                objective_value = float(val_composite)
                trial_logger.info(
                    f"[Trial {trial.number}] mean_val_composite={objective_value:.6f} "
                    f"(mean_val_auc={val_auc_mean:.6f}) mean_test_auc_dbg={test_auc_mean:.6f}"
                )
            else:
                objective_value = float(val_auc_mean)
                trial_logger.info(
                    f"[Trial {trial.number}] mean_val_auc={objective_value:.6f} "
                    f"mean_test_auc_dbg={test_auc_mean:.6f}"
                )

            with open(os.path.join(opt_dir, "trials", f"trial_{trial.number:05d}.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "trial_number": int(trial.number),
                        "params": trial.params,
                        "mean_val_auc": float(val_auc_mean),
                        "mean_val_composite": float(val_composite),
                        "objective_name": str(args.optuna_objective),
                        "objective_value": float(objective_value),
                        "fold_val_auc": fold_val_auc,
                        "mean_test_auc_dbg": float(test_auc_mean),
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            trial_logger.close()
            return float(objective_value)
        except Exception as e:
            trial_logger.info(f"[Trial {trial.number}] ERROR: {repr(e)}")
            trial_logger.close()
            raise

    if args.optuna_sampler == "random":
        sampler = optuna.samplers.RandomSampler(seed=GLOBAL_SEED + 999)
    else:
        sampler = optuna.samplers.TPESampler(seed=GLOBAL_SEED + 999)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=args.optuna_trials)

    df_trials = study.trials_dataframe(
        attrs=("number", "value", "params", "state", "datetime_start", "datetime_complete", "duration")
    )
    df_trials.to_csv(os.path.join(opt_dir, "optuna_trials.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(opt_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(study.best_params, f, indent=2, ensure_ascii=False)
    with open(os.path.join(opt_dir, "best_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "optuna_objective": str(args.optuna_objective),
                "best_value": float(study.best_value),
                "best_trial_number": int(study.best_trial.number),
                "best_params": study.best_params,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        f"[Optuna Done] objective={args.optuna_objective}, best_value={study.best_value:.6f}, "
        f"best_trial={study.best_trial.number}"
    )
    logger.info(f"[Optuna Done] best_params={study.best_params}")
    logger.info("Saved: optuna_trials.csv, best_params.json, best_summary.json, trials/*.json")

    best = study.best_params
    final_dir = os.path.join(base_out_dir, "final_best")
    ensure_dir(final_dir)
    final_logger = Logger(os.path.join(final_dir, "final_best.log"))
    bundle, clabels = load_data_and_prepare(
        final_logger,
        n_clusters=int(best["n_clusters"]),
        seed=GLOBAL_SEED + 2026,
        paths=paths,
    )
    hp = HParams(
        lr=float(best["lr"]),
        wd=float(best["wd"]),
        dim=int(best["dim"]),
        dropout=float(best["dropout"]),
        n_layers=int(best["n_layers"]),
        neg_ratio=int(best["neg_ratio"]),
        lambda_align=float(best["lambda_align"]),
        align_temp=float(best["align_temp"]),
        align_batch_nodes=int(best["align_batch_nodes"]),
        align_w_ntxent=float(best["align_w_ntxent"]),
        align_w_supcon=float(best["align_w_supcon"]),
        cluster_dim=int(best["cluster_dim"]),
        trainable_base=int(best["trainable_base"]),
    )
    val_auc_mean, test_auc_mean, _, _ = run_5fold(
        args=args,
        hp=hp,
        out_dir=final_dir,
        logger=final_logger,
        bundle=bundle,
        clabels=clabels,
        device=device,
        mode="final",
    )
    final_logger.info(f"[Final Best] mean_val_auc={val_auc_mean:.6f}, mean_test_auc={test_auc_mean:.6f}")
    final_logger.close()
    logger.info("Final best run saved under final_best/: test_metrics_5fold.csv + roc/pr csv + png.")
