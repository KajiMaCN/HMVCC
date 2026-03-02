import os
import sys

import torch

from config import DATASET_HP_DEFAULTS, apply_dataset_hparam_defaults, build_arg_parser, build_dataset_paths
from data.dataset import load_data_and_prepare
from train.engine import HParams, run_5fold
from train.optuna_runner import run_optuna
from utils.common import GLOBAL_SEED, ensure_dir, now_str, set_seed
from utils.logger import Logger


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args = apply_dataset_hparam_defaults(args, sys.argv[1:])
    set_seed(GLOBAL_SEED)

    paths = build_dataset_paths(args.dataset, args.dataset_root)
    run_dir = os.path.join(args.out_dir, f"run_{now_str()}")
    ensure_dir(run_dir)
    logger = Logger(os.path.join(run_dir, "run.log"))
    logger.info(f"Output dir: {run_dir}")
    logger.info(f"Args: {vars(args)}")
    logger.info(f"Dataset selected: {args.dataset}")
    logger.info(f"Dataset default hparams source: {DATASET_HP_DEFAULTS.get(args.dataset, {})}")
    logger.info(f"Dataset root: {paths.dataset_root}")

    if args.optuna_trials > 0:
        run_optuna(args, base_out_dir=run_dir, logger=logger, paths=paths)
        logger.close()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[Device] {device}")
    bundle, clabels = load_data_and_prepare(logger, n_clusters=args.n_clusters, seed=GLOBAL_SEED + 2026, paths=paths)
    hp = HParams(
        lr=args.lr,
        wd=args.wd,
        dim=args.dim,
        dropout=args.dropout,
        n_layers=args.n_layers,
        neg_ratio=args.neg_ratio,
        lambda_align=args.lambda_align,
        align_temp=args.align_temp,
        align_batch_nodes=args.align_batch_nodes,
        align_w_ntxent=args.align_w_ntxent,
        align_w_supcon=args.align_w_supcon,
        cluster_dim=args.cluster_dim,
        trainable_base=args.trainable_base,
    )
    val_auc_mean, test_auc_mean, _, _ = run_5fold(
        args=args,
        hp=hp,
        out_dir=run_dir,
        logger=logger,
        bundle=bundle,
        clabels=clabels,
        device=device,
        mode="final",
    )
    logger.info(f"[Done] mean_val_auc={val_auc_mean:.6f}, mean_test_auc={test_auc_mean:.6f}")
    logger.close()


if __name__ == "__main__":
    main()
