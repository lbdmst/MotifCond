import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import (
    initialize_local_bank,
    build_model,
    load_data,
    load_data_args,
    set_seed,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_filename", default="config.yml")
    parser.add_argument("--dataset", default="har")
    parser.add_argument("--variant", choices=["sl", "plain"], required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--run_suffix", required=True)
    parser.add_argument("--force_plain_student", type=int, default=0)
    parser.add_argument("--lr_stu", type=float, default=0.005)
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--ttrain_epochs", type=int, default=100)
    parser.add_argument("--inputaug", default="raw")
    parser.add_argument("--train_bsz", type=int, default=256)
    parser.add_argument("--syn_bsz", type=int, default=20)
    parser.add_argument("--val_bsz", type=int, default=20)
    parser.add_argument("--benchmark_train_only", type=int, default=0)
    parser.add_argument("--prototype_length_ratios", default="0.08,0.12,0.15,0.19,0.23")
    parser.add_argument("--prototype_counts", default="100")
    parser.add_argument("--prototype_mode", default="univariate")
    parser.add_argument("--lambda_global", type=float, default=0.001)
    parser.add_argument("--lambda_local_start", type=float, default=0.001)
    parser.add_argument("--lambda_local_end", type=float, default=0.01)
    parser.add_argument("--lambda_shape", type=float, default=0.001)
    parser.add_argument("--lambda_div", type=float, default=0.001)
    parser.add_argument("--lambda_shape_syn_start", type=float, default=0.01)
    parser.add_argument("--lambda_shape_syn_end", type=float, default=0.02)
    parser.add_argument("--prototype_source_ckpt", default="")
    args = parser.parse_args()

    args.data_path = "data"
    args.sc_path = "sc"
    args.random_state = args.seed
    args.seed_start = args.seed
    args.model = "CNNBN"
    args.eval_models = args.model_name
    args.mspc = None
    args.spc = 1
    args.subset_sampling = "head"
    args.teacher_pretrain = 0
    args.lr_teacher = args.lr_stu
    args.lr_r = 0.001
    args.mlp_hid_dim = 128
    args.mlp_hid2_dim = 128
    args.temperature = 4
    args.momentum = 0.9
    args.weight_decay = 0.0001
    args.re_epochs = 50
    args.strain_epochs = 100
    args.interval = 50
    args.prototype_lengths = None
    args.prototype_trainable = 1
    args.prototype_similarity = "neg_l2"
    args.prototype_sharpness_min = 1.0
    args.prototype_sharpness_max = 12.0
    args.prototype_compare_topn = 180
    args.cached_shapelet_topk = 0
    args.first_bn_multiplier = 10.0
    args.last_bn_multiplier = 1.0
    args.lambda_task = 1.0
    args.lambda_l2 = 0.0
    args.lambda_var = 0.0
    args.syn_data_path = "syn_data"
    args.teacher_run_suffix = ""
    args.syn_data_seed_mode = "auto"
    args.use_pre_syn_data = 0
    args.synthesize_only = 0
    args.teacher_only = 0
    args.benchmark_skip_teacher = 0
    args.force_ce_student = 0
    args.norm = 1
    args.motifcond = 1
    args.gradient_accumulation_steps = 1
    args.imbalance_ratio = 1.0
    args.num_processes = 70
    args.auto_run_suffix = ""
    args.dwnap = "2_32_B_R_Max"

    args = load_data_args(args)
    set_seed(args.random_state)
    print(args)
    print("-----------------")

    data_sets, data_loaders = load_data(args)
    print(f"----------imbalance ratio: {args.imbalance_ratio}-----------")
    print("-------------data loaded!-------------")
    print(f"train data shape: {data_sets['train'].data.shape}")
    args.prototype_source_checkpoint = args.prototype_source_ckpt
    args.local_bank = (
        initialize_local_bank(args, data_sets["train"].data, data_sets["train"].target)
        if args.motifcond == 1
        else None
    )

    _, acc = build_model(args, data_loaders, flag="teacher_rand", specify_model=args.model_name)
    print(
        f"Summary | model: {args.model}, eval_model: {args.model_name}, "
        f"dataset: {args.dataset}, mean: {acc:.4f}, std: 0.0000"
    )


if __name__ == "__main__":
    main()
