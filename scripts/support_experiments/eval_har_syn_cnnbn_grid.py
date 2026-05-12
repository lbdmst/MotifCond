import argparse
import csv
import itertools
import os
import re
import subprocess
import sys
from pathlib import Path


NORM_MAP = {
    "None": "none",
    "BatchNorm": "BN",
    "InstanceNorm": "IN",
    "LayerNorm": "LN",
}

ACT_MAP = {
    "Sigmoid": "sigmoid",
    "ReLU": "relu",
    "LeakyReLU": "leakyrelu",
}

POOL_MAP = {
    "MaxPooling": "maxpooling",
    "AvgPooling": "avgpooling",
    "NoPooling": "none",
}


def build_combos():
    depths = [2, 3, 4]
    widths = [32, 64, 128, 256]
    norms = ["None", "BatchNorm", "InstanceNorm", "LayerNorm"]
    activations = ["Sigmoid", "ReLU", "LeakyReLU"]
    poolings = ["MaxPooling", "AvgPooling", "NoPooling"]
    return list(itertools.product(depths, widths, norms, activations, poolings))


def combo_tag(combo):
    depth, width, norm, activation, pooling = combo
    return "_".join(
        [
            f"d{depth}",
            f"w{width}",
            safe_tag(norm),
            safe_tag(activation),
            safe_tag(pooling),
        ]
    )


def load_selected_combo_tags(path):
    tags = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tags.append(line)
    return set(tags)


def eval_model_name(depth, width, norm, activation, pooling):
    return "CNNBN_{}_{}_{}_{}_{}".format(
        depth,
        width,
        NORM_MAP[norm],
        ACT_MAP[activation],
        POOL_MAP[pooling],
    )


def safe_tag(text):
    return (
        str(text)
        .replace("/", "-")
        .replace(" ", "")
        .replace("BatchNorm", "BN")
        .replace("InstanceNorm", "IN")
        .replace("LayerNorm", "LN")
        .replace("LeakyReLU", "LReLU")
    )


def parse_accuracy(stdout_text, eval_model):
    pattern = re.compile(
        r"Summary \| model: .*?, eval_model: " + re.escape(eval_model) + r", dataset: .*?, mean: ([0-9.]+)"
    )
    match = pattern.search(stdout_text)
    if match:
        return float(match.group(1))
    pattern = re.compile(r"stu model val metrics: .*?\('Accuracy', ([0-9.]+)\)")
    match = pattern.search(stdout_text)
    if match:
        return float(match.group(1))
    return None


def run_one(repo_root, gpu, combo, args, log_dir):
    depth, width, norm, activation, pooling = combo
    eval_model = eval_model_name(depth, width, norm, activation, pooling)
    tag = combo_tag(combo)
    log_path = log_dir / f"{tag}.log"
    combo_run_suffix = f"{args.output_run_suffix}/{tag}"
    cmd = [
        sys.executable,
        "main.py",
        "--dataset",
        args.dataset,
        "--model",
        "CNNBN",
        "--eval_models",
        eval_model,
        "--device",
        str(gpu),
        "--spc",
        str(args.spc),
        "--seed_start",
        str(args.seed),
        "--syn_data_path",
        args.syn_data_path,
        "--run_suffix",
        combo_run_suffix,
        "--syn_run_suffix",
        args.syn_run_suffix,
        "--teacher_run_suffix",
        args.teacher_run_suffix,
        "--syn_data_seed_mode",
        args.syn_data_seed_mode,
        "--use_pre_syn_data",
        "1",
        "--benchmark_skip_teacher",
        str(args.benchmark_skip_teacher),
        "--force_plain_student",
        str(args.force_plain_student),
        "--force_ce_student",
        str(args.force_ce_student),
        "--teacher_pretrain",
        str(args.teacher_pretrain),
        "--lr_teacher",
        str(args.lr_teacher),
        "--strain_epochs",
        str(args.strain_epochs),
        "--lr_stu",
        str(args.lr_stu),
        "--warmup_epochs",
        str(args.warmup_epochs),
        "--inputaug",
        args.inputaug,
        "--motifcond",
        str(args.motifcond),
        "--prototype_length_ratios",
        args.prototype_length_ratios,
        "--prototype_counts",
        args.prototype_counts,
        "--prototype_mode",
        args.prototype_mode,
        "--lambda_global",
        str(args.lambda_global),
        "--lambda_local_start",
        str(args.lambda_local_start),
        "--lambda_local_end",
        str(args.lambda_local_end),
        "--lambda_shape",
        str(args.lambda_shape),
        "--lambda_div",
        str(args.lambda_div),
        "--lambda_shape_syn_start",
        str(args.lambda_shape_syn_start),
        "--lambda_shape_syn_end",
        str(args.lambda_shape_syn_end),
        "--prototype_source_checkpoint",
        args.prototype_source_checkpoint,
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )
    merged_output = proc.stdout + "\n" + proc.stderr
    log_path.write_text(merged_output)
    acc = parse_accuracy(merged_output, eval_model)
    status = "ok" if proc.returncode == 0 and acc is not None else "failed"
    return {
        "depth": depth,
        "width": width,
        "normalization": norm,
        "activation": activation,
        "pooling": pooling,
        "eval_model": eval_model,
        "gpu": gpu,
        "accuracy": "" if acc is None else f"{acc:.6f}",
        "status": status,
        "returncode": proc.returncode,
        "log_path": str(log_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="har")
    parser.add_argument("--motifcond", type=int, default=1)
    parser.add_argument("--spc", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--syn_run_suffix", default="20260428T212246Z")
    parser.add_argument("--output_run_suffix", required=True)
    parser.add_argument("--teacher_run_suffix", default="__base__")
    parser.add_argument("--syn_data_path", default="syn_data")
    parser.add_argument("--syn_data_seed_mode", default="per_seed")
    parser.add_argument("--strain_epochs", type=int, default=100)
    parser.add_argument("--lr_stu", type=float, default=0.005)
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--inputaug", default="raw")
    parser.add_argument("--teacher_pretrain", type=int, default=1)
    parser.add_argument("--lr_teacher", type=float, default=0.005)
    parser.add_argument("--benchmark_skip_teacher", type=int, default=1)
    parser.add_argument("--force_plain_student", type=int, default=0)
    parser.add_argument("--force_ce_student", type=int, default=1)
    parser.add_argument("--prototype_length_ratios", default="0.1,0.2,0.3")
    parser.add_argument("--prototype_counts", default="1")
    parser.add_argument("--prototype_mode", default="multivariate")
    parser.add_argument("--lambda_global", type=float, default=0.0)
    parser.add_argument("--lambda_local_start", type=float, default=0.001)
    parser.add_argument("--lambda_local_end", type=float, default=0.02)
    parser.add_argument("--lambda_shape", type=float, default=0.01)
    parser.add_argument("--lambda_div", type=float, default=0.001)
    parser.add_argument("--lambda_shape_syn_start", type=float, default=0.01)
    parser.add_argument("--lambda_shape_syn_end", type=float, default=0.01)
    parser.add_argument("--prototype_source_checkpoint", default="")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--worker_idx", type=int, required=True)
    parser.add_argument("--num_workers", type=int, required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--max_jobs", type=int, default=0)
    parser.add_argument("--combo_tags_file", default="")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    result_dir = Path(args.result_dir)
    log_dir = result_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    combos = build_combos()
    if args.combo_tags_file:
        selected_tags = load_selected_combo_tags(args.combo_tags_file)
        combos = [combo for combo in combos if combo_tag(combo) in selected_tags]
    selected = [combo for idx, combo in enumerate(combos) if idx % args.num_workers == args.worker_idx]
    if args.max_jobs > 0:
        selected = selected[: args.max_jobs]
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    gpu = gpus[args.worker_idx % len(gpus)]
    rows = []
    for local_idx, combo in enumerate(selected, start=1):
        depth, width, norm, activation, pooling = combo
        print(
            f"[worker {args.worker_idx}] ({local_idx}/{len(selected)}) "
            f"gpu={gpu} depth={depth} width={width} norm={norm} act={activation} pool={pooling}",
            flush=True,
        )
        row = run_one(repo_root, gpu, combo, args, log_dir)
        rows.append(row)
        print(
            f"[worker {args.worker_idx}] status={row['status']} acc={row['accuracy']} log={row['log_path']}",
            flush=True,
        )

    csv_path = result_dir / f"worker_{args.worker_idx}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "depth",
                "width",
                "normalization",
                "activation",
                "pooling",
                "eval_model",
                "gpu",
                "accuracy",
                "status",
                "returncode",
                "log_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[worker {args.worker_idx}] wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
