import argparse
import csv
import itertools
import os
import random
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
    pattern = re.compile(r"teacher_rand model val metrics: .*?\('Accuracy', ([0-9.]+)\)")
    match = pattern.search(stdout_text)
    if match:
        return float(match.group(1))
    return None


def run_one(repo_root, gpu, combo, args, log_dir):
    depth, width, norm, activation, pooling = combo
    eval_model = eval_model_name(depth, width, norm, activation, pooling)
    combo_tag = "_".join(
        [
            f"d{depth}",
            f"w{width}",
            safe_tag(norm),
            safe_tag(activation),
            safe_tag(pooling),
        ]
    )
    log_path = log_dir / f"{combo_tag}.log"
    cmd = [
        sys.executable,
        "scripts/support_experiments/run_har_full_one.py",
        "--dataset",
        args.dataset,
        "--variant",
        args.variant,
        "--model_name",
        eval_model,
        "--device",
        str(gpu),
        "--seed",
        str(args.seed),
        "--force_plain_student",
        str(args.force_plain_student),
        "--run_suffix",
        args.run_suffix,
        "--lr_stu",
        str(args.lr_stu),
        "--warmup_epochs",
        str(args.warmup_epochs),
        "--ttrain_epochs",
        str(args.ttrain_epochs),
        "--inputaug",
        args.inputaug,
        "--train_bsz",
        str(args.train_bsz),
        "--val_bsz",
        str(args.val_bsz),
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
        "--prototype_source_ckpt",
        args.prototype_source_ckpt,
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
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--run_suffix", required=True)
    parser.add_argument("--variant", choices=["sl", "plain"], required=True)
    parser.add_argument("--ttrain_epochs", type=int, default=100)
    parser.add_argument("--lr_stu", type=float, default=0.005)
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--inputaug", default="raw")
    parser.add_argument("--train_bsz", type=int, default=256)
    parser.add_argument("--val_bsz", type=int, default=20)
    parser.add_argument("--force_plain_student", type=int, default=0)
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
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--worker_idx", type=int, required=True)
    parser.add_argument("--num_workers", type=int, required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--max_jobs", type=int, default=0)
    parser.add_argument("--shuffle_seed", type=int, default=0)
    parser.add_argument("--combo_tags_file", default="")
    parser.add_argument("--prototype_source_ckpt", default="")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    result_dir = Path(args.result_dir)
    log_dir = result_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    combos = build_combos()
    if args.combo_tags_file:
        selected_tags = load_selected_combo_tags(args.combo_tags_file)
        combos = [
            combo for combo in combos
            if "_".join(
                [
                    f"d{combo[0]}",
                    f"w{combo[1]}",
                    safe_tag(combo[2]),
                    safe_tag(combo[3]),
                    safe_tag(combo[4]),
                ]
            ) in selected_tags
        ]
    if args.shuffle_seed:
        rng = random.Random(args.shuffle_seed)
        rng.shuffle(combos)
    selected = [combo for idx, combo in enumerate(combos) if idx % args.num_workers == args.worker_idx]
    if args.max_jobs > 0:
        selected = selected[: args.max_jobs]

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    gpu = gpus[args.worker_idx % len(gpus)]

    rows = []
    for local_idx, combo in enumerate(selected, start=1):
        depth, width, norm, activation, pooling = combo
        print(
            f"[{args.variant} worker {args.worker_idx}] ({local_idx}/{len(selected)}) "
            f"gpu={gpu} depth={depth} width={width} norm={norm} act={activation} pool={pooling}",
            flush=True,
        )
        row = run_one(repo_root, gpu, combo, args, log_dir)
        rows.append(row)
        print(
            f"[{args.variant} worker {args.worker_idx}] status={row['status']} "
            f"acc={row['accuracy']} log={row['log_path']}",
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
    print(f"[{args.variant} worker {args.worker_idx}] wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
