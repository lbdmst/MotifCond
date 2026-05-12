import argparse
import csv
from pathlib import Path


POOL_LABEL = {
    "MaxPooling": "Max",
    "AvgPooling": "Avg",
    "NoPooling": "None",
}

NORM_LABEL = {
    "None": "None",
    "BatchNorm": "BN",
    "InstanceNorm": "IN",
    "LayerNorm": "LN",
}

ACT_LABEL = {
    "Sigmoid": "Sigmoid",
    "ReLU": "ReLU",
    "LeakyReLU": "LeakyReLU",
}


def load_rows(csv_path: Path):
    rows = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok" or not row["accuracy"]:
                continue
            row["accuracy_float"] = float(row["accuracy"])
            rows.append(row)
    rows.sort(key=lambda row: (-row["accuracy_float"], int(row["depth"]), int(row["width"])))
    return rows


def format_table(rows, dataset, spc, source_dir):
    header = rf"""\begin{{center}}
{{\small
\begin{{longtable}}{{rcccccc}}
\caption{{Architecture grid results on \texttt{{{dataset}}} using the fixed synthetic set at \texttt{{SPC={spc}}} and plain \texttt{{CNNBN\_}} students. We enumerate all 432 depth-width-normalization-activation-pooling combinations and sort them by validation accuracy. Results are extracted from \texttt{{{source_dir}}} after the run completed.}}\label{{tab:{dataset.lower()}_spc{spc}_plain_grid}}\\
\toprule
Rank & Acc. (\%) & Depth & Width & Norm & Activation & Pooling \\
\midrule
\endfirsthead
\toprule
Rank & Acc. (\%) & Depth & Width & Norm & Activation & Pooling \\
\midrule
\endhead
"""
    lines = [header]
    for rank, row in enumerate(rows, start=1):
        acc_pct = row["accuracy_float"] * 100.0
        lines.append(
            f"{rank} & {acc_pct:.2f} & {row['depth']} & {row['width']} & "
            f"{NORM_LABEL[row['normalization']]} & {ACT_LABEL[row['activation']]} & "
            f"{POOL_LABEL[row['pooling']]} \\\\"
        )
    lines.append("\\bottomrule\n\\end{longtable}\n}\n\\end{center}\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--spc", type=int, required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = load_rows(Path(args.csv))
    table_text = format_table(rows, args.dataset, args.spc, args.source_dir)
    Path(args.output).write_text(table_text)
    print(args.output)


if __name__ == "__main__":
    main()
