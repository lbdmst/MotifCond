import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir")
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    rows = []
    for csv_path in sorted(result_dir.glob("worker_*.csv")):
        with csv_path.open() as f:
            rows.extend(csv.DictReader(f))

    rows.sort(
        key=lambda row: (
            int(row["depth"]),
            int(row["width"]),
            row["normalization"],
            row["activation"],
            row["pooling"],
        )
    )

    merged_csv = result_dir / "all_results.csv"
    with merged_csv.open("w", newline="") as f:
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

    ok_rows = [row for row in rows if row["status"] == "ok"]
    failed_rows = [row for row in rows if row["status"] != "ok"]

    summary_path = result_dir / "summary.txt"
    with summary_path.open("w") as f:
        f.write(f"total={len(rows)}\n")
        f.write(f"ok={len(ok_rows)}\n")
        f.write(f"failed={len(failed_rows)}\n")
        if ok_rows:
            best = max(ok_rows, key=lambda row: float(row["accuracy"]))
            f.write(
                "best={} acc={}\n".format(
                    best["eval_model"],
                    best["accuracy"],
                )
            )

    print(merged_csv)
    print(summary_path)


if __name__ == "__main__":
    main()
