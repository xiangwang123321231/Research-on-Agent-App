"""Join the independent APK file audit to RQ1 predictions and reproduce RQ5.

Reads existing CSV/JSONL artifacts; it does not inspect or modify APKs, features,
labels or predictions. Matplotlib is needed only with --figure-dir.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

from audit_apk_core_files import FIELDS as AUDIT_FIELDS, RULES_VERSION, row_digest


FRAMEWORKS = ("flutter", "unity", "fmx")
STATES = ("CORE_MISSING", "CORE_PRESENT", "UNKNOWN", "NOT_DETECTED")
CLASSES = ("C1", "C2", "C3", "C4", "C5")
GROUPS = ("C5", "C1-C4")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_sha(value):
    require(re.fullmatch(r"[0-9a-fA-F]{64}", value or ""), "Invalid APK SHA-256")
    return value.lower()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    require(rows and fields, f"Empty CSV: {path}")
    require(all(None not in row and None not in row.values() for row in rows),
            f"Malformed CSV record: {path}")
    return fields, rows


def index_hashes(rows, source):
    indexed = {}
    for row in rows:
        key = normalize_sha(row["sha256"])
        require(key not in indexed, f"Duplicate APK SHA-256 in {source}: {key}")
        indexed[key] = row
    return indexed


def load_joined(audit_csv, predictions_csv, development_jsonl):
    audit_fields, audit_rows = read_csv(audit_csv)
    require(audit_fields == AUDIT_FIELDS, "Audit columns do not match the audit schema")
    for row in audit_rows:
        require(row["rules_version"] == RULES_VERSION, "Unrecognized or mixed audit rules")
        require(row_digest(row) == row["record_sha256"], "Audit row checksum mismatch")
        require(row["scan_status"] in {"ok", "partial", "error"}, "Invalid scan status")
        evidence = json.loads(row["evidence_json"])
        for fw in FRAMEWORKS:
            state = row[f"{fw}_status"]
            require(state in STATES and state == evidence[fw]["status"],
                    "Framework status disagrees with saved evidence")
            require(isinstance(evidence[fw]["detected"], bool), "Invalid detection flag")
            if state in {"CORE_MISSING", "CORE_PRESENT"}:
                require(evidence[fw]["detected"], "File verdict without framework detection")
        states = [row[f"{fw}_status"] for fw in FRAMEWORKS]
        expected = ("CORE_MISSING" if "CORE_MISSING" in states else
                    "UNKNOWN" if "UNKNOWN" in states or row["scan_status"] != "ok" else
                    "CORE_PRESENT" if "CORE_PRESENT" in states else "NOT_DETECTED")
        require(row["core_status"] == expected, "Inconsistent combined file status")
        require(row["core_status"] != "CORE_MISSING" or row["scan_status"] == "ok",
                "Incomplete inspection must not count as confirmed missing files")

    prediction_fields, prediction_rows = read_csv(predictions_csv)
    require({"sha256", "package_name", "version_code", "predicted_class", "signal_count"}
            <= set(prediction_fields), "Missing prediction columns")
    require(len({r["package_name"] for r in prediction_rows}) == len(prediction_rows),
            "Main analysis must contain one selected APK per package")
    audit = index_hashes(audit_rows, audit_csv)
    predictions = index_hashes(prediction_rows, predictions_csv)
    development = set()
    with development_jsonl.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                key = normalize_sha(json.loads(line)["sha256"])
                require(key not in development, "Duplicate development APK hash")
                development.add(key)
    require(not set(predictions) & development, "Development APK in the primary cohort")
    require(set(predictions) <= set(audit), "Missing audit for a primary-cohort APK")
    extra = set(audit) - set(predictions)
    require(extra <= development, "Unexplained audited APK outside the primary cohort")

    joined = []
    for key, prediction in sorted(predictions.items()):
        row = audit[key]
        require(prediction["package_name"] == row["package_name"], "Package identity mismatch")
        require(prediction["predicted_class"] in CLASSES, "Unexpected prediction label")
        signals = int(prediction["signal_count"])
        require(signals >= 0, "Negative signal count")
        evidence = json.loads(row["evidence_json"])
        joined.append({
            "sha256": key, "package_name": prediction["package_name"],
            "version_code": prediction["version_code"],
            "predicted_class": prediction["predicted_class"],
            "prediction_group": "C5" if prediction["predicted_class"] == "C5" else "C1-C4",
            "signal_count": signals, "core_status": row["core_status"],
            "scan_status": row["scan_status"], "split_required": row["split_required"],
            **{f"{fw}_status": row[f"{fw}_status"] for fw in FRAMEWORKS},
            **{f"{fw}_detected": int(evidence[fw]["detected"]) for fw in FRAMEWORKS},
        })
    audit_summary = {
        "audited_apks": len(audit), "primary_apks": len(joined),
        "excluded_development_apks": len(extra), "development_apks": len(development),
        "excluded_sha256": sorted(extra), "rules_version": RULES_VERSION,
        "audit_run_signatures": dict(sorted(Counter(r["run_signature"] for r in audit_rows).items())),
        "primary_scan_status": dict(sorted(Counter(r["scan_status"] for r in joined).items())),
        "all_row_checksums_valid": True, "all_packages_match": True,
    }
    return joined, audit_summary


def state_summary(rows, field):
    counts = Counter(r[field] for r in rows)
    return {"n": len(rows), "counts": {state: counts[state] for state in STATES},
            "shares_percent": {state: 100 * counts[state] / len(rows) if rows else None
                               for state in STATES}}


def aggregate(joined, audit_summary):
    result = {"population": audit_summary,
              "all_states": state_summary(joined, "core_status"),
              "by_prediction_group": {}, "by_class": {}, "frameworks": {}}
    for group in GROUPS:
        result["by_prediction_group"][group] = state_summary(
            [r for r in joined if r["prediction_group"] == group], "core_status")
    for label in CLASSES:
        result["by_class"][label] = state_summary(
            [r for r in joined if r["predicted_class"] == label], "core_status")
    for fw in FRAMEWORKS:
        detected = [r for r in joined if r[f"{fw}_detected"]]
        comparisons = {}
        for state in ("CORE_MISSING", "CORE_PRESENT"):
            rows = [r for r in detected if r[f"{fw}_status"] == state]
            c5 = sum(r["predicted_class"] == "C5" for r in rows)
            comparisons[state] = {"n": len(rows), "c5": c5, "c1_c4": len(rows) - c5,
                                  "c5_share_percent": 100 * c5 / len(rows) if rows else None}
        missing, present = (comparisons[state] for state in ("CORE_MISSING", "CORE_PRESENT"))
        result["frameworks"][fw] = {
            "detected": state_summary(detected, f"{fw}_status"),
            "by_prediction_group": {
                group: state_summary([r for r in detected if r["prediction_group"] == group],
                                     f"{fw}_status") for group in GROUPS},
            "unknown_without_confirmed_framework_detection": sum(
                r[f"{fw}_status"] == "UNKNOWN" and not r[f"{fw}_detected"] for r in joined),
            "missing_present_comparison": comparisons,
            "c5_share_difference_percentage_points": (
                missing["c5_share_percent"] - present["c5_share_percent"]
                if missing["n"] and present["n"] else None),
        }
    missing = [r for r in joined if r["core_status"] == "CORE_MISSING"]
    c5 = [r for r in joined if r["predicted_class"] == "C5"]
    result["missing_files_and_signals"] = {
        "missing_apks": len(missing),
        "split_required_in_missing_apks": dict(sorted(Counter(r["split_required"] for r in missing).items())),
        "zero_signal_c5": sum(r["signal_count"] == 0 for r in c5),
        "zero_signal_and_missing_c5": sum(r["signal_count"] == 0 and r["core_status"] == "CORE_MISSING"
                                          for r in c5),
    }
    return result


def render_flutter_figure(result, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    font = None
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            font = family
            break
        except ValueError:
            continue
    require(font is not None, "A supported Chinese font is required for the figure")
    groups = result["frameworks"]["flutter"]["missing_present_comparison"]
    rows = [groups[state] for state in ("CORE_MISSING", "CORE_PRESENT")]
    require(all(row["n"] for row in rows), "Both Flutter file states are required for this plot")
    labels = [f"核心业务文件缺失\n{rows[0]['c5']:,} / {rows[0]['n']:,}",
              f"识别到核心业务文件\n{rows[1]['c5']:,} / {rows[1]['n']:,}"]
    with plt.rc_context({"font.family": font, "font.size": 10.5, "svg.fonttype": "path",
                         "text.color": "#203040", "axes.labelcolor": "#203040"}):
        fig, ax = plt.subplots(figsize=(8.2, 3.25))
        fig.subplots_adjust(left=.30, right=.97, bottom=.25, top=.76)
        values = [row["c5_share_percent"] for row in rows]
        ax.barh([0, 1], values, height=.48, color="#68788b", zorder=3)
        ax.set_yticks([0, 1], labels)
        ax.set_ylim(1.65, -.65)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xlabel("相应文件状态组中预测为 C5 的比例", labelpad=9)
        ax.grid(axis="x", color="#dce3e8", linewidth=.75, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a2abb5")
        ax.tick_params(axis="y", length=0, pad=10)
        for y, value in enumerate(values):
            ax.text(value - 2, y, f"{value:.2f}%", ha="right", va="center",
                    color="white", fontweight="bold", fontsize=12)
        fig.text(.05, .94, "Flutter 核心业务文件状态与 C5 预测", va="top",
                 fontsize=14, fontweight="bold")
        fig.text(.05, .85, "同一框架内，按所获 APK 的业务文件状态分组", va="top",
                 fontsize=10, color="#596371")
        fig.text(.05, .055, "左侧计数：C5 预测数 / 该文件状态组的 APK 总数。", fontsize=9,
                 color="#596371")
        fig.canvas.draw()
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        for extension in ("png", "svg"):
            path = output_dir / f"paper_rq5_flutter_core_files_zh.{extension}"
            fig.savefig(path, dpi=300, facecolor="white")
            outputs.append(str(path.resolve()))
        plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--development-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    joined, audit_summary = load_joined(args.audit_csv, args.predictions_csv, args.development_jsonl)
    result = aggregate(joined, audit_summary)
    sources = {"core_file_audit": args.audit_csv, "predictions": args.predictions_csv,
               "development_apks": args.development_jsonl,
               "analysis_script": Path(__file__),
               "audit_script": Path(__file__).with_name("audit_apk_core_files.py")}
    result["inputs"] = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
                        for name, path in sources.items()}
    result["interpretation"] = {
        "unit": "The supplied individual APK, not the complete installed application",
        "not_detected": "The three inspected frameworks were not identified; completeness is not implied",
        "core_present": "A supported business payload was found; completeness is not implied",
        "unknown": "Unresolved file state or incomplete inspection; not counted as missing",
        "association": "File-state comparisons describe predictions, not ground-truth false negatives",
    }
    result["figure_outputs"] = render_flutter_figure(result, args.figure_dir) if args.figure_dir else []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "joined_statuses.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(joined[0]))
        writer.writeheader()
        writer.writerows(joined)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    print(f"PRIMARY_APKS {len(joined)}; EXCLUDED_DEVELOPMENT_APKS {audit_summary['excluded_development_apks']}")
    for group, row in result["by_prediction_group"].items():
        print(f"{group} CORE_MISSING {row['counts']['CORE_MISSING']}/{row['n']} "
              f"({row['shares_percent']['CORE_MISSING']:.2f}%)")
    print(summary_path.resolve())
    for path in result["figure_outputs"]:
        print(path)


if __name__ == "__main__":
    main()
