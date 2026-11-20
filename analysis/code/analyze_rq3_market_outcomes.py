"""Reproduce RQ3 from the frozen market metadata, labels, and store records."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata, spearmanr


ARCH = ("C1", "C2", "C3", "C4")
METRICS = ("downloads", "has_rating", "stars", "ratings_count", "comment_count")
HISTORICAL = {"wayback_google_play_page", "appgoblin_free_live_store_apps_snapshot"}
BEST_FIT = "AI_DESCRIPTION_REVIEW_BEST_FIT"
SEED = 20261120


@dataclass(frozen=True)
class App:
    package: str
    sha256: str
    architecture: str
    category: str
    source: str
    developer_group: str
    capture: date
    upload: date
    downloads: int
    stars: float | None
    ratings_count: int
    comment_count: int
    score: float
    same_package_as_training: bool

    @property
    def has_rating(self):
        return int(self.stars is not None)

    @property
    def lag(self):
        return (self.capture - self.upload).days

    @property
    def has_store_category(self):
        return self.source.startswith("google_play_web_") or self.source in HISTORICAL


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            pkg = row["package_name"]
            require(pkg and pkg not in rows and None not in row and None not in row.values(),
                    f"Duplicate or malformed package in {path.name}: {pkg}")
            rows[pkg] = row
    return rows


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def download_band(label):
    m = re.fullmatch(r"([0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)\+ downloads", label)
    require(m is not None, f"Invalid download bracket: {label!r}")
    return int(m[1].replace(",", ""))


def upload_date(raw_date):
    for fmt in ("%d %b %Y", "%b %d, %Y", "%d %B %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(raw_date.replace("Sept", "Sep"), fmt).date()
        except ValueError:
            pass
    raise ValueError(f"Unrecognized upload date: {raw_date!r}")


def load_inputs(root):
    files = (
        "rq1_architecture_predictions.csv", "rq3_metadata.csv", "package_categories.csv",
        "google_play_apps_llm_candidates_full_records.jsonl",
    )
    predictions, metadata, categories = (read_csv(root / name) for name in files[:3])
    require(categories.keys() == metadata.keys() and predictions.keys() <= metadata.keys(),
            "Input package sets disagree")
    require(all(r["predicted_class"] in (*ARCH, "C5") for r in predictions.values()),
            "Unexpected predicted class")
    store_records = set()
    apps = []
    unusual_counts = Counter()
    with (root / files[3]).open(encoding="utf-8-sig") as f:
        for line in f:
            raw = json.loads(line)
            pkg = raw["docid"]
            require(pkg in metadata and pkg not in store_records, f"Unexpected raw package: {pkg}")
            store_records.add(pkg)
            m = metadata[pkg]
            c = categories[pkg]
            a = raw["details"]["appDetails"]
            rating = raw["aggregateRating"]
            capture = datetime.fromisoformat(m["metadata_date"]).date()
            upload = date.fromisoformat(m["version_upload_date"])
            stars = float(m["star_rating"]) if m["star_rating"] else None
            n, comments = int(m["ratings_count"]), int(m["comment_count"])
            band = download_band(m["downloads_band"])
            require(c["category"] == m["category"] and m["category"] not in ("", "UNKNOWN"),
                    f"Unresolved or conflicting category: {pkg}")
            require(
                a["packageName"] == pkg and int(a["versionCode"]) == int(m["version_code"])
                and raw["az_metadata_date"] == m["metadata_date"]
                and upload_date(a["uploadDate"]) == upload <= capture
                and a["numDownloads"] == m["downloads_band"]
                and int(rating["ratingsCount"]) == n >= 0
                and int(rating["commentCount"]) == comments >= 0
                and m["is_unrated"] == str(int(n == 0))
                and ((n == 0 and stars is None)
                     or (n > 0 and stars is not None and 1 <= stars <= 5
                         and stars == float(rating["starRating"]))),
                f"Raw and normalized store fields disagree: {pkg}",
            )
            p = predictions.get(pkg)
            if comments > n:
                unusual_counts[p["predicted_class"] if p else "not_analyzed"] += 1
            if p is None:
                continue
            require(
                int(p["version_code"]) == int(m["version_code"])
                and p["metadata_date"] == m["metadata_date"]
                and re.fullmatch(r"[a-fA-F0-9]{64}", p["sha256"])
                and p["sha256"].lower() == c["sha256"].lower(),
                f"Prediction does not refer to matched APK and store record: {pkg}",
            )
            if p["predicted_class"] not in ARCH:
                continue
            dev = raw["creator"].strip().casefold()
            group = "developer:" + dev if dev else "package:" + pkg
            apps.append(App(pkg, p["sha256"].lower(), p["predicted_class"], m["category"],
                            m["category_source"], group, capture, upload, band, stars, n, comments,
                            float(p["max_score"]), p["same_package_as_training"] == "1"))
    require(store_records == metadata.keys(), "Raw records do not cover the metadata")
    require(len({a.sha256 for a in apps}) == len(apps), "Repeated APK hash in target sample")
    return sorted(apps, key=lambda a: a.package), {
        "candidate_records": len(metadata), "matched_predictions": len(predictions),
        "raw_market_field_checks": len(store_records),
        "comments_gt_ratings_count": dict(unusual_counts),
        "sha256": {name: checksum(root / name) for name in files},
    }


def strata_by_capture(app):
    return app.category, app.capture.year


def strata_by_download_band(app):
    return app.category, app.capture.year, app.downloads


def group_pairs(apps, metric, pair=("C1", "C2"), strata=strata_by_capture, min_ratings=1):
    buckets = defaultdict(lambda: ([], []))
    for i, app in enumerate(apps):
        if app.architecture not in pair:
            continue
        if metric == "stars" and (app.stars is None or app.ratings_count < min_ratings):
            continue
        buckets[strata(app)][app.architecture == pair[1]].append(i)
    return [(np.array(a, dtype=int), np.array(b, dtype=int))
            for _, (a, b) in sorted(buckets.items()) if a and b]


def pair_summary(apps, metric, groups, weighting="pairs"):
    v = np.array([getattr(app, metric) for app in apps], dtype=float)
    won, lost, tied, weighted, weights = 0, 0, 0, 0.0, 0
    for a, b in groups:
        sorted_a = np.sort(v[a])
        w = int(np.searchsorted(sorted_a, v[b], side="left").sum())
        lt = int(np.searchsorted(sorted_a, v[b], side="right").sum())
        n = a.size * b.size
        t = lt - w
        won += w
        lost += n - lt
        tied += t
        weight = n if weighting == "pairs" else a.size + b.size
        weighted += weight * (w + t/2) / n
        weights += weight
    n = won + lost + tied
    return {"score": weighted/weights if weights else None, "pairs": n,
            "n_first": sum(a.size for a, _ in groups), "n_second": sum(b.size for _, b in groups),
            "strata": len(groups), "higher": won/n if n else None,
            "lower": lost/n if n else None, "tied": tied/n if n else None}


def binary_rates(apps, metric, groups):
    """Use the same stratum distribution for both rates."""
    vals = np.array([getattr(a, metric) for a in apps], dtype=float)
    pair_counts = np.array([len(a)*len(b) for a, b in groups])
    rates = np.array([(vals[a].mean(), vals[b].mean()) for a, b in groups])
    first, second = np.average(rates, weights=pair_counts, axis=0)
    return {"c1_rate": float(first), "c2_rate": float(second), "difference": float(second-first)}


def bootstrap(apps, metric, groups, weights):
    """Resample whole developer-name groups and recompute numerator and denominator."""
    v = np.array([getattr(app, metric) for app in apps], dtype=float)
    numerator = np.zeros(len(weights))
    denominator = np.zeros(len(weights), dtype=np.int64)
    for a, b in groups:
        a = a[np.argsort(v[a], kind="stable")]
        left = np.searchsorted(v[a], v[b], side="left")
        right = np.searchsorted(v[a], v[b], side="right")
        ca = np.column_stack((np.zeros(len(weights), dtype=np.int64),
                              np.cumsum(weights[:, a], axis=1, dtype=np.int64)))
        wb = weights[:, b].astype(np.int64)
        numerator += (wb * (ca[:, left] + ca[:, right])).sum(1) / 2
        denominator += ca[:, -1] * wb.sum(1)
    valid = denominator > 0
    require(valid.all(), f"No comparable pair in some bootstrap replicates for {metric}")
    return np.quantile(numerator / denominator, [0.025, 0.975]).tolist()


def permutation(apps, metric, groups, reps, rng):
    """Conditional randomization of APK labels within category/year strata."""
    v = np.array([getattr(a, metric) for a in apps], dtype=float)
    obs = 0.0
    total_pairs = 0
    simulated = np.zeros(reps)
    for i, j in groups:
        n1, n2 = len(i), len(j)
        ranks = rankdata(np.r_[v[i], v[j]])
        offset = n2*(n2+1)/2
        obs += ranks[n1:].sum() - offset
        total_pairs += n1*n2
        if np.all(ranks == ranks[0]):
            simulated += n1*n2/2
            continue
        size = min(n1, n2)
        for start in range(0, reps, 500):
            stop = min(start + 500, reps)
            sample = rng.random((stop-start, n1+n2))
            which = np.argpartition(sample, size-1, axis=1)[:, :size]
            rank_sum = ranks[which].sum(1)
            if n1 < n2:
                rank_sum = ranks.sum() - rank_sum
            simulated[start:stop] += rank_sum - offset
    n_more = int(np.count_nonzero(np.abs(simulated-total_pairs/2) >= abs(obs-total_pairs/2)-1e-10))
    return (n_more+1)/(reps+1), obs/total_pairs


def holm(p_values):
    adjusted, last = {}, 0.0
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda x: x[1])):
        last = max(last, min(1.0, (len(p_values)-i)*p))
        adjusted[name] = last
    return adjusted


def summary(apps):
    levels = sorted({a.downloads for a in apps})
    parts = {}
    for label in ARCH:
        group = [a for a in apps if a.architecture == label]
        d = [a.downloads for a in group]
        r = [a.ratings_count for a in group]
        comments = [a.comment_count for a in group]
        stars = [a.stars for a in group if a.stars is not None]
        parts[label] = {
            "n": len(group), "downloads_quartiles": np.quantile(d, [.25,.5,.75], method="inverted_cdf").tolist(),
            "download_bands": dict(sorted(Counter(d).items())), "downloads_ge10000": sum(x >= 10000 for x in d),
            "rated_n": len(stars), "star_quartiles": np.quantile(stars, [.25,.5,.75]).tolist(),
            "ratings_quartiles": np.quantile(r, [.25,.5,.75]).tolist(),
            "comment_quartiles": np.quantile(comments, [.25,.5,.75]).tolist(),
            "ratings_ge10": sum(x >= 10 for x in r), "ratings_ge30": sum(x >= 30 for x in r),
            "zero_comments_n": sum(x == 0 for x in comments),
            "metadata_dates": [min(a.capture for a in group).isoformat(), max(a.capture for a in group).isoformat()],
        }
    return parts, levels


def analyze(apps, boot_reps, perm_reps):
    by_arch, levels = summary(apps)
    main = [a for a in apps if a.architecture in ("C1","C2")]
    devs = sorted({a.developer_group for a in main})
    dev_index = {g: i for i, g in enumerate(devs)}
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(len(devs), np.ones(len(devs))/len(devs), size=boot_reps).astype(np.int16)
    weights = counts[:, [dev_index[a.developer_group] for a in main]]
    del counts
    rng = np.random.default_rng(SEED+1)
    primary = {}
    for met in METRICS:
        groups = group_pairs(main, met)
        row = pair_summary(main, met, groups)
        raw = pair_summary(main, met, group_pairs(main, met, strata=lambda a: ()))
        p, point = permutation(main, met, groups, perm_reps, rng)
        require(np.isclose(row["score"], point, rtol=0, atol=1e-12), f"Rank computation mismatch: {met}")
        row.update(raw_score=raw["score"], ci95_group_bootstrap=bootstrap(main, met, groups, weights),
                   p_within_strata_app_label=p)
        primary[met] = row
    adjusted = holm({k: r["p_within_strata_app_label"] for k, r in primary.items()})
    for met, p in adjusted.items():
        primary[met]["p_holm_app_label"] = p

    common = group_pairs(main, "downloads")
    raw_group = group_pairs(main, "downloads", strata=lambda a: ())
    milestones = {}
    for band in (1000, 10000, 100000):
        binary = [replace(a, downloads=int(a.downloads >= band)) for a in main]
        milestones[band] = {
            "raw": binary_rates(binary, "downloads", raw_group),
            "stratified": binary_rates(binary, "downloads", common),
            "ci95_difference": [2*x-1 for x in bootstrap(binary, "downloads", common, weights)],
        }

    feedback_same_band = {}
    for met in ("has_rating", "ratings_count", "comment_count", "stars"):
        groups = group_pairs(main, met, strata=strata_by_download_band)
        row = pair_summary(main, met, groups)
        row["ci95_group_bootstrap"] = bootstrap(main, met, groups, weights)
        if met == "has_rating":
            row["rates"] = binary_rates(main, met, groups)
            row["ci95_rate_difference"] = [2*x-1 for x in row["ci95_group_bootstrap"]]
        feedback_same_band[met] = row

    representatives = {}
    for a in sorted(main, key=lambda x: x.sha256):
        representatives.setdefault(a.developer_group, a)
    scenarios = [
        ("store_category_only", [a for a in main if a.has_store_category], strata_by_capture, "pairs"),
        ("no_best_fit_labels", [a for a in main if a.source != BEST_FIT], strata_by_capture, "pairs"),
        ("no_same_package_as_training", [a for a in main if not a.same_package_as_training], strata_by_capture, "pairs"),
        ("version_upload_year", main, lambda a: (a.category, a.upload.year), "pairs"),
        ("capture_year_and_version_lag", main,
         lambda a: (a.category, a.capture.year, 0 if a.lag <= 30 else 1 if a.lag <= 90 else 2), "pairs"),
        ("version_lag_at_most_365d", [a for a in main if a.lag <= 365], strata_by_capture, "pairs"),
        ("one_per_developer_name", list(representatives.values()), strata_by_capture, "pairs"),
        ("strata_weighted_by_app_count", main, strata_by_capture, "apps"),
    ]
    sensitivity = {}
    for name, subset, strat, weighting in scenarios:
        sensitivity[name] = {m: pair_summary(subset, m, group_pairs(subset, m, strata=strat), weighting)
                             for m in METRICS}
    for minimum in (10, 30):
        sensitivity[f"stars_at_least_{minimum}_ratings"] = {
            "stars": pair_summary(main, "stars", group_pairs(main, "stars", min_ratings=minimum))
        }
    for cutoff in (0.6, 0.8):
        subset = [a for a in main if a.score >= cutoff]
        sensitivity[f"score_at_least_{cutoff:.1f}"] = {
            m: pair_summary(subset, m, group_pairs(subset, m)) for m in ("downloads", "stars")
        }
        sensitivity[f"score_at_least_{cutoff:.1f}"]["available_arch"] = dict(Counter(a.architecture for a in subset))
    other_pairs = {}
    for pair in combinations(ARCH, 2):
        row = pair_summary(apps, "downloads", group_pairs(apps, "downloads", pair=pair))
        other_pairs["-".join(pair)] = row
    require(np.isclose(primary["downloads"]["raw_score"],
                       mannwhitneyu([a.downloads for a in main if a.architecture=="C2"],
                                   [a.downloads for a in main if a.architecture=="C1"]).statistic /
                       (by_arch["C1"]["n"]*by_arch["C2"]["n"]), atol=1e-12, rtol=0),
            "Independent unstratified rank calculation disagrees")
    return {
        "by_architecture": by_arch, "download_bands": levels, "primary_c2_vs_c1": primary,
        "download_milestones_c2_vs_c1": milestones, "feedback_same_download_band": feedback_same_band,
        "sensitivity": sensitivity, "exploratory_download_pairs": other_pairs,
        "n_target": len(apps), "n_rated": sum(a.has_rating for a in apps),
        "n_unrated": sum(not a.has_rating for a in apps), "developer_name_groups_c1c2": len(devs),
        "ratings_comments_spearman": float(spearmanr([a.ratings_count for a in apps],
                                                     [a.comment_count for a in apps]).statistic),
        "simulation": {"seed": SEED, "bootstrap_reps": boot_reps, "permutation_reps": perm_reps},
    }


def render_figure(result, output, font_path=None, bold_font_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    def regular(size):
        return FontProperties(fname=font_path, size=size)

    def bold(size):
        return FontProperties(fname=bold_font_path or font_path, size=size, weight="bold")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    ink, muted, grid = "#1D283C", "#526078", "#DCE3ED"
    colors = ("#2D61AD", "#15877D", "#C58222", "#8663B5")
    fig, (downloads, effects) = plt.subplots(
        1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": (1, 1.06)}
    )
    fig.subplots_adjust(left=.076, right=.963, top=.714, bottom=.255, wspace=.42)
    fig.text(.068, .944, "LLM 集成架构与市场采用、用户反馈", fontproperties=bold(19), color=ink, va="top")
    fig.text(.069, .87, f"Google Play 元数据采集时的应用级指标  |  {result['n_target']:,} 个目标架构预测",
             fontproperties=regular(10.5), color=muted, va="top")

    bands = result["download_bands"]
    x = np.arange(len(bands))
    labels = ("C1 直连", "C2 服务端介导", "C3 网页交互", "C4 端侧推理")
    for arch, label, color, style in zip(ARCH, labels, colors, ("-", "-", "--", ":")):
        row = result["by_architecture"][arch]
        frequencies = [row["download_bands"].get(k, 0) for k in bands]
        require(sum(frequencies) == row["n"], f"Download plot counts do not match: {arch}")
        shares = 100 * np.cumsum(frequencies[::-1])[::-1] / row["n"]
        downloads.step(x, shares, where="post", color=color, linewidth=1.9, linestyle=style,
                       label=f"{label} (n={row['n']:,})")
    show = {0: "0+", 10: "10+", 1000: "1k+", 10000: "10k+", 1000000: "1m+",
            100000000: "100m+", 10000000000: "10b+"}
    ticks = [k for k in show if k in bands]
    downloads.set_xlim(0, len(bands)-1)
    downloads.set_ylim(0, 102)
    downloads.set_xticks([bands.index(k) for k in ticks], [show[k] for k in ticks])
    downloads.set_yticks([0, 25, 50, 75, 100])
    downloads.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    downloads.set_title("A  达到各下载档位的应用占比", loc="left", fontproperties=bold(12), color=ink, pad=12)
    downloads.set_xlabel("下载档位（按顺序等距排列）", fontproperties=regular(9.4), color=muted, labelpad=8)
    downloads.grid(axis="y", color=grid, linewidth=.65)
    downloads.legend(ncol=2, loc="upper left", bbox_to_anchor=(-.09, -.23), frameon=False,
                     prop=regular(8.5), columnspacing=1.12, handlelength=1.55, handletextpad=.46,
                     labelcolor=ink, borderaxespad=0)

    metrics = ("downloads", "has_rating", "ratings_count", "comment_count", "stars")
    y = np.arange(len(metrics))
    gray = "#68758A"
    for i, metric in enumerate(metrics):
        row = result["primary_c2_vs_c1"][metric]
        lo, hi = 100 * np.array(row["ci95_group_bootstrap"])
        point, raw = 100 * row["score"], 100 * row["raw_score"]
        effects.hlines(i, lo, hi, colors=colors[0], linewidth=2.25, zorder=3)
        effects.plot(point, i, marker="o", markersize=5.8, markeredgewidth=0, color=colors[0], zorder=4)
        effects.plot(raw, i, marker="D", markersize=5, markerfacecolor="white",
                     markeredgecolor=gray, markeredgewidth=1.3, zorder=4)
        effects.text(65.55, i, f"{point:.1f}%", va="center", color=ink, fontsize=9)
    effects.axvline(50, color="#98A5BA", linewidth=1, linestyle="--", zorder=1)
    effects.set_xlim(44, 69)
    effects.set_ylim(4.58, -.58)
    effects.set_xticks([45, 50, 55, 60, 65])
    effects.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    effects.set_yticks(y, ["下载档位", "有评分", "评分人数", "评论数", "星级"], fontproperties=regular(9.4))
    effects.set_title("B  C2 对 C1 的市场与反馈比较", loc="left", fontproperties=bold(12), color=ink, pad=12)
    effects.set_xlabel("C2 对 C1 的比较得分（相同计半）", fontproperties=regular(9.4), color=muted, labelpad=8)
    effects.grid(axis="x", color=grid, linewidth=.65)
    effects.legend(handles=[
        Line2D([], [], color=gray, marker="D", markerfacecolor="white", linestyle="", markersize=5, label="原始比较"),
        Line2D([], [], color=colors[0], marker="o", markersize=5, label="分层比较及 95% 区间"),
    ], loc="upper left", bbox_to_anchor=(-.01, -.23), ncol=2, frameon=False, prop=regular(8.5),
        labelcolor=ink, columnspacing=1, handlelength=1.45, handletextpad=.4, borderaxespad=0)
    for ax in (downloads, effects):
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", colors=muted, length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.068, .027, "分层依据功能类别与元数据采集年份。区间按开发者显示名称分组重抽样；星级仅使用有评分应用。",
             fontproperties=regular(8.5), color=muted)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Write aggregate results as JSON; omitted means stdout.")
    parser.add_argument("--figure", type=Path, help="Optionally generate a Chinese summary figure (PNG).")
    parser.add_argument("--figure-font", type=Path, help="Font file with Chinese glyphs, if needed.")
    parser.add_argument("--figure-bold-font", type=Path, help="Optional bold Chinese font file.")
    parser.add_argument("--bootstrap-reps", type=int, default=9999)
    parser.add_argument("--permutation-reps", type=int, default=19999)
    args = parser.parse_args()
    if min(args.bootstrap_reps, args.permutation_reps) < 1:
        parser.error("Resampling counts must be positive.")
    if args.output and args.output.exists():
        parser.error("Output already exists; choose a new path.")
    if args.figure and args.figure.exists():
        parser.error("Figure already exists; choose a new path.")
    apps, inputs = load_inputs(args.data_dir)
    result = analyze(apps, args.bootstrap_reps, args.permutation_reps)
    result["inputs"] = inputs
    if args.figure:
        render_figure(result, args.figure, args.figure_font, args.figure_bold_font)
    encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(encoded)
        print(f"Saved RQ3 results for {len(apps):,} target APKs: {args.output}")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
