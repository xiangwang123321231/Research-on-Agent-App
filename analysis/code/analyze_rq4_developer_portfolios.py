"""Reproduce RQ4 portfolio agreement, technical overlap, and the checked APK pair."""

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from analyze_rq3_market_outcomes import ARCH, SEED, checksum, load_inputs, read_csv, require


PUBLIC_HOSTS = {
    "app-ads-txt.com", "blogger.com", "blogspot.com", "facebook.com", "forms.gle",
    "github.com", "github.io", "google.com", "instagram.com", "linkedin.com", "linktr.ee",
    "medium.com", "notion.site", "pages.dev", "t.me", "twitter.com", "wa.me",
    "web.app", "wixsite.com", "wordpress.com", "x.com", "youtube.com",
}
PROFILES = {
    "api_provider": ("remote_endpoints", "provider", {"api_domain_signal"}),
    "sdk_package": ("sdk_references", "package_or_token", {"package_reference"}),
    "configured_model": ("model_candidates", "normalized_model_id",
                         {"configured", "api_path", "artifact_metadata"}),
    "webview_service": ("webview_targets", "service", {"webview_llm_target"}),
    "local_runtime": ("local_runtime_candidates", "runtime_family",
                      {"native_library_path", "native_llm_library", "on_device_sdk"}),
}
CASE_PACKAGES = ("com.cooking.chickenrecipes", "com.cooking.saladrecipes")
ASSISTANT = "Lcom/recipebook/library/aiassistant/AssistantActivity"


def normalize(value):
    return " ".join((value or "").split()).casefold()


def website_host(value):
    url = value.strip()
    if not url:
        return ""
    try:
        host = (urlsplit(url if "://" in url else "//" + url).hostname or "")
    except ValueError:
        return ""
    host = host.lower().rstrip(".").removeprefix("www.")
    if "." not in host or any(host == d or host.endswith("." + d) for d in PUBLIC_HOSTS):
        return ""
    return host


def load_developer_fields(data_dir, apps):
    candidates = {app.package for app in apps}
    fields = {}
    path = data_dir / "google_play_apps_llm_candidates_full_records.jsonl"
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            row = json.loads(line)
            pkg = row["docid"]
            if pkg not in candidates:
                continue
            details = row["details"]["appDetails"]
            name = normalize(row["creator"])
            require(name and name == normalize(details["developerName"]),
                    f"Missing or inconsistent developer name for {pkg}")
            email = normalize(details.get("developerEmail"))
            if not re.fullmatch(r"[^\s@,;<>]+@[^\s@,;<>.]+(?:\.[^\s@,;<>.]+)+", email):
                email = ""
            fields[pkg] = (name, email, website_host(details.get("developerWebsite") or ""),
                           normalize(details.get("developerAddress")))
    require(fields.keys() == candidates, "Developer records do not cover the RQ4 cohort")
    return [fields[app.package] for app in apps]


def alias_sensitivity(fields):
    names = {name for name, _, _, _ in fields}
    component = {name: name for name in names}
    by_email, supporting = defaultdict(set), defaultdict(set)
    for name, email, host, address in fields:
        if email:
            by_email[email].add(name)
            if host:
                supporting[email, "host", host].add(name)
            if address:
                supporting[email, "address", address].add(name)

    def representative(name):
        while component[name] != name:
            name = component[name]
        return name

    evidence_groups = {key: linked for key, linked in supporting.items() if len(linked) >= 2}
    for linked in evidence_groups.values():
        roots = sorted({representative(name) for name in linked})
        for root in roots[1:]:
            component[root] = roots[0]
    groups = Counter(representative(name) for name in names)
    return [representative(name) for name, _, _, _ in fields], {
        "email_shared_across_names": sum(len(linked) >= 2 for linked in by_email.values()),
        "emails_with_second_field": len({key[0] for key in evidence_groups}),
        "supported_name_count": sum(size for size in groups.values() if size >= 2),
        "merged_components_by_size": dict(sorted(Counter(size for size in groups.values()
                                                        if size >= 2).items())),
    }


def groups_for(keys):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    return list(groups.values())


def portfolio_summary(groups, labels):
    multi = [g for g in groups if len(g) >= 2]
    pair_counts = np.array([len(g) * (len(g) - 1) // 2 for g in multi])
    pairs = np.array([pair for g in multi for pair in combinations(g, 2)], dtype=int).reshape(-1, 2)
    require(len(pairs), "Agreement requires at least one multi-app group")
    observed = labels[pairs[:, 0]] == labels[pairs[:, 1]]
    boundaries = np.r_[0, pair_counts.cumsum()[:-1]]
    agreement = np.add.reduceat(observed, boundaries) / pair_counts
    summary = {
        "developer_groups": len(groups),
        "multi_app_groups": len(multi),
        "apps_in_multi_groups": sum(map(len, multi)),
        "pure_multi_groups": int(np.count_nonzero(agreement == 1)),
        "sizes": dict(sorted(Counter(map(len, multi)).items())),
        "pairs": len(pairs), "same_pairs": int(observed.sum()),
        "pair_weighted": float(observed.mean()), "group_weighted": float(agreement.mean()),
    }
    return summary, pairs, np.repeat(1 / (len(multi) * pair_counts), pair_counts), agreement


def stratified_baseline(labels, strata, pairs, weights, observed, replicates, seed):
    strata_indices = [np.array(group) for group in groups_for(strata)]
    stratum_ids = np.empty(len(labels), dtype=int)
    counts = np.empty((len(strata_indices), len(ARCH)), dtype=int)
    for i, indices in enumerate(strata_indices):
        stratum_ids[indices] = i
        counts[i] = np.bincount(labels[indices], minlength=len(ARCH))
    sizes = counts.sum(axis=1)
    shares = counts / sizes[:, None]
    left, right = pairs.T
    l_stratum, r_stratum = stratum_ids[left], stratum_ids[right]
    same_stratum = l_stratum == r_stratum
    expected = (shares[l_stratum] * shares[r_stratum]).sum(axis=1)
    same_counts = counts[l_stratum[same_stratum]]
    same_sizes = sizes[l_stratum[same_stratum]]
    expected[same_stratum] = (same_counts * (same_counts - 1)).sum(axis=1) / (
        same_sizes * (same_sizes - 1))
    summary = {"strata": len(counts), "within_stratum_pairs": int(same_stratum.sum()),
               "expected_pair_weighted": float(expected.mean()),
               "expected_group_weighted": float(expected @ weights)}
    if replicates:
        rng = np.random.default_rng(seed)
        simulated = np.empty(replicates)
        shuffled = labels.copy()
        for draw in range(replicates):
            for indices in strata_indices:
                if len(indices) > 1:
                    shuffled[indices] = rng.permutation(labels[indices])
            simulated[draw] = (shuffled[left] == shuffled[right]) @ weights
        exceedances = int(np.count_nonzero(simulated >= observed - 1e-12))
        summary.update(permutations=replicates, exceedances=exceedances,
                       p_one_sided=(exceedances + 1) / (replicates + 1),
                       null_percentiles_95=np.quantile(simulated, [0.025, 0.975]).tolist())
    return summary


def technical_overlap(evidence_dir, apps, pairs, names):
    profiles, duplicate_hashes, files = {}, set(), {}
    wanted = {app.sha256 for app in apps}
    paths = sorted(evidence_dir.glob("apks*/apks*.research_evidence.jsonl"))
    require(paths, "No research evidence files found")
    versions = set()
    for path in paths:
        files[path.relative_to(evidence_dir).as_posix()] = checksum(path)
        with path.open(encoding="utf-8-sig") as source:
            for line in source:
                row = json.loads(line)
                sha = row["sha256"].lower()
                if sha not in wanted:
                    continue
                evidence = row["research_evidence"]
                require(evidence["status"] == "success", f"Incomplete research evidence for {sha}")
                versions.add((evidence["schema_version"], evidence["registry_version"]))
                profile = {key: {entry[field] for entry in evidence[section]
                                 if entry[field] and roles.intersection(entry["evidence_roles"])}
                           for key, (section, field, roles) in PROFILES.items()}
                if sha in profiles:
                    duplicate_hashes.add(sha)
                    profile = {key: values & profiles[sha][key] for key, values in profile.items()}
                profiles[sha] = profile
    require(profiles.keys() == wanted and len(versions) == 1, "Missing or mixed research evidence")
    result = {"applications_covered": len(profiles), "versions": sorted(versions),
              "duplicate_hashes_in_cohort": len(duplicate_hashes), "files_sha256": files,
              "dimensions": {}}
    for key in PROFILES:
        values = [profiles[app.sha256][key] for app in apps]
        shared_items = Counter()
        by_arch = defaultdict(Counter)
        comparable_groups, overlapping_groups = set(), set()
        for i, j in pairs:
            if values[i] and values[j]:
                comparable_groups.add(names[i])
                group = "/".join(sorted((apps[i].architecture, apps[j].architecture)))
                common = values[i] & values[j]
                by_arch[group]["both_observed"] += 1
                by_arch[group]["has_overlap"] += bool(common)
                if common:
                    overlapping_groups.add(names[i])
                shared_items.update(common)
        result["dimensions"][key] = {
            "observed_apps": sum(map(bool, values)),
            "both_observed_pairs": sum(counts["both_observed"] for counts in by_arch.values()),
            "overlapping_pairs": sum(counts["has_overlap"] for counts in by_arch.values()),
            "comparable_groups": len(comparable_groups),
            "overlapping_groups": len(overlapping_groups),
            "by_architecture_pair": dict(sorted(by_arch.items())),
        }
        if key in {"api_provider", "webview_service"}:
            result["dimensions"][key]["shared_public_services"] = dict(shared_items.most_common())
    return result


def check_apk_case(apk_dir, apps, fields, predictions):
    from androguard.core.apk import APK
    from androguard.core.dex import DEX
    from loguru import logger

    logger.disable("androguard")
    logging.getLogger("androguard").setLevel(logging.ERROR)
    by_package = {app.package: (app, fields[i][0]) for i, app in enumerate(apps)}
    files_by_stem = {path.stem.lower(): path for path in apk_dir.glob("*.apk")}
    review = []
    methods, classes, certificates = [], [], []
    for pkg in CASE_PACKAGES:
        app, name = by_package[pkg]
        prediction = predictions[pkg]
        path = files_by_stem[app.sha256]
        require(checksum(path) == app.sha256, f"APK digest mismatch for {pkg}")
        apk = APK(str(path))
        version_code = int(apk.get_androidversion_code())
        require(apk.is_valid_APK() and apk.get_package() == pkg
                and version_code == int(prediction["version_code"]), f"Manifest mismatch for {pkg}")
        class_names = set()
        opcodes = {}
        dex_count = 0
        for raw_dex in apk.get_all_dex():
            dex_count += 1
            for cls in DEX(raw_dex).get_classes():
                cls_name = cls.get_name()
                if not (cls_name == ASSISTANT + ";" or cls_name.startswith(ASSISTANT + "$")):
                    continue
                class_names.add(cls_name)
                for method in cls.get_methods():
                    if method.get_code() is not None:
                        signature = (cls_name, method.get_name(), method.get_descriptor())
                        require(signature not in opcodes, f"Repeated DEX method signature for {pkg}")
                        opcodes[signature] = tuple(i.get_name() for i in method.get_instructions())
        methods.append(opcodes)
        classes.append(class_names)
        certificates.append({cert.dump() for cert in apk.get_certificates()})
        review.append({"package": pkg, "version_name": apk.get_androidversion_name(),
                       "version_code": version_code, "sha256": app.sha256,
                       "developer_group": name, "architecture": app.architecture,
                       "review_id": prediction["review_id"], "manual_status": prediction["manual_status"],
                       "manual_class": prediction["manual_class"],
                       "dex_files": dex_count, "assistant_classes": len(class_names),
                       "assistant_methods_with_code": len(opcodes)})
    require(review[0]["developer_group"] == review[1]["developer_group"], "Case is not a group pair")
    common = methods[0].keys() & methods[1].keys()
    matches = [key for key in common if methods[0][key] == methods[1][key]
               and len(methods[0][key]) >= 20]
    on_create = [key for key in common if key[:2] == (ASSISTANT + ";", "onCreate")]
    require(len(on_create) == 1 and all(certificates), "Incomplete APK comparison")
    first, second = (data[on_create[0]] for data in methods)
    return {"apks": review, "shared_classes": len(classes[0] & classes[1]),
            "common_method_signatures": len(common), "exact_opcode_sequences_min_20": len(matches),
            "on_create_lengths": [len(first), len(second)],
            "on_create_opcode_similarity": SequenceMatcher(None, first, second, autojunk=False).ratio(),
            "shared_signing_certificate": bool(certificates[0] & certificates[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--case-apk-dir", type=Path)
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    require(args.permutations >= 0, "Use a non-negative number of permutations")

    apps, audit = load_inputs(args.data_dir)
    fields = load_developer_fields(args.data_dir, apps)
    names = [field[0] for field in fields]
    labels = np.array([ARCH.index(app.architecture) for app in apps])
    name_groups = groups_for(names)
    main_stats, pairs, weights, agreement = portfolio_summary(name_groups, labels)
    strata_upload = [(app.category, app.upload.year) for app in apps]
    baseline = stratified_baseline(labels, strata_upload, pairs, weights, agreement.mean(),
                                   args.permutations, args.seed)
    rng = np.random.default_rng(args.seed)
    samples = rng.choice(agreement, size=(10000, len(agreement))).mean(axis=1)
    main_stats["group_bootstrap_95"] = np.quantile(samples, [0.025, 0.975]).tolist()
    main_stats["pure_groups_by_architecture"] = dict(sorted(Counter(
        apps[g[0]].architecture for g in name_groups
        if len(g) >= 2 and np.all(labels[g] == labels[g[0]])).items()))
    main_stats["pairs_by_architecture"] = dict(sorted(Counter(
        "/".join(sorted((apps[i].architecture, apps[j].architecture))) for i, j in pairs).items()))
    result = {"cohort": dict(sorted(Counter(app.architecture for app in apps).items())),
              "input_sha256": audit["sha256"], "seed": args.seed,
              "display_name_groups": main_stats, "baseline_upload_year": baseline,
              "sensitivity": {}, "technology": technical_overlap(args.evidence_dir, apps, pairs, names)}
    subsets = {
        "exactly_two_apps": [g for g in name_groups if len(g) == 2],
        "two_to_five_apps": [g for g in name_groups if 2 <= len(g) <= 5],
        "without_five_largest": sorted(name_groups, key=len, reverse=True)[5:],
        "remove_training_package_overlap": [
            [i for i in group if not apps[i].same_package_as_training] for group in name_groups
        ],
        "require_same_name_and_email": groups_for([
            (name, email or apps[i].package) for i, (name, email, _, _) in enumerate(fields)
        ]),
    }
    merged_names, aliases = alias_sensitivity(fields)
    subsets["merge_names_on_email_and_host_or_address"] = groups_for(merged_names)
    result["alias_signals"] = aliases
    for key, groups in subsets.items():
        summary, subset_pairs, subset_weights, _ = portfolio_summary([g for g in groups if g], labels)
        # Refit label frequencies after limiting the cohort to remove training package overlap.
        if key == "remove_training_package_overlap":
            kept = np.array([not app.same_package_as_training for app in apps])
            index_map = np.cumsum(kept) - 1
            subset_pairs = index_map[subset_pairs]
            subset_labels = labels[kept]
            subset_strata = [s for s, retain in zip(strata_upload, kept) if retain]
        else:
            subset_labels, subset_strata = labels, strata_upload
        summary.update(stratified_baseline(subset_labels, subset_strata, subset_pairs, subset_weights,
                                           summary["group_weighted"], 0, args.seed))
        result["sensitivity"][key] = summary
    strata_capture = [(app.category, app.capture.year) for app in apps]
    result["baseline_capture_year"] = stratified_baseline(labels, strata_capture, pairs, weights,
                                                         agreement.mean(), 0, args.seed)
    if args.case_apk_dir:
        predictions = read_csv(args.data_dir / "rq1_architecture_predictions.csv")
        result["apk_case"] = check_apk_case(args.case_apk_dir, apps, fields, predictions)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
