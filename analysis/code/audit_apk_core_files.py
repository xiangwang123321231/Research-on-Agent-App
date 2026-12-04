#!/usr/bin/env python3
"""Audit Flutter, Unity and FireMonkey business-file presence in individual APKs.

Python 3.8+, standard library only. No decompiler or network is used.
See audit_apk_core_files_README.md for the deliberately narrow status meanings.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter


RULES_VERSION = "apk-core-files-v2"
ANDROID_NS = "http://schemas.android.com/apk/res/android"
A = "{" + ANDROID_NS + "}"
NO_INDEX = 0xFFFFFFFF
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_DEX_BYTES = 256 * 1024 * 1024
MAX_CONTAINER_BYTES = 64 * 1024 * 1024
FRAMEWORKS = ("flutter", "unity", "fmx")
FIELDS = [
    "sha256", "package_name", "apk_path", "frameworks",
    "core_status", "flutter_status", "unity_status", "fmx_status",
    "split_required", "split_name", "uses_splits", "native_abis",
    "scan_status", "evidence_json", "error", "size_bytes", "mtime_ns",
    "rules_version", "run_signature", "record_sha256",
]


class AuditError(ValueError):
    pass


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def u16(data, offset):
    if offset < 0 or offset + 2 > len(data):
        raise AuditError("truncated uint16")
    return struct.unpack_from("<H", data, offset)[0]


def u32(data, offset):
    if offset < 0 or offset + 4 > len(data):
        raise AuditError("truncated uint32")
    return struct.unpack_from("<I", data, offset)[0]


def string_pool(data, start, header_size, chunk_size):
    """Read an Android ResStringPool, including UTF-8 and UTF-16 lengths."""
    count, flags, strings_start = u32(data, start + 8), u32(data, start + 16), u32(data, start + 20)
    end = start + chunk_size
    if header_size < 28 or start + header_size + 4 * count > end:
        raise AuditError("invalid XML string pool")
    result = []
    for index in range(count):
        pos = start + strings_start + u32(data, start + header_size + 4 * index)
        if not start + strings_start <= pos < end:
            raise AuditError("XML string offset out of bounds")
        if flags & 0x100:
            for part in range(2):
                if pos >= end:
                    raise AuditError("truncated UTF-8 string length")
                length = data[pos]
                pos += 1
                if length & 0x80:
                    if pos >= end:
                        raise AuditError("truncated UTF-8 string length")
                    length = ((length & 0x7F) << 8) | data[pos]
                    pos += 1
            if pos + length >= end or data[pos + length] != 0:
                raise AuditError("truncated UTF-8 XML string")
            result.append(data[pos:pos + length].decode("utf-8", "replace"))
        else:
            length = u16(data, pos)
            pos += 2
            if length & 0x8000:
                length = ((length & 0x7FFF) << 16) | u16(data, pos)
                pos += 2
            if pos + 2 * length + 2 > end:
                raise AuditError("truncated UTF-16 XML string")
            result.append(data[pos:pos + 2 * length].decode("utf-16le", "replace"))
    return result


def parse_manifest(data):
    """Return an ElementTree for text XML or Android binary XML (AXML)."""
    if data.lstrip().startswith((b"<", b"\xef\xbb\xbf<")):
        return ET.fromstring(data)
    if len(data) < 8 or u16(data, 0) != 3 or u32(data, 4) != len(data):
        raise AuditError("unsupported or truncated AndroidManifest.xml")
    pos, strings, stack, root = u16(data, 2), [], [], None

    def string_at(index):
        if not 0 <= index < len(strings):
            raise AuditError("XML string index out of bounds")
        return strings[index]

    while pos < len(data):
        kind, header, size = u16(data, pos), u16(data, pos + 2), u32(data, pos + 4)
        if header < 8 or size < header or pos + size > len(data):
            raise AuditError("invalid XML chunk")
        if kind == 1:
            strings = string_pool(data, pos, header, size)
        elif kind == 0x0102:
            if header != 16 or size < 36:
                raise AuditError("invalid XML start element")
            ext = pos + 16
            element = ET.Element(string_at(u32(data, ext + 4)))
            attr_start, attr_size, attr_count = u16(data, ext + 8), u16(data, ext + 10), u16(data, ext + 12)
            if attr_start < 20 or attr_size < 20 or ext + attr_start + attr_size * attr_count > pos + size:
                raise AuditError("invalid XML attributes")
            for i in range(attr_count):
                attr = ext + attr_start + i * attr_size
                ns, name, raw = u32(data, attr), u32(data, attr + 4), u32(data, attr + 8)
                value_type, value = data[attr + 15], u32(data, attr + 16)
                if raw != NO_INDEX:
                    text = string_at(raw)
                elif value_type == 3:
                    text = string_at(value)
                elif value_type == 0x12:
                    text = "true" if value else "false"
                elif value_type in (0x10, 0x11):
                    text = str(value)
                else:
                    text = "@{:08x}".format(value)
                key = string_at(name)
                if ns != NO_INDEX:
                    key = "{" + string_at(ns) + "}" + key
                element.set(key, text)
            if stack:
                stack[-1].append(element)
            elif root is None:
                root = element
            else:
                raise AuditError("multiple manifest roots")
            stack.append(element)
        elif kind == 0x0103:
            if not stack or size < 24 or stack[-1].tag != string_at(u32(data, pos + 20)):
                raise AuditError("unbalanced XML end element")
            stack.pop()
        pos += size
    if root is None or stack or root.tag != "manifest":
        raise AuditError("incomplete manifest tree")
    return root


def qualified_class(name, package):
    if name.startswith("."):
        return package + name
    if name and "." not in name:
        return package + "." + name
    return name


def manifest_info(root):
    package = root.get("package", "")
    app = root.find("application")
    if not package or app is None:
        raise AuditError("manifest has no package or application")
    components, entries, metadata = [], [], []
    for node in app.iter():
        if node.tag in ("application", "activity", "activity-alias", "service", "receiver", "provider"):
            name = qualified_class(node.get(A + "targetActivity", node.get(A + "name", "")), package)
            if name:
                components.append(name)
                if node.tag == "application" or any(
                    any(a.get(A + "name") == "android.intent.action.MAIN" for a in intent.findall("action"))
                    and any(c.get(A + "name") in ("android.intent.category.LAUNCHER", "android.intent.category.LEANBACK_LAUNCHER")
                            for c in intent.findall("category")) for intent in node.findall("intent-filter")
                ):
                    entries.append(name)
            for meta in node.findall("meta-data"):
                metadata.append({"owner": name, "name": meta.get(A + "name", ""),
                                 "value": meta.get(A + "value", meta.get(A + "resource", ""))})
    required = app.get(A + "isSplitRequired", "").lower() == "true"
    required = required or any(m["name"] == "com.android.vending.splits.required"
                               and m["value"].lower() == "true" for m in metadata)
    return {"package": package, "components": components, "entry_components": entries, "metadata": metadata,
            "split_required": required, "split_name": root.get("split", ""),
            "uses_splits": [n.get(A + "name", "") for n in root.findall("uses-split")]}


def dex_classes(data):
    """Read only class descriptors and superclass tables, never method bodies."""
    if len(data) < 112 or not re.fullmatch(b"dex\\n0(?:35|37|38|39|40)\\x00", data[:8]):
        raise AuditError("unsupported DEX header/version")
    if u32(data, 32) != len(data) or u32(data, 36) != 112 or u32(data, 40) != 0x12345678:
        raise AuditError("invalid DEX size/header/endian")
    string_count, string_off = u32(data, 56), u32(data, 60)
    type_count, type_off = u32(data, 64), u32(data, 68)
    class_count, class_off = u32(data, 96), u32(data, 100)
    for count, offset, size in ((string_count, string_off, 4), (type_count, type_off, 4), (class_count, class_off, 32)):
        if count and (offset < 112 or offset + count * size > len(data)):
            raise AuditError("DEX table out of bounds")
    types = []
    for i in range(type_count):
        string_index = u32(data, type_off + i * 4)
        if string_index >= string_count:
            raise AuditError("DEX descriptor index out of bounds")
        pos = u32(data, string_off + string_index * 4)
        for j in range(5):
            if pos >= len(data):
                raise AuditError("truncated DEX string")
            byte = data[pos]
            pos += 1
            if byte < 128:
                break
        else:
            raise AuditError("invalid DEX string length")
        end = data.find(b"\x00", pos, min(len(data), pos + 65536))
        if end < 0:
            raise AuditError("unterminated DEX descriptor")
        # Android class names used here are ASCII; MUTF-8 non-ASCII is harmless.
        types.append(data[pos:end].decode("utf-8", "replace"))
    classes = {}
    for i in range(class_count):
        index, parent = u32(data, class_off + i * 32), u32(data, class_off + i * 32 + 8)
        if index >= type_count or (parent != NO_INDEX and parent >= type_count):
            raise AuditError("DEX class index out of bounds")
        classes[types[index]] = types[parent] if parent != NO_INDEX else ""
    return classes


def framework_for_class(descriptor):
    if descriptor.startswith(("Lio/flutter/embedding/android/", "Lio/flutter/app/")):
        return "flutter"
    if descriptor.startswith("Lcom/unity3d/player/"):
        return "unity"
    if descriptor.startswith("Lcom/embarcadero/firemonkey/"):
        return "fmx"
    return ""


def component_hosts(info, classes):
    hosts = {key: [] for key in FRAMEWORKS}
    for component in info["entry_components"]:
        current, seen = "L" + component.replace(".", "/") + ";", set()
        for _ in range(128):
            if not current or current in seen:
                break
            seen.add(current)
            framework = framework_for_class(current)
            if framework:
                hosts[framework].append({"component": component, "ancestor": current})
                break
            current = classes.get(current, "")
    return hosts


class Members:
    def __init__(self, archive):
        self.archive = archive
        self.files = {}
        self.warnings = []
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if name in self.files or "\\" in name or ".." in PurePosixPath(name).parts:
                self.warnings.append("ambiguous ZIP member: " + name)
            self.files[name] = member

    def read(self, name, limit):
        if self.files[name].file_size > limit:
            raise AuditError("file exceeds read limit: " + name)
        return self.archive.read(self.files[name])

    def prefix(self, name, size=32):
        with self.archive.open(self.files[name]) as stream:
            return stream.read(size)

    def named(self, basenames):
        return sorted(n for n in self.files if PurePosixPath(n).name in basenames)

    def nonempty(self, names):
        return [n for n in names if self.files[n].file_size > 0]

    def elf(self, names):
        return [n for n in names if self.files[n].file_size >= 20 and self.prefix(n, 4) == b"\x7fELF"]


def possible_payload_containers(members):
    """Ordinary image/font/animation ZIPs do not hide the three runtimes' code.

    Inspect ZIP directories in memory, never extract files onto disk. Other
    archives or unreadable containers keep an absence verdict UNKNOWN.
    """
    import io

    resource_suffixes = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg", ".json", ".ttf", ".otf", ".txt", ".xml"}
    possible = []
    for name in members.files:
        if not name.lower().endswith((".apk", ".zip", ".obb", ".unityweb")) or not members.files[name].file_size:
            continue
        if name.lower().endswith(".zip") and members.files[name].file_size <= MAX_CONTAINER_BYTES:
            try:
                with zipfile.ZipFile(io.BytesIO(members.read(name, MAX_CONTAINER_BYTES))) as inner:
                    entries = [entry for entry in inner.infolist() if not entry.is_dir() and entry.file_size
                               and not entry.filename.startswith("__MACOSX/")]
                    if all(PurePosixPath(entry.filename).suffix.lower() in resource_suffixes
                           or PurePosixPath(entry.filename).name == ".DS_Store" for entry in entries):
                        continue
            except (AuditError, zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError):
                pass
        possible.append(name)
    return possible


def verdict(detected=False, status="NOT_DETECTED", reason="", **evidence):
    return dict(detected=detected, status=status, reason=reason, **evidence)


def inspect_frameworks(members, info, classes):
    """Absence verdicts are limited to recognised packaging and explicit hosts."""
    files = sorted(members.files)
    native = [n for n in files if n.lower().endswith(".so")]
    nonempty_native = members.nonempty(native)
    hosts = component_hosts(info, classes)
    meta = info["metadata"]
    # An embedded archive could contain the files. Do not call it absent without
    # examining that container; this audit intentionally leaves it UNKNOWN.
    containers = possible_payload_containers(members)
    results = {}

    flutter_meta = [m for m in meta if m["name"] == "flutterEmbedding" or m["name"].startswith("io.flutter.")]
    flutter_assets = [n for n in files if n.startswith("assets/flutter_assets/")]
    # R8 can rename the entire Activity superclass namespace. Bind the standard
    # embedding configuration to the actual launcher, rather than treating a
    # global Flutter/plugin trace as evidence of the main business framework.
    declared_embedding = any(m["name"] == "flutterEmbedding" and m["value"] in ("1", "2") for m in flutter_meta)
    if declared_embedding:
        existing = {h["component"] for h in hosts["flutter"]}
        for m in flutter_meta:
            if (m["owner"] in info["entry_components"] and m["owner"] not in existing
                    and m["name"] in ("io.flutter.embedding.android.NormalTheme", "io.flutter.app.android.SplashScreenUntilFirstFrame")):
                hosts["flutter"].append({"component": m["owner"], "source": "launcher_embedding_metadata"})
                existing.add(m["owner"])
    aot_settings = [m for m in flutter_meta if m["name"].endswith(".aot-shared-library-name")]
    custom_names = {m["value"] for m in aot_settings if m["value"] and not m["value"].startswith("@")}
    aot_names = custom_names or {"libapp.so"}
    aot = members.named(aot_names)
    kernels = members.named({"kernel_blob.bin", "kernel_snapshot.bin"})
    snapshots = members.named({"vm_snapshot_data", "vm_snapshot_instr", "isolate_snapshot_data", "isolate_snapshot_instr"})
    snapshot_sets = {}
    for path in members.nonempty(snapshots):
        snapshot_sets.setdefault(str(PurePosixPath(path).parent), set()).add(PurePosixPath(path).name)
    full_snapshots = any(len(names) == 4 for names in snapshot_sets.values())
    flutter_detected = bool(hosts["flutter"] or flutter_meta or flutter_assets or members.named({"libflutter.so"}))
    if flutter_detected:
        evidence = dict(hosts=hosts["flutter"], metadata=flutter_meta, expected_aot_libraries=sorted(aot_names),
                        business_files=aot + kernels + snapshots)
        if members.elf(aot) or members.nonempty(kernels) or full_snapshots:
            result = verdict(True, "CORE_PRESENT", "recognised_dart_business_file_present", **evidence)
        elif aot or kernels or snapshots or any(m["value"].startswith("@") for m in aot_settings):
            result = verdict(True, "UNKNOWN", "empty_invalid_or_partial_dart_files_or_unresolved_configuration", **evidence)
        elif not hosts["flutter"]:
            result = verdict(True, "UNKNOWN", "flutter_trace_without_declared_host", **evidence)
        else:
            alternatives = [n for n in nonempty_native if PurePosixPath(n).name != "libflutter.so"]
            dill = members.nonempty([n for n in files if n.lower().endswith(".dill")])
            if (alternatives and not custom_names) or dill or containers:
                result = verdict(True, "UNKNOWN", "possible_alternative_or_embedded_business_payload", alternative_files=alternatives + dill + containers, **evidence)
            else:
                result = verdict(True, "CORE_MISSING", "flutter_host_without_dart_business_files_in_this_apk", **evidence)
        results["flutter"] = result

    # Generic Unity-related template metadata (e.g. ForwardNativeEventsToDalvik
    # in AppsGeyser) is not evidence that the app's business runs in Unity.
    unity_meta = [m for m in meta if m["name"] in {
        "unityplayer.UnityActivity", "unity.build-id", "unity.splash-mode", "unity.splash-enable"}]
    il2cpp = members.named({"libil2cpp.so"})
    unity_metadata = members.named({"global-metadata.dat"})
    unity_assets = [n for n in files if n.startswith("assets/bin/Data/")]
    managed = [n for n in files if "/managed/" in n.lower() and n.lower().endswith(".dll")]
    business_dlls = [n for n in managed if not PurePosixPath(n).name.startswith(
        ("Unity", "System", "Mono.", "Microsoft.", "I18N", "mscorlib", "netstandard", "Boo."))]
    wasm = members.nonempty([n for n in files if n.lower().endswith((".wasm", ".wasm.gz", ".wasm.br"))])
    web_data = [n for n in files if n.lower().endswith(".data") and members.prefix(n, 16) == b"UnityWebData1.0\x00"]
    web_loaders = []
    for name in files:
        if name.lower().endswith((".loader.js", "unityloader.js")):
            content = members.prefix(name, 1024 * 1024)
            if b"createUnityInstance" in content or b"UnityLoader" in content:
                web_loaders.append(name)
    web_present = bool(wasm and (web_data or web_loaders))
    unity_detected = bool(hosts["unity"] or unity_meta or il2cpp or unity_metadata or unity_assets or web_data or web_loaders)
    if unity_detected:
        evidence = dict(hosts=hosts["unity"], metadata=unity_meta, il2cpp_libraries=il2cpp,
                        il2cpp_metadata=unity_metadata, managed_business_files=business_dlls,
                        webgl_files=wasm + web_data + web_loaders)
        dll_present = any(members.files[n].file_size > 2 and members.prefix(n, 2) == b"MZ" for n in business_dlls)
        if members.elf(il2cpp) or dll_present or web_present:
            result = verdict(True, "CORE_PRESENT", "recognised_unity_business_file_present", **evidence)
        elif il2cpp or managed or wasm or web_data or web_loaders:
            result = verdict(True, "UNKNOWN", "unity_business_files_or_webgl_variant_need_separate_confirmation", **evidence)
        elif not (hosts["unity"] or any(m["owner"] in info["entry_components"] and m["name"] == "unityplayer.UnityActivity" and m["value"].lower() == "true"
                                        for m in unity_meta)):
            result = verdict(True, "UNKNOWN", "unity_trace_without_declared_host", **evidence)
        else:
            alternatives = [n for n in nonempty_native if PurePosixPath(n).name not in {"libunity.so", "libmain.so"}]
            if alternatives or containers:
                result = verdict(True, "UNKNOWN", "possible_alternative_or_embedded_business_payload", alternative_files=alternatives + containers, **evidence)
            else:
                result = verdict(True, "CORE_MISSING", "unity_host_without_native_or_managed_business_files_in_this_apk", **evidence)
        results["unity"] = result

    fmx_host_names = {h["component"] for h in hosts["fmx"]}
    fmx_trace = any(n.startswith("Lcom/embarcadero/firemonkey/") for n in classes)
    fmx_detected = bool(fmx_host_names or fmx_trace)
    if fmx_detected:
        lib_settings = [m for m in meta if m["name"] == "android.app.lib_name" and m["owner"] in fmx_host_names]
        names = {m["value"] for m in lib_settings if m["value"] and not m["value"].startswith("@")}
        expected = {n if n.startswith("lib") and n.endswith(".so") else "lib" + n + ".so" for n in names}
        business = members.named(expected)
        evidence = dict(hosts=hosts["fmx"], metadata=lib_settings, expected_libraries=sorted(expected), business_files=business)
        absent_names = sorted(n for n in expected if not members.named({n}))
        evidence["missing_declared_libraries"] = absent_names
        if expected and not absent_names and len({PurePosixPath(n).name for n in members.elf(business)}) == len(expected):
            result = verdict(True, "CORE_PRESENT", "manifest_named_fmx_business_library_present", **evidence)
        elif not fmx_host_names or containers or any(m["value"].startswith("@") for m in lib_settings):
            result = verdict(True, "UNKNOWN", "fmx_trace_or_business_payload_needs_confirmation", **evidence)
        elif absent_names:
            result = verdict(True, "CORE_MISSING", "manifest_named_fmx_business_library_absent_from_this_apk", **evidence)
        elif business:
            result = verdict(True, "UNKNOWN", "empty_or_invalid_fmx_business_library", **evidence)
        elif native:
            result = verdict(True, "UNKNOWN", "fmx_business_library_name_not_resolved", native_files=native, **evidence)
        else:
            result = verdict(True, "CORE_MISSING", "fmx_host_without_any_native_business_library_in_this_apk", **evidence)
        results["fmx"] = result

    for key in FRAMEWORKS:
        results.setdefault(key, verdict())
    return results


def empty_row(path, digest=""):
    row = {key: "" for key in FIELDS}
    row.update(sha256=digest, apk_path=str(path), scan_status="error", core_status="UNKNOWN", rules_version=RULES_VERSION)
    for key in FRAMEWORKS:
        row[key + "_status"] = "UNKNOWN"
    return row


def audit_apk(path, digest=None, hashed_stat=None):
    path = Path(path)
    before = path.stat()
    digest = digest or sha256_file(path)
    row = empty_row(path, digest)
    row.update(size_bytes=str(before.st_size), mtime_ns=str(before.st_mtime_ns))
    if hashed_stat is not None and (before.st_size, before.st_mtime_ns) != hashed_stat:
        row.update(error="APK changed between hashing and inspection", evidence_json="{}")
        return row
    try:
        with zipfile.ZipFile(path) as archive:
            members = Members(archive)
            errors = list(members.warnings)
            info = {"package": "", "components": [], "entry_components": [], "metadata": [], "split_name": "", "uses_splits": [], "split_required": None}
            try:
                info = manifest_info(parse_manifest(members.read("AndroidManifest.xml", MAX_MANIFEST_BYTES)))
            except (AuditError, ET.ParseError, KeyError, RuntimeError, zipfile.BadZipFile, OSError) as exc:
                errors.append("manifest: " + str(exc))
            classes = {}
            for name in sorted(members.files):
                if re.fullmatch(r"classes(?:[2-9]|[1-9][0-9]+)?\.dex", name):
                    try:
                        classes.update(dex_classes(members.read(name, MAX_DEX_BYTES)))
                    except (AuditError, RuntimeError, zipfile.BadZipFile, OSError) as exc:
                        errors.append(name + ": " + str(exc))
            frameworks = inspect_frameworks(members, info, classes)
            # Failed inspection is never converted into proof of physical absence.
            if errors:
                for result in frameworks.values():
                    if result["status"] in ("CORE_MISSING", "NOT_DETECTED"):
                        result.update(status="UNKNOWN", reason="inspection_incomplete")
            statuses = [r["status"] for r in frameworks.values() if r["detected"]]
            if "CORE_MISSING" in statuses:
                overall = "CORE_MISSING"
            elif "UNKNOWN" in statuses or errors:
                overall = "UNKNOWN"
            elif statuses:
                overall = "CORE_PRESENT"
            else:
                overall = "NOT_DETECTED"
            abis = sorted({PurePosixPath(n).parts[1] for n in members.files
                           if n.startswith("lib/") and len(PurePosixPath(n).parts) == 3 and n.endswith(".so")})
            row.update(package_name=info["package"] or row["package_name"],
                       frameworks=";".join(k for k in FRAMEWORKS if frameworks[k]["detected"]),
                       core_status=overall,
                       split_required="" if info["split_required"] is None else str(int(info["split_required"])),
                       split_name=info["split_name"], uses_splits=";".join(info["uses_splits"]),
                       native_abis=";".join(abis), scan_status="partial" if errors else "ok",
                       evidence_json=json_text(frameworks), error=" | ".join(errors))
            for key in FRAMEWORKS:
                row[key + "_status"] = frameworks[key]["status"]
    except (AuditError, OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        row.update(scan_status="error", core_status="UNKNOWN",
                   error=type(exc).__name__ + ": " + str(exc), evidence_json="{}")
        for key in FRAMEWORKS:
            row[key + "_status"] = "UNKNOWN"
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        row.update(scan_status="error", core_status="UNKNOWN", error="APK changed during the audit")
        for key in FRAMEWORKS:
            row[key + "_status"] = "UNKNOWN"
    return row


def row_digest(row):
    values = [str(row.get(key, "")) for key in FIELDS if key != "record_sha256"]
    return hashlib.sha256(json_text(values).encode("utf-8")).hexdigest()


def row_key(row):
    return row["sha256"] or "PATH:" + row["apk_path"]


def load_checkpoint(output, signature):
    records = {}
    if not output.exists():
        return records
    with output.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != FIELDS:
            raise AuditError("output is not this script's CSV; choose a new --output")
        iterator = iter(reader)
        bad_tail = False
        try:
            for row in iterator:
                if bad_tail:
                    raise AuditError("corrupt checkpoint row before end of file")
                if None in row or any(v is None for v in row.values()) or row.get("record_sha256") != row_digest(row):
                    bad_tail = True
                    continue
                if row["rules_version"] != RULES_VERSION or row["run_signature"] != signature:
                    raise AuditError("output belongs to different inputs/rules; choose a new --output")
                records[row_key(row)] = row
        except csv.Error:
            bad_tail = True
        if bad_tail:
            print("Discarded an incomplete final checkpoint record; completed records retained.", file=sys.stderr)
    return records


def save_checkpoint(output, records):
    """Atomic compaction also removes superseded error/updated records."""
    descriptor, temporary = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp", dir=str(output.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records.values())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(output))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run(args):
    roots = sorted({str(Path(p).expanduser().resolve()) for p in args.apk_dir})
    for root in roots:
        if not Path(root).is_dir():
            raise AuditError("APK directory not found: " + root)
    output = Path(args.output).expanduser().resolve()
    scope = {"roots": roots}
    signature = hashlib.sha256(json_text(scope).encode("utf-8")).hexdigest()
    paths = sorted({p.resolve() for root in roots for p in Path(root).rglob("*")
                    if p.is_file() and p.suffix.lower() == ".apk"}, key=str)
    if not paths:
        raise AuditError("no .apk files found")
    output.parent.mkdir(parents=True, exist_ok=True)
    records = load_checkpoint(output, signature)
    old_by_path = {r["apk_path"]: r for r in records.values() if r["scan_status"] in ("ok", "partial")}
    # Remove records whose original files disappeared from the supplied roots.
    existing_paths = {str(p) for p in paths}
    records = {k: r for k, r in records.items() if r["apk_path"] in existing_paths}
    save_checkpoint(output, records)
    counters, seen = Counter(), set()
    print("Found {} APK files; {} saved records.".format(len(paths), len(records)), flush=True)
    interrupted = False
    try:
        with output.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)

            def record(row):
                row.update(rules_version=RULES_VERSION, run_signature=signature)
                row["record_sha256"] = row_digest(row)
                records[row_key(row)] = row
                writer.writerow(row)
                stream.flush()

            for index, path in enumerate(paths, 1):
                text_path = str(path)
                try:
                    stat = path.stat()
                    cached = old_by_path.get(text_path)
                    if cached and cached["size_bytes"] == str(stat.st_size) and cached["mtime_ns"] == str(stat.st_mtime_ns):
                        seen.add(cached["sha256"])
                        counters["reused"] += 1
                        continue
                    digest = sha256_file(path)
                    if digest in seen:
                        counters["duplicate_sha256"] += 1
                        continue
                    seen.add(digest)
                    row = audit_apk(path, digest, (stat.st_size, stat.st_mtime_ns))
                    # Replaced files/errors do not leave stale duplicate identities.
                    for key in [k for k, r in records.items() if r["apk_path"] == text_path and k != digest]:
                        del records[key]
                    record(row)
                    counters["audited"] += 1
                except (OSError, AuditError) as exc:
                    row = empty_row(path)
                    row.update(error=type(exc).__name__ + ": " + str(exc), evidence_json="{}")
                    record(row)
                    counters["file_errors"] += 1
                if index % args.progress_every == 0:
                    print("{}/{} files; audited {}, reused {}".format(index, len(paths), counters["audited"], counters["reused"]), flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted; completed records saved. Rerun the same command to resume.", file=sys.stderr)
    finally:
        save_checkpoint(output, records)
    print(json_text({"output": str(output), "records": len(records), "interrupted": interrupted,
                     "run": dict(counters), "core_status": dict(Counter(r["core_status"] for r in records.values())),
                     "scan_status": dict(Counter(r["scan_status"] for r in records.values()))}), flush=True)
    return 130 if interrupted else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apk-dir", action="append", required=True, help="APK directory, searched recursively; repeat for multiple directories")
    parser.add_argument("--output", required=True, help="Single CSV checkpoint/output; same command resumes automatically")
    parser.add_argument("--progress-every", type=int, default=100, help="Print progress every N APK files (default: 100)")
    args = parser.parse_args(argv)
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    try:
        return run(args)
    except (AuditError, OSError, UnicodeError, csv.Error) as exc:
        print("Error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
