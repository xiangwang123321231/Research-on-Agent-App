"""Presence/absence boundaries, binary metadata, file identity and checkpoint safety."""

import contextlib
import csv
import hashlib
import importlib.util
import io
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from unittest import mock


SPEC = importlib.util.spec_from_file_location("audit_core", Path(__file__).resolve().parents[1] / "audit_apk_core_files.py")
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)
ELF = b"\x7fELF" + bytes(60)


def manifest(activity="io.flutter.embedding.android.FlutterActivity", metadata="", library=None):
    local_meta = '<meta-data android:name="android.app.lib_name" android:value="{}"/>'.format(library) if library else ""
    return ('''<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="example.app">
      <application android:name="android.app.Application" android:isSplitRequired="true">
        <activity android:name="%s">%s<intent-filter>
          <action android:name="android.intent.action.MAIN"/>
          <category android:name="android.intent.category.LAUNCHER"/>
        </intent-filter></activity>%s
      </application></manifest>''' % (activity, local_meta, metadata)).encode()


def binary_manifest(xml, utf8):
    """Construct a small AXML fixture with real string-pool and node layouts."""
    root = ET.fromstring(xml)
    strings = [AUDIT.ANDROID_NS]

    def intern(value):
        if value not in strings:
            strings.append(value)
        return strings.index(value)

    def length8(value):
        return bytes([value]) if value < 128 else bytes([(value >> 8) | 0x80, value & 255])

    def split_key(key):
        return (0, key.split("}", 1)[1]) if key.startswith("{") else (AUDIT.NO_INDEX, key)

    nodes = []

    def visit(node):
        tag = intern(node.tag)
        attrs = []
        for key, value in node.attrib.items():
            namespace, local = split_key(key)
            name, text = intern(local), intern(value)
            if value in ("true", "false"):
                attrs.append(struct.pack("<IIIHBBI", namespace, name, AUDIT.NO_INDEX, 8, 0, 0x12, int(value == "true")))
            else:
                attrs.append(struct.pack("<IIIHBBI", namespace, name, text, 8, 0, 3, text))
        extension = struct.pack("<IIHHHHHH", AUDIT.NO_INDEX, tag, 20, 20, len(attrs), 0, 0, 0)
        body = struct.pack("<II", 1, AUDIT.NO_INDEX) + extension + b"".join(attrs)
        nodes.append(struct.pack("<HHI", 0x0102, 16, 8 + len(body)) + body)
        for child in node:
            visit(child)
        nodes.append(struct.pack("<HHIIIII", 0x0103, 16, 24, 1, AUDIT.NO_INDEX, AUDIT.NO_INDEX, tag))

    visit(root)
    offsets, contents = [], bytearray()
    for value in strings:
        offsets.append(len(contents))
        utf16 = value.encode("utf-16le")
        if utf8:
            encoded = value.encode()
            contents.extend(length8(len(utf16) // 2) + length8(len(encoded)) + encoded + b"\x00")
        else:
            contents.extend(struct.pack("<H", len(utf16) // 2) + utf16 + b"\x00\x00")
    contents.extend(bytes((-len(contents)) % 4))
    pool_size = 28 + 4 * len(strings) + len(contents)
    pool = struct.pack("<HHIIIIII", 1, 28, pool_size, len(strings), 0, 0x100 if utf8 else 0, 28 + 4 * len(strings), 0)
    pool += b"".join(struct.pack("<I", n) for n in offsets) + bytes(contents)
    body = pool + b"".join(nodes)
    return struct.pack("<HHI", 3, 8, len(body) + 8) + body


def dex_with_inheritance(child, parent):
    strings = [child, parent]
    header = bytearray(112)
    header[:8] = b"dex\n035\x00"
    string_off, type_off, class_off = 112, 120, 128
    data_off = class_off + 32
    payload = b""
    offsets = []
    for string in strings:
        offsets.append(data_off + len(payload))
        payload += bytes([len(string)]) + string.encode() + b"\x00"
    size = data_off + len(payload)
    for offset, value in {32: size, 36: 112, 40: 0x12345678, 56: 2, 60: string_off,
                          64: 2, 68: type_off, 96: 1, 100: class_off}.items():
        struct.pack_into("<I", header, offset, value)
    tables = struct.pack("<IIII", *offsets, 0, 1)
    classes = struct.pack("<IIIIIIII", 0, 1, 1, 0, AUDIT.NO_INDEX, 0, 0, 0)
    return bytes(header) + tables + classes + payload


class CoreFileAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.apks = self.root / "apks"
        self.apks.mkdir()

    def apk(self, files=None, xml=None, name="sample.apk"):
        path = self.apks / name
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("AndroidManifest.xml", manifest() if xml is None else xml)
            for member, value in (files or {}).items():
                archive.writestr(member, value)
        return path

    def inspect(self, files=None, xml=None):
        return AUDIT.audit_apk(self.apk(files, xml))

    def run_cli(self, *extra):
        output = self.root / "audit.csv"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = AUDIT.main(["--apk-dir", str(self.apks), "--output", str(output)] + list(extra))
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return status, rows

    def test_flutter_host_without_business_files_is_missing(self):
        row = self.inspect({"assets/flutter_assets/AssetManifest.json": b"{}"})
        self.assertEqual(row["flutter_status"], "CORE_MISSING")
        self.assertEqual(row["split_required"], "1")

    def test_obfuscated_flutter_launcher_metadata_can_identify_the_business_host(self):
        xml = manifest("example.app.MainActivity", metadata='<meta-data android:name="flutterEmbedding" android:value="2"/>')
        xml = xml.replace(b"</activity>", b'<meta-data android:name="io.flutter.embedding.android.NormalTheme" android:resource="@7f000001"/></activity>')
        files = {"classes.dex": dex_with_inheritance("Lexample/app/MainActivity;", "Lu2/c;"),
                 "assets/flutter_assets/AssetManifest.json": b"{}"}
        self.assertEqual(self.inspect(files, xml)["flutter_status"], "CORE_MISSING")

    def test_binary_manifests_preserve_typed_boolean_and_case_sensitive_fmx_library(self):
        xml = manifest("com.embarcadero.firemonkey.FMXNativeActivity", library="Chatti")
        for utf8 in (False, True):
            with self.subTest(utf8=utf8):
                row = self.inspect({"lib/arm64-v8a/libChatti.so": ELF}, binary_manifest(xml, utf8))
                self.assertEqual(row["fmx_status"], "CORE_PRESENT")
                self.assertEqual(row["split_required"], "1")

    def test_dart_aot_kernel_and_legacy_snapshots_are_recognised(self):
        cases = [{"lib/arm64-v8a/libapp.so": ELF}, {"assets/flutter_assets/kernel_blob.bin": b"kernel"},
                 {"assets/flutter_assets/" + name: b"snapshot" for name in
                  ("vm_snapshot_data", "vm_snapshot_instr", "isolate_snapshot_data", "isolate_snapshot_instr")}]
        for files in cases:
            with self.subTest(files=list(files)):
                self.assertEqual(self.inspect(files)["flutter_status"], "CORE_PRESENT")

    def test_custom_flutter_library_name_is_honoured(self):
        meta = '<meta-data android:name="io.flutter.embedding.engine.loader.FlutterLoader.aot-shared-library-name" android:value="libbusiness.so"/>'
        self.assertEqual(self.inspect({"lib/arm64-v8a/libbusiness.so": ELF}, manifest(metadata=meta))["flutter_status"], "CORE_PRESENT")

    def test_flutter_engine_is_not_business_code(self):
        self.assertEqual(self.inspect({"lib/arm64-v8a/libflutter.so": ELF})["flutter_status"], "CORE_MISSING")

    def test_empty_and_partial_dart_payloads_are_unknown(self):
        for files in ({"lib/arm64-v8a/libapp.so": b""}, {"assets/flutter_assets/vm_snapshot_data": b"vm"}, {"lib/arm64-v8a/libcustom.so": ELF}):
            self.assertEqual(self.inspect(files)["flutter_status"], "UNKNOWN")

    def test_flutter_plugin_or_assets_without_entry_host_do_not_prove_missing_core(self):
        xml = manifest("example.app.NativeActivity")
        row = self.inspect({"assets/flutter_assets/AssetManifest.json": b"{}"}, xml)
        self.assertEqual(row["flutter_status"], "UNKNOWN")

    def test_obfuscated_host_in_tenth_dex_is_followed(self):
        dex = dex_with_inheritance("Lexample/app/MainActivity;", "Lio/flutter/embedding/android/d;")
        row = self.inspect({"classes10.dex": dex}, manifest(".MainActivity"))
        self.assertEqual(row["flutter_status"], "CORE_MISSING")

    def test_unreadable_dex_or_manifest_never_proves_missing(self):
        row = self.inspect({"classes.dex": b"not dex"})
        self.assertEqual(row["flutter_status"], "UNKNOWN")
        self.assertEqual(row["scan_status"], "partial")
        row = self.inspect(xml=b"invalid manifest")
        self.assertEqual(row["core_status"], "UNKNOWN")
        self.assertEqual(row["split_required"], "")

    def test_unity_il2cpp_missing_and_present(self):
        xml = manifest("com.unity3d.player.UnityPlayerActivity")
        files = {"assets/bin/Data/Managed/Metadata/global-metadata.dat": b"metadata"}
        self.assertEqual(self.inspect(files, xml)["unity_status"], "CORE_MISSING")
        files["lib/arm64-v8a/libil2cpp.so"] = ELF
        self.assertEqual(self.inspect(files, xml)["unity_status"], "CORE_PRESENT")

    def test_unity_mono_and_webgl_do_not_get_called_missing_native_libraries(self):
        xml = manifest("com.unity3d.player.UnityPlayerActivity")
        self.assertEqual(self.inspect({"assets/bin/Data/Managed/Assembly-CSharp.dll": b"MZmanaged"}, xml)["unity_status"], "CORE_PRESENT")
        row = self.inspect({"assets/webgl/app.wasm": b"\x00asm", "assets/webgl/app.data": b"UnityWebData1.0\x00payload"}, manifest("example.app.MainActivity"))
        self.assertEqual(row["unity_status"], "CORE_PRESENT")

    def test_unity_ads_and_template_metadata_do_not_make_a_unity_application(self):
        meta = '<meta-data android:name="unityplayer.ForwardNativeEventsToDalvik" android:value="true"/>'
        row = self.inspect({"classes.dex": dex_with_inheritance("Lcom/unity3d/ads/AdUnitActivity;", "Landroid/app/Activity;")},
                           manifest("example.app.MainActivity", metadata=meta))
        self.assertEqual(row["unity_status"], "NOT_DETECTED")

    def test_fmx_named_library_cannot_be_replaced_by_unrelated_plugin(self):
        xml = manifest("com.embarcadero.firemonkey.FMXNativeActivity", library="Chatti")
        row = self.inspect({"lib/arm64-v8a/libplugin.so": ELF}, xml)
        self.assertEqual(row["fmx_status"], "CORE_MISSING")

    def test_missing_second_declared_fmx_business_library_is_recorded(self):
        xml = manifest("com.embarcadero.firemonkey.FMXNativeActivity", library="Chatti")
        xml = xml.replace(b"</activity>", b'<meta-data android:name="android.app.lib_name" android:value="OtherBusiness"/></activity>')
        row = self.inspect({"lib/arm64-v8a/libChatti.so": ELF}, xml)
        self.assertEqual(row["fmx_status"], "CORE_MISSING")

    def test_resource_zip_does_not_block_missing_but_possible_packed_code_does(self):
        for member, value, expected in (("image.png", b"image", "CORE_MISSING"), ("lib/arm64-v8a/libapp.so", ELF, "UNKNOWN")):
            contents = io.BytesIO()
            with zipfile.ZipFile(contents, "w") as inner:
                inner.writestr(member, value)
            self.assertEqual(self.inspect({"assets/animation.zip": contents.getvalue()})["flutter_status"], expected)

    def test_split_required_alone_does_not_prove_business_files_missing(self):
        row = self.inspect(xml=manifest("example.app.NativeActivity"))
        self.assertEqual(row["core_status"], "NOT_DETECTED")

    def test_actual_sha256_and_package_come_from_each_apk(self):
        path = self.apk(name="f" * 64 + ".apk")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        other = self.apk(xml=manifest("example.other.NativeActivity").replace(b'package="example.app"', b'package="example.other"'), name="other.apk")
        other_sha = hashlib.sha256(other.read_bytes()).hexdigest()
        # Unrelated CSV metadata does not take part in the audit.
        (self.apks / "metadata.csv").write_text("arbitrary unrelated contents", encoding="utf-8")
        status, rows = self.run_cli()
        self.assertEqual(status, 0)
        self.assertEqual({r["sha256"] for r in rows}, {actual, other_sha})
        matched = next(r for r in rows if r["sha256"] == actual)
        self.assertEqual(matched["package_name"], "example.app")
        self.assertEqual(matched["core_status"], "CORE_MISSING")
        self.assertEqual(next(r for r in rows if r["sha256"] == other_sha)["package_name"], "example.other")

    def test_resume_preserves_results_and_deduplicates_identical_apks(self):
        path = self.apk()
        original = path.read_bytes()
        self.assertEqual(self.run_cli()[0], 0)
        with mock.patch.object(AUDIT, "sha256_file", side_effect=AssertionError("unchanged completed file should be reused")):
            status, rows = self.run_cli()
        self.assertEqual(status, 0)
        self.assertEqual(len(rows), 1)
        (self.apks / "duplicate.apk").write_bytes(path.read_bytes())
        status, rows = self.run_cli()
        self.assertEqual(status, 0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(path.read_bytes(), original)

    def test_replaced_file_removes_old_identity_and_updates_status(self):
        path = self.apk()
        self.run_cli()
        old_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.apk({"lib/arm64-v8a/libapp.so": ELF})
        status, rows = self.run_cli()
        self.assertEqual(status, 0)
        self.assertEqual(len(rows), 1)
        self.assertNotEqual(rows[0]["sha256"], old_sha)
        self.assertEqual(rows[0]["core_status"], "CORE_PRESENT")

    def test_changed_input_directories_are_rejected_without_modifying_output(self):
        path = self.apk()
        self.run_cli()
        before = (self.root / "audit.csv").read_bytes()
        other_root = self.root / "other_apks"
        other_root.mkdir()
        (other_root / "other.apk").write_bytes(path.read_bytes())
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = AUDIT.main(["--apk-dir", str(other_root), "--output", str(self.root / "audit.csv")])
        self.assertEqual(status, 2)
        self.assertEqual((self.root / "audit.csv").read_bytes(), before)

    def test_truncated_last_checkpoint_row_is_repaired(self):
        self.apk()
        self.run_cli()
        with (self.root / "audit.csv").open("ab") as stream:
            stream.write(b"unfinished,record")
        status, rows = self.run_cli()
        self.assertEqual(status, 0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["record_sha256"], AUDIT.row_digest(rows[0]))

    def test_keyboard_interrupt_keeps_completed_work_and_resumes_remaining(self):
        self.apk(name="1.apk")
        self.apk(xml=manifest("example.app.NativeActivity"), name="2.apk")
        original = AUDIT.audit_apk
        calls = []

        def interrupted(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt()
            return original(*args, **kwargs)

        with mock.patch.object(AUDIT, "audit_apk", side_effect=interrupted):
            status, rows = self.run_cli()
        self.assertEqual(status, 130)
        self.assertEqual(len(rows), 1)
        status, rows = self.run_cli()
        self.assertEqual(status, 0)
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
