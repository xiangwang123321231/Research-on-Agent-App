# APK 核心业务文件完整性检查

脚本：`audit_apk_core_files.py`。要求 Python 3.8 或更高版本，仅使用标准库。可直接复制到 Linux 服务器使用，不依赖本项目其他 Python 文件、Java、JADX 或 Apktool，不联网，不修改 APK。

## 检查口径

检查当前提供的单个 APK 是否包含 Flutter、Unity、FireMonkey（FMX）主入口依赖的核心业务文件。输入是 APK 目录，所有判断只依据 APK 内的 ZIP 文件目录、AndroidManifest.xml、DEX 类继承关系及少量文件头。

检查重点是 Dart、IL2CPP、FMX 等主要业务实现。普通图片、字体、界面资源或一般插件缺失不纳入本次判定。结果只记录当前 APK 的文件状态及判定依据。

| 结果 | 含义 |
| --- | --- |
| `CORE_MISSING` | 有明确的框架业务入口，当前 APK 缺少对应的已知核心业务文件；FMX 也检查清单声明的具体业务库。 |
| `CORE_PRESENT` | 找到该框架的一种已知业务载荷。此结果仅验证文件存在，不保证整个应用完整或可以正常运行。 |
| `UNKNOWN` | 有框架痕迹但无法确认业务入口，存在其他打包形式或可能藏有业务文件的容器，或检查未能完成。不能计入已确认缺失。 |
| `NOT_DETECTED` | 未检测到这三种框架。不能据此认定其他业务材料完整。 |

具体检查：

- Flutter：入口 Activity/Application 的继承关系；`libapp.so` 或 Manifest 指定的 AOT 库；`kernel_blob.bin`、`kernel_snapshot.bin`；旧版完整的四件 AOT snapshot。`libflutter.so` 是运行时，单独存在不足以代表业务代码存在。
- Unity：主入口的 Unity 继承关系、明确的 Unity Activity 配置和 Unity 数据目录；`libil2cpp.so`、Mono 业务程序集；包内 Unity WebGL 的 WASM 与数据/加载器组合。Unity Ads 命名空间或通用模板残留配置不会单独触发业务文件缺失判定。
- FMX：主入口的 FMX 继承关系，及入口 `android.app.lib_name` 声明的库，例如 `Chatti` 对应 `libChatti.so`。库名保留大小写；其他插件库不会代替该业务库。
- 读取文本或二进制 AndroidManifest.xml；跟踪跨 DEX 的宿主继承关系，覆盖 `classes.dex`、`classes2.dex` 至多 DEX 的后续编号。
- ZIP/OBB 等容器可能包含业务材料时，保守记为 `UNKNOWN`。普通图片、字体、动画 JSON 资源 ZIP 会检查内部目录，避免阻止正常的缺失判断。
- 分包声明单独记录。`split_required=1` 只能说明存在分包需求，不能独立证明缺少核心业务文件，也不能证明缺失文件一定在哪个分包中。

脚本按支持的标准打包形式检查；无法识别的业务打包形式记为待确认。远端 API 或远端网页的正常使用不作为本脚本的文件缺失理由。

## 在服务器上检查 APK

只需上传 `audit_apk_core_files.py`，并保证服务器能够读取要检查的 APK 目录。

假设脚本在 `~/APK/code/`，APK 在 `~/APK/apks/`：

```bash
python ~/APK/code/audit_apk_core_files.py \
  --apk-dir ~/APK/apks \
  --output ~/APK/data/apk_core_files.csv
```

将 `--apk-dir` 改为服务器上 APK 的实际目录；递归查找子目录。若 APK 分散在多个目录，可以重复指定：

```bash
python ~/APK/code/audit_apk_core_files.py \
  --apk-dir /home/ubuntu/workspace/jwang/apks1 \
  --apk-dir /home/ubuntu/workspace/jwang/apks2 \
  --apk-dir /home/ubuntu/workspace/jwang/apks3 \
  --apk-dir /home/ubuntu/workspace/jwang/apks4 \
  --output ~/APK/data/apk_core_files.csv
```

脚本检查所给目录下的全部 APK。首次处理时计算文件内容的真实 SHA256，从 APK 清单读取包名，重复的相同 SHA256 只保存一条。

## 输出和续跑

只生成指定的一个 CSV；正常结束后每个 SHA256 一行。主要字段：

- `sha256,package_name,apk_path`：从 APK 本身取得的文件身份及路径。
- `frameworks`：检测到的框架，可多选。
- `core_status`：汇总结果；多框架时，任何一类已确认缺失则为 `CORE_MISSING`，其次为 `UNKNOWN`、`CORE_PRESENT`。
- `flutter_status,unity_status,fmx_status`：三种框架分别的检查结果。
- `split_required,split_name,uses_splits,native_abis`：清单中的分包声明及当前包内的 ABI 目录。
- `evidence_json`：框架入口、相关配置、观察到的文件、判定理由，供后续抽查。
- `scan_status,error`：`ok`、`partial`、`error` 及错误原因。检查失败不能算作文件缺失。
- 其余列用于校验结果、续跑和记录规则版本。

每处理一个文件就写入并刷新结果，Ctrl+C 会保存已完成部分。直接重复同一条命令即可续跑。已完成文件按路径、大小和修改时间识别并复用首次验证的 SHA256；发生变化的文件重新计算 SHA256 并检查。读取错误的文件会再次尝试。需要全部重新检查时，使用新的输出文件名。

最后一行若因强制终止而只写入一部分，续跑会验证记录校验值，只移除不完整末行并保留完整记录。不同输入目录或规则版本不会混写进同一个结果。不要同时运行两个进程写入同一个输出文件。

当前规则版本为 `apk-core-files-v2`。输出列已调整，旧版本的 CSV 保持原样；升级时请使用新的输出文件名。

终端每 100 个文件打印进度，结束时打印数量汇总，包括 `UNKNOWN` 和读取错误的数量。

## 本地验证

```powershell
D:\python\python-3.12\python.exe -m unittest discover -s D:\work\analysis\code\tests -p test_audit_apk_core_files.py -v
```

验证包括三类核心文件缺失/存在、二进制清单、跨 DEX 继承、Unity Ads/模板排除、WebGL/Mono 载荷、APK 内容 SHA256 和包名、文件去重、续跑及中断恢复。

打包形式的参考资料：[Flutter AOT](https://github.com/flutter/flutter/blob/master/docs/engine/Flutter-engine-operation-in-AOT-Mode.md)、[Unity Android 构建](https://docs.unity.com/en-us/engine/6000.0/manual/platform-specific/android/introducing/gradle-overview/project-structure)、[Android 分包格式](https://developer.android.com/guide/app-bundle/app-bundle-format)、[DEX 文件格式](https://source.android.com/docs/core/runtime/dex-format)。FMX 的项目库名来自 APK 自身的 `android.app.lib_name` 声明。
