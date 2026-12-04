"""Convert the two current paper drafts to a portable, editable LaTeX project.

Requires markdown-it-py. This is a formatting converter, not a research-data
pipeline: manuscript text, tables, reference identities and figures are retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from markdown_it import MarkdownIt


MD = MarkdownIt("commonmark").enable("table")
ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "en": ROOT / "docs/paper_llm_architectures_en.md",
    "zh": ROOT / "docs/paper_llm_architectures_zh_translation.md",
}
ESCAPES = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
    "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%",
    "_": r"\_", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "→": r"\ensuremath{\rightarrow}", "−": r"\ensuremath{-}",
}
CITATION = re.compile(r"\[(\d{1,2}(?:,\s*\d{1,2})*)\]")
REFERENCE = re.compile(r"^\[(\d+)\]\s+(.+)$", re.M)
TABLE_CAPTION = re.compile(r"^(?:Table|表)\s*([AB]?\d+)\s*[.．。]\s*(.*)$", re.S)
FIGURE_CAPTION = re.compile(r"^(?:Figure|图)\s*(\d+)\s*[.．。]\s*(.*)$", re.S)
WEIGHTS = {
    "1": [0.25, 0.85, 1.45, 1.45],
    "2": [1.2, 0.4, 1.4],
    "3": [1.0] * 7,
    "4": [1.05, 0.95, 0.5, 1.5],
    "5": [1.3, 0.8, 0.8, 1.3, 0.8],
    "6": [0.6, 1.1, 1.1, 1.1, 1.1],
    "7": [1.3, 1.85, 0.5, 0.65, 0.7],
    "8": [1.5, 0.5, 1.0, 1.0],
    "9": [0.9, 0.55, 0.85, 1.1, 1.0, 1.15, 1.3, 1.15],
    "10": [0.8, 0.5, 1.35, 1.35],
    "A1": [0.5, 1.5],
    "A2": [0.45, 1.55],
    "B1": [0.85, 0.5, 1.65],
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def escape(text: str) -> str:
    return "".join(ESCAPES.get(ch, ch) for ch in text)


def url_escape(text: str) -> str:
    return text.replace("%", r"\%").replace("#", r"\#")


def text_latex(text: str, citations: bool = True) -> str:
    if not citations:
        return escape(text)
    out, pos = [], 0
    for match in CITATION.finditer(text):
        numbers = [int(n.strip()) for n in match[1].split(",")]
        if not all(1 <= n <= 19 for n in numbers):
            continue
        out.append(escape(text[pos:match.start()]))
        out.append(r"\cite{" + ",".join(f"ref{n}" for n in numbers) + "}")
        pos = match.end()
    out.append(escape(text[pos:]))
    return "".join(out)


def code_latex(text: str) -> str:
    out = []
    for i, ch in enumerate(text):
        out.append(escape(ch))
        if ch in "_/.-,()" or (len(text) > 40 and (i + 1) % 8 == 0):
            out.append(r"\allowbreak{}")
    return r"\texttt{" + "".join(out) + "}"


def inline(tokens, citations: bool = True) -> str:
    result, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t.type == "text":
            result.append(text_latex(t.content, citations))
        elif t.type == "code_inline":
            result.append(code_latex(t.content))
        elif t.type == "strong_open":
            result.append(r"\textbf{")
        elif t.type == "em_open":
            result.append(r"\emph{")
        elif t.type in {"strong_close", "em_close"}:
            result.append("}")
        elif t.type == "softbreak":
            result.append(" ")
        elif t.type == "hardbreak":
            result.append(r"\\{}" + "\n")
        elif t.type == "link_open":
            j, depth = i + 1, 1
            while j < len(tokens):
                depth += (tokens[j].type == "link_open") - (tokens[j].type == "link_close")
                if depth == 0:
                    break
                j += 1
            target = t.attrGet("href") or ""
            label = inline(tokens[i + 1:j], citations=False)
            if "".join(x.content for x in tokens[i + 1:j]) == target:
                result.append(r"\url{" + url_escape(target) + "}")
            else:
                result.append(r"\href{" + url_escape(target) + "}{" + label + "}")
            i = j
        elif t.type == "image":
            raise ValueError("Image unexpectedly embedded within text")
        elif t.type == "html_inline":
            result.append(escape(t.content))
        else:
            raise ValueError(f"Unsupported inline token: {t.type}")
        i += 1
    return "".join(result)


def inline_source(text: str, citations: bool = True) -> str:
    tokens = MD.parseInline(text)
    return inline(tokens[0].children or [], citations)


class Renderer:
    def __init__(self, output: Path, language: str):
        self.output, self.language = output, language
        self.tables, self.figures, self.headings = [], [], []

    def table(self, table_id, caption, rows):
        weights = WEIGHTS[table_id]
        assert all(len(row) == len(weights) for row in rows), table_id
        assert abs(sum(weights) - len(weights)) < 0.001, table_id
        spec = "@{}" + "".join(f"Y{{{w:g}}}" for w in weights) + "@{}"
        font = r"\footnotesize" if table_id in {"1", "4", "7", "9", "A2"} else r"\small"
        lines = [r"\begin{table}[htbp]", r"\centering", font,
                 r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.18}",
                 r"\caption{" + inline_source(caption) + "}",
                 r"\label{tab:" + table_id + "}",
                 r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule"]
        for index, row in enumerate(rows):
            cells = [inline_source(cell, citations=False) for cell in row]
            if index == 0:
                cells = [r"\textbf{" + cell + "}" for cell in cells]
            lines.append(" & ".join(cells) + r" \\")
            if index == 0:
                lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
        self.tables.append({"id": table_id, "caption": caption, "rows": rows})
        return "\n".join(lines) + "\n\n"

    def figure(self, image, caption_text):
        caption = FIGURE_CAPTION.fullmatch(caption_text)
        if not caption:
            raise ValueError(f"Missing figure caption: {caption_text}")
        number, description = caption.groups()
        source = Path(image.attrGet("src"))
        if not source.is_file():
            raise FileNotFoundError(source)
        relative = Path("figures") / self.language / source.name
        target = self.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        self.figures.append({"id": number, "source": str(source),
                             "file": relative.as_posix(), "sha256": digest(source)})
        return "\n".join([
            r"\begin{figure}[htbp]", r"\centering",
            r"\includegraphics[width=\linewidth,height=0.57\textheight,keepaspectratio]{" + relative.as_posix() + "}",
            r"\caption{" + inline_source(description) + "}",
            r"\label{fig:" + number + "}", r"\end{figure}", "", ""])

    def blocks(self, text):
        tokens = MD.parse(text)
        out, i, pending_caption = [], 0, None
        while i < len(tokens):
            t = tokens[i]
            if t.type == "paragraph_open":
                item = tokens[i + 1]
                children = item.children or []
                if len(children) == 1 and children[0].type == "image":
                    assert tokens[i + 3].type == "paragraph_open", item.content
                    out.append(self.figure(children[0], tokens[i + 4].content))
                    i += 6
                    continue
                cap = TABLE_CAPTION.fullmatch(item.content)
                if cap and i + 3 < len(tokens) and tokens[i + 3].type == "table_open":
                    pending_caption = cap.groups()
                else:
                    out.append(inline(children) + "\n\n")
                i += 3
                continue
            if t.type == "heading_open":
                raw = tokens[i + 1].content
                prefix = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", raw)
                title = raw[prefix.end():] if prefix else raw
                command = {"h3": "subsection", "h4": "subsubsection"}[t.tag]
                self.headings.append(raw)
                if not prefix:
                    command += "*"
                out.append("\\" + command + "{" + inline_source(title) + "}\n")
                if prefix:
                    out.append(r"\label{sec:" + prefix[1] + "}\n")
                i += 3
                continue
            if t.type == "table_open":
                assert pending_caption, "A table has no numbered source caption"
                rows, current = [], None
                i += 1
                while tokens[i].type != "table_close":
                    tt = tokens[i]
                    if tt.type == "tr_open":
                        current = []
                    elif tt.type == "inline":
                        current.append(tt.content)
                    elif tt.type == "tr_close":
                        rows.append(current)
                    i += 1
                out.append(self.table(*pending_caption, rows))
                pending_caption = None
            elif t.type == "bullet_list_open":
                out.append("\\begin{itemize}\n")
            elif t.type == "bullet_list_close":
                out.append("\\end{itemize}\n\n")
            elif t.type == "list_item_open":
                out.append(r"\item ")
            elif t.type == "list_item_close":
                pass
            else:
                raise ValueError(f"Unsupported block token {t.type}")
            i += 1
        return "".join(out)


PREAMBLE = r"""% Shared formatting only; research content is in sections/.
\usepackage{fontspec}
\setmainfont{lmroman10-regular.otf}[
  BoldFont=lmroman10-bold.otf,
  ItalicFont=lmroman10-italic.otf,
  BoldItalicFont=lmroman10-bolditalic.otf]
\setmonofont{lmmono10-regular.otf}[
  ItalicFont=lmmono10-italic.otf,
  BoldFont=lmmono10-regular.otf,
  BoldItalicFont=lmmono10-italic.otf]
\usepackage[a4paper,margin=25mm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs,tabularx,array}
\usepackage{amsmath,amssymb}
\usepackage{enumitem}
\usepackage[section]{placeins}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{xurl}
\usepackage[hidelinks,unicode]{hyperref}
\newcolumntype{Y}[1]{>{\hsize=#1\hsize\linewidth=\hsize\raggedright\arraybackslash}X}
\setlist[itemize]{leftmargin=*,itemsep=3pt,topsep=4pt}
\setlength{\emergencystretch}{3em}
\setlength{\parindent}{1.5em}
\setlength{\parskip}{3pt}
\urlstyle{same}
\date{}
\author{}
"""


def convert(output: Path, language: str):
    source = SOURCES[language]
    original = source.read_text(encoding="utf-8")
    before = digest(source)
    title = original.splitlines()[0].removeprefix("# ")
    parts = re.split(r"(?m)^## (.+)\r?$", original)
    chunks = list(zip(parts[1::2], parts[2::2]))
    renderer = Renderer(output, language)
    directory = output / "sections" / language
    directory.mkdir(parents=True, exist_ok=True)
    includes, abstract, refs = [], None, None
    appendix_started = False
    for index, (heading, body) in enumerate(chunks):
        if heading in {"Abstract", "摘要"}:
            abstract = renderer.blocks(body)
            continue
        if heading in {"References", "参考文献"}:
            entries = REFERENCE.findall(body)
            assert [int(n) for n, _ in entries] == list(range(1, 20))
            refs = entries
            rendered = "\\begin{thebibliography}{99}\n" + "\n\n".join(
                r"\bibitem{ref" + number + "}\n" + inline_source(entry, citations=False)
                for number, entry in entries) + "\n\\end{thebibliography}\n"
            relative = f"sections/{language}/references.tex"
            (output / relative).write_text(rendered, encoding="utf-8")
            includes.extend([r"\FloatBarrier", r"\input{" + relative + "}"])
            continue
        appendix = re.match(r"^(?:Appendix|附录)\s+([AB])\.?\s*(.*)$", heading)
        number = re.match(r"^(\d+)\.?\s+", heading)
        if appendix:
            key, label_title = appendix.groups()
            if not appendix_started:
                includes.extend([r"\clearpage", r"\appendix",
                                 r"\renewcommand{\thetable}{\Alph{section}\arabic{table}}"])
                appendix_started = True
            label = f"appendix:{key}"
            filename = f"appendix_{key.lower()}.tex"
            leading = "\\setcounter{table}{0}\n"
        else:
            assert number, heading
            key = number[1]
            label_title = heading[number.end():]
            label = f"sec:{key}"
            filename = f"section_{int(key):02d}.tex"
            leading = ""
        renderer.headings.append(heading)
        rendered = (leading + r"\section{" + inline_source(label_title) + "}\n"
                    + r"\label{" + label + "}\n\n" + renderer.blocks(body))
        relative = f"sections/{language}/{filename}"
        (output / relative).write_text(rendered, encoding="utf-8")
        includes.append(r"\input{" + relative + "}")
    assert abstract and refs
    document_class = (r"\documentclass[UTF8,fontset=fandol,11pt,a4paper]{ctexart}"
                      if language == "zh" else r"\documentclass[11pt,a4paper]{article}")
    main = ("% !TeX program = xelatex\n" + document_class + "\n"
            + r"\input{preamble.tex}" + "\n" + r"\title{" + escape(title) + "}\n"
            + "\\begin{document}\n\\maketitle\n\\begin{abstract}\n"
            + abstract + "\\end{abstract}\n\n" + "\n".join(includes)
            + "\n\\end{document}\n")
    entrypoint = "main_zh.tex" if language == "zh" else "main.tex"
    (output / entrypoint).write_text(main, encoding="utf-8")
    assert digest(source) == before, "Source manuscript was modified"
    assert [t["id"] for t in renderer.tables] == [str(n) for n in range(1, 11)] + ["A1", "A2", "B1"]
    assert [f["id"] for f in renderer.figures] == [str(n) for n in range(1, 10)]
    return {"source": str(source), "source_sha256": before, "main": entrypoint,
            "title": title, "sections_and_subsections": renderer.headings,
            "tables": renderer.tables, "figures": renderer.figures,
            "references": [{"number": int(n), "source_entry": e} for n, e in refs]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="Replace generated TeX files; back up manual edits first")
    args = parser.parse_args()
    output = args.output.resolve()
    if (output / "conversion_manifest.json").exists() and not args.force:
        parser.error("Project already generated; back up manual edits before using --force")
    output.mkdir(parents=True, exist_ok=True)
    (output / "preamble.tex").write_text(PREAMBLE, encoding="utf-8")
    manifest = {"generated_date": "2026-12-03", "compiler": "XeLaTeX",
                "format": "Portable working draft; conference-specific class not applied",
                "languages": {lang: convert(output, lang) for lang in SOURCES}}
    (output / "conversion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"project": str(output), "entrypoints": [v["main"] for v in manifest["languages"].values()],
                      "per_language": {"figures": 9, "tables": 13, "references": 19}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
