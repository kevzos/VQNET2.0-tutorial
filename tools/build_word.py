#!/usr/bin/env python3
"""Build a Word (.docx) book from the Sphinx documentation in this repository.

Usage (use a Python that has Sphinx and the packages listed below):

    python tools/build_word.py                       # working tree docs
    python tools/build_word.py --ref origin/2.18.0   # docs at a git ref

Pipeline:

1. build per-page HTML with Sphinx (built-in ``basic`` theme);
2. merge the page bodies in ``source/index.rst`` toctree order (part captions
   become level-1 headings, page titles level-2);
3. convert the merged HTML to DOCX with pandoc (math stays Word equations);
4. post-process with python-docx: fonts, cover, page breaks, header/footer,
   page numbers, table style and a static table of contents;
5. render with LibreOffice, read the PDF outline and fill the TOC page numbers,
   repeating until they are stable.

Requirements: sphinx, sphinx-rtd-theme, beautifulsoup4, python-docx, pypdf,
pypandoc (or pandoc on PATH) and LibreOffice (soffice).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date as _date
from html import escape
from pathlib import Path


def _die(message: str) -> None:
    raise SystemExit("error: " + message)


try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    _die("BeautifulSoup is required (pip install beautifulsoup4 lxml)")

try:
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE
    from docx.enum.text import (
        WD_ALIGN_PARAGRAPH,
        WD_BREAK,
        WD_TAB_ALIGNMENT,
        WD_TAB_LEADER,
    )
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    from docx.text.paragraph import Paragraph
except ImportError:  # pragma: no cover
    _die("python-docx is required (pip install python-docx)")

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    _die("pypdf is required (pip install pypdf)")

try:
    import lxml  # noqa: F401

    _PARSER = "lxml"
except ImportError:  # pragma: no cover
    _PARSER = "html.parser"

REPO = Path(__file__).resolve().parents[1]
NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2F, 0x54, 0x96)
GREY = RGBColor(0x59, 0x59, 0x59)
TEXT_WIDTH = Cm(16.6)
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


# ---------------------------------------------------------------------------
# inputs: git ref / Sphinx build / toctree
# ---------------------------------------------------------------------------


def _read_release(src: Path):
    try:
        text = (src / "conf.py").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"^release\s*=\s*['\"]([^'\"]+)['\"]", text, re.M)
    return m.group(1).strip() if m else None


def _export_ref(repo: Path, ref: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    p1 = subprocess.Popen(
        ["git", "-C", str(repo), "archive", ref],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    p2 = subprocess.Popen(["tar", "-x", "-C", str(dest)], stdin=p1.stdout)
    p1.stdout.close()
    p2.communicate()
    err = p1.stderr.read().decode(errors="replace")
    if p1.wait() != 0 or p2.returncode != 0:
        raise RuntimeError("git archive %s failed: %s" % (ref, err.strip()))


def _build_html(src: Path, out: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "sphinx",
        "-b",
        "html",
        "-D",
        "html_theme=basic",
        "-q",
        str(src),
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            "sphinx-build failed:\n" + (res.stdout + res.stderr)[-4000:]
        )


def _parse_toctree(index_rst: Path):
    lines = index_rst.read_text(encoding="utf-8").splitlines()
    parts = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith(".. toctree::"):
            caption = ""
            entries = []
            i += 1
            while i < len(lines) and (lines[i].strip() == "" or lines[i].startswith(" ")):
                line = lines[i].strip()
                m = re.match(r":caption:\s*(.*)", line)
                if m:
                    caption = m.group(1).strip()
                elif line.startswith("rst/") and line.endswith(".rst"):
                    entries.append(line[:-4])
                i += 1
            parts.append((caption, entries))
        else:
            i += 1
    return parts


# ---------------------------------------------------------------------------
# HTML merge
# ---------------------------------------------------------------------------


def _load_page(path: Path):
    if not path.exists():
        raise RuntimeError("missing HTML page: %s" % path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), _PARSER)
    body = soup.find("div", class_="body")
    if body is None:
        raise RuntimeError('no <div class="body"> in %s' % path)
    return soup, body


def _clean_page(soup, body) -> None:
    # Sphinx marks the content div with role="main"; pandoc then treats that
    # div as the main landmark and drops everything outside it, including the
    # part headings we add around the pages.
    body.attrs.pop("role", None)
    for tag in body.find_all("div", class_="clearer"):
        tag.decompose()
    for tag in body.select("div.toctree-wrapper"):
        tag.decompose()
    for tag in body.find_all("a", class_="headerlink"):
        tag.decompose()
    # admonitions -> blockquote with a bold label
    for div in body.find_all("div", class_="admonition"):
        classes = div.get("class", [])
        label = div.find("p", class_="admonition-title")
        if label is not None:
            title = label.get_text(strip=True)
        else:
            title = classes[-1].capitalize() if classes else "Note"
        bq = soup.new_tag("blockquote")
        p = soup.new_tag("p")
        strong = soup.new_tag("strong")
        strong.string = title
        p.append(strong)
        bq.append(p)
        if label is not None:
            label.decompose()
        for child in list(div.children):
            bq.append(child.extract())
        div.replace_with(bq)
    for img in body.find_all("img"):
        src = img.get("src", "")
        if src.startswith("../_images/"):
            img["src"] = src[3:]
        m = re.search(r"width:\s*(\d+)\s*px", img.get("style", ""))
        if m:
            img["width"] = m.group(1)
        if "style" in img.attrs:
            del img["style"]


def _shift_headings(body) -> None:
    for level in range(5, 0, -1):
        for h in body.find_all("h%d" % level):
            h.name = "h%d" % (level + 1)


def _merge_pages(html_dir: Path, index_rst: Path, out_html: Path, overview_title: str, lang: str):
    parts = _parse_toctree(index_rst)
    fragments = []

    soup, body = _load_page(html_dir / "index.html")
    _clean_page(soup, body)
    _shift_headings(body)
    fragments.append('<h1 id="part-overview">%s</h1>' % escape(overview_title))
    fragments.append(str(body))

    for n, (caption, entries) in enumerate(parts, start=1):
        if not entries:
            continue
        fragments.append('<h1 id="part-%d">%s</h1>' % (n, escape(caption)))
        for page in entries:
            soup, body = _load_page(html_dir / (page + ".html"))
            _clean_page(soup, body)
            _shift_headings(body)
            fragments.append(str(body))

    document = (
        '<!DOCTYPE html><html lang="%s"><head><meta charset="utf-8">'
        "<title>Word export</title></head><body>%s</body></html>"
        % (escape(lang), "\n".join(fragments))
    )
    out_html.write_text(document, encoding="utf-8")
    return parts


# ---------------------------------------------------------------------------
# HTML -> DOCX (pandoc)
# ---------------------------------------------------------------------------


def _to_docx(merged_html: Path, out_docx: Path, title: str, resource_dir: Path) -> None:
    args = [
        "--toc",
        "--toc-depth=2",
        "--resource-path=%s" % resource_dir,
        "--metadata",
        "title=%s" % title,
    ]
    try:
        import pypandoc
    except ImportError:
        pypandoc = None
    if pypandoc is not None:
        pypandoc.convert_file(
            str(merged_html),
            "docx",
            format="html+tex_math_single_backslash",
            outputfile=str(out_docx),
            extra_args=args,
        )
        return
    pandoc = shutil.which("pandoc")
    if not pandoc:
        _die("pandoc is required (pip install pypandoc_binary, or install pandoc)")
    subprocess.run(
        [
            pandoc,
            str(merged_html),
            "-f",
            "html+tex_math_single_backslash",
            "-t",
            "docx",
            "-o",
            str(out_docx),
        ]
        + args,
        check=True,
    )


# ---------------------------------------------------------------------------
# DOCX post-processing (python-docx)
# ---------------------------------------------------------------------------


def _set_rfonts(rPr, latin: str, east: str) -> None:
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rStyle = rPr.find(qn("w:rStyle"))
        if rStyle is not None:
            rStyle.addnext(rFonts)
        else:
            rPr.insert(0, rFonts)
    for attr in list(rFonts.attrib):
        if attr.endswith("Theme") or attr.endswith("theme"):
            del rFonts.attrib[attr]
    rFonts.set(qn("w:ascii"), latin)
    rFonts.set(qn("w:hAnsi"), latin)
    rFonts.set(qn("w:eastAsia"), east)
    rFonts.set(qn("w:cs"), latin)


def _get_style(styles, name: str):
    for style in styles:
        if style.name == name:
            return style
    return None


def _style_fonts(style, latin, east, *, size=None, bold=None, color=None, italic=None):
    _set_rfonts(style.element.get_or_add_rPr(), latin, east)
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color


def _run_fonts(run, latin, east, *, size=None, bold=None, color=None):
    run.font.name = latin
    _set_rfonts(run._element.get_or_add_rPr(), latin, east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def _insert_after(paragraph, text: str = "", style=None):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    p = Paragraph(new_p, paragraph._parent)
    if style is not None:
        p.style = style
    if text:
        p.add_run(text)
    return p


def _add_field(paragraph, instr: str, placeholder: str = "1") -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = " %s " % instr
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, it, sep, txt, end):
        run._r.append(el)


_PPR_AFTER_PBDR = (
    "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
    "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
    "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
    "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl",
    "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
)
_PPR_AFTER_SHD = _PPR_AFTER_PBDR[1:]


def _stage_docx(
    raw_docx: Path,
    out_docx: Path,
    *,
    title: str,
    subtitle: str,
    author: str,
    date_text: str,
) -> None:
    doc = Document(str(raw_docx))
    styles = doc.styles
    style_names = {s.name for s in styles}

    # ---- page setup ----
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.2)
    section.header_distance = Cm(1.2)
    section.footer_distance = Cm(1.2)

    # ---- base fonts ----
    doc_defaults = styles.element.find(qn("w:docDefaults"))
    dd_rpr = doc_defaults.find(qn("w:rPrDefault")).find(qn("w:rPr"))
    _set_rfonts(dd_rpr, "Calibri", "宋体")
    for el in dd_rpr.findall(qn("w:sz")) + dd_rpr.findall(qn("w:szCs")):
        el.set(qn("w:val"), "21")

    normal = _get_style(styles, "Normal")
    normal.paragraph_format.line_spacing = 1.2
    normal.paragraph_format.space_after = Pt(4)

    for name in (
        "Body Text", "First Paragraph", "Compact", "Definition", "Block Text",
        "Caption", "Table Caption", "Image Caption", "Figure",
        "Captioned Figure", "Footnote Text", "TOC Heading",
    ):
        st = _get_style(styles, name)
        if st is not None:
            st.font.name = "Calibri"
            _set_rfonts(st.element.get_or_add_rPr(), "Calibri", "宋体")

    for name, latin in (("Verbatim Char", "Consolas"), ("Hyperlink", "Calibri")):
        st = _get_style(styles, name)
        if st is not None:
            _set_rfonts(st.element.get_or_add_rPr(), latin, "宋体")

    # ---- headings ----
    heading_specs = {
        "Heading 1": (20, NAVY),
        "Heading 2": (16, NAVY),
        "Heading 3": (13.5, BLUE),
        "Heading 4": (12, RGBColor(0x1F, 0x1F, 0x1F)),
        "Heading 5": (11, RGBColor(0x1F, 0x1F, 0x1F)),
        "Heading 6": (10.5, RGBColor(0x1F, 0x1F, 0x1F)),
    }
    for name, (size, color) in heading_specs.items():
        st = _get_style(styles, name)
        if st is None:
            continue
        st.font.name = "Arial"
        _set_rfonts(st.element.get_or_add_rPr(), "Arial", "微软雅黑")
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.italic = False
        st.font.color.rgb = color
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        st.paragraph_format.space_after = Pt(6)

    # ---- Title style ----
    title_style = _get_style(styles, "Title")
    if title_style is None:
        raise RuntimeError("the pandoc output has no Title style")
    title_style.font.name = "Arial"
    _set_rfonts(title_style.element.get_or_add_rPr(), "Arial", "微软雅黑")
    title_style.font.size = Pt(32)
    title_style.font.bold = True
    title_style.font.color.rgb = NAVY
    title_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---- code style ----
    code_style = _get_style(styles, "Source Code")
    if code_style is not None:
        code_style.font.name = "Consolas"
        _set_rfonts(code_style.element.get_or_add_rPr(), "Consolas", "宋体")
        code_style.font.size = Pt(8.5)
        code_style.paragraph_format.space_before = Pt(2)
        code_style.paragraph_format.space_after = Pt(6)
        code_style.paragraph_format.line_spacing = 1.0
        code_style.paragraph_format.keep_together = True
        pPr = code_style.element.get_or_add_pPr()
        if pPr.find(qn("w:shd")) is None:
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), "F4F4F4")
            pPr.insert_element_before(shd, *_PPR_AFTER_SHD)

    definition_term = _get_style(styles, "Definition Term")
    if definition_term is not None:
        definition_term.font.name = "Consolas"
        _set_rfonts(definition_term.element.get_or_add_rPr(), "Consolas", "宋体")
        definition_term.font.size = Pt(9)
        definition_term.font.bold = True
        definition_term.font.color.rgb = RGBColor(0x00, 0x33, 0x66)

    # ---- cover ----
    title_p = None
    for p in doc.paragraphs:
        if p.style.name == "Title":
            title_p = p
            break
    if title_p is None:
        raise RuntimeError("no Title paragraph in the pandoc output")
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_before = Pt(150)
    title_p.paragraph_format.space_after = Pt(18)

    sub = _insert_after(title_p, subtitle)
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(0)
    _run_fonts(sub.runs[0], "Arial", "微软雅黑", size=18, bold=False, color=GREY)

    org = _insert_after(sub, author)
    org.alignment = WD_ALIGN_PARAGRAPH.CENTER
    org.paragraph_format.space_before = Pt(90)
    _run_fonts(org.runs[0], "Arial", "微软雅黑", size=14, bold=False, color=GREY)

    date_p = _insert_after(org, date_text)
    date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _run_fonts(date_p.runs[0], "Arial", "微软雅黑", size=12, bold=False, color=GREY)

    _insert_after(date_p, "").add_run().add_break(WD_BREAK.PAGE)

    # ---- bookmarks on level-1/2 headings ----
    headings = []
    bookmark_id = 0
    for p in doc.paragraphs:
        if p.style.name not in ("Heading 1", "Heading 2"):
            continue
        bookmark_id += 1
        name = "hl_%d" % bookmark_id
        level = 1 if p.style.name == "Heading 1" else 2
        headings.append((level, p.text.strip(), name))
        start = OxmlElement("w:bookmarkStart")
        start.set(qn("w:id"), str(1000000 + bookmark_id))
        start.set(qn("w:name"), name)
        end = OxmlElement("w:bookmarkEnd")
        end.set(qn("w:id"), str(1000000 + bookmark_id))
        pPr = p._p.find(qn("w:pPr"))
        if pPr is not None:
            pPr.addnext(start)
        else:
            p._p.insert(0, start)
        p._p.append(end)

    # ---- replace pandoc's TOC field with a static, hyperlinked TOC ----
    body = doc.element.body
    toc_sdt = body.find(qn("w:sdt"))
    if toc_sdt is None:
        raise RuntimeError("the pandoc output has no TOC (missing --toc?)")
    anchor = toc_sdt.getnext()
    toc_sdt.getparent().remove(toc_sdt)

    def ensure_toc_style(name, size, *, bold=False, indent=None, before=0, after=0):
        st = _get_style(styles, name)
        if st is None:
            st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            st.base_style = _get_style(styles, "Normal")
        st.font.name = "Arial"
        _set_rfonts(st.element.get_or_add_rPr(), "Arial", "微软雅黑")
        st.font.size = Pt(size)
        st.font.bold = bold
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        if indent is not None:
            st.paragraph_format.left_indent = Cm(indent)
        return st

    ensure_toc_style("TOC Title", 20, bold=True, after=18).paragraph_format.alignment = (
        WD_ALIGN_PARAGRAPH.CENTER
    )
    ensure_toc_style("TOC Level 1", 11.5, bold=True, before=8, after=2)
    ensure_toc_style("TOC Level 2", 10.5, bold=False, indent=0.74)

    def add_toc_paragraph(style, text=None):
        p = doc.add_paragraph(style=style)
        anchor.addprevious(p._p)
        if text:
            p.add_run(text)
        return p

    add_toc_paragraph("TOC Title", "目录")
    for level, heading_text, bookmark in headings:
        style = "TOC Level 1" if level == 1 else "TOC Level 2"
        p = add_toc_paragraph(style)
        p.paragraph_format.tab_stops.add_tab_stop(
            TEXT_WIDTH, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
        )
        link = OxmlElement("w:hyperlink")
        link.set(qn("w:anchor"), bookmark)
        run = OxmlElement("w:r")
        text = OxmlElement("w:t")
        text.set(qn("xml:space"), "preserve")
        text.text = heading_text
        run.append(text)
        link.append(run)
        p._p.append(link)
        p.add_run("\t0")

    # ---- page breaks: parts start a page, chapters too (except right after a part) ----
    previous = None
    for p in doc.paragraphs:
        if p.style.name == "Heading 1":
            p.paragraph_format.page_break_before = True
        elif p.style.name == "Heading 2":
            if not (previous is not None and previous.style.name == "Heading 1"):
                p.paragraph_format.page_break_before = True
        if p.text.strip():
            previous = p

    # ---- images: clamp wide images and center them ----
    limit_emu = int(Cm(15.8))
    for inline in body.xpath(".//wp:inline"):
        extent = inline.find(qn("wp:extent"))
        cx = int(extent.get("cx"))
        cy = int(extent.get("cy"))
        if cx > limit_emu:
            ratio = limit_emu / cx
            new_cx, new_cy = int(cx * ratio), int(cy * ratio)
            extent.set("cx", str(new_cx))
            extent.set("cy", str(new_cy))
            for aext in inline.findall(".//{%s}ext" % A_NS):
                aext.set("cx", str(new_cx))
                aext.set("cy", str(new_cy))
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---- header / footer ----
    section.different_first_page_header_footer = True

    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run(title)
    _run_fonts(hrun, "Arial", "微软雅黑", size=9, bold=False, color=GREY)
    pPr = hp._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "BFBFBF")
    pBdr.append(bottom)
    pPr.insert_element_before(pBdr, *_PPR_AFTER_PBDR)

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("第 ")
    _run_fonts(r1, "Arial", "微软雅黑", size=9, bold=False, color=GREY)
    _add_field(fp, "PAGE")
    r2 = fp.add_run(" 页")
    _run_fonts(r2, "Arial", "微软雅黑", size=9, bold=False, color=GREY)
    for r in fp.runs:
        _run_fonts(r, "Arial", "微软雅黑", size=9, bold=False, color=GREY)

    # ---- table style: full grid + shaded header ----
    table_style = _get_style(styles, "Table")
    if table_style is not None:
        tblPr = table_style.element.find(qn("w:tblPr"))
        if tblPr is not None and tblPr.find(qn("w:tblBorders")) is None:
            tbl_borders = OxmlElement("w:tblBorders")
            for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
                el = OxmlElement("w:" + edge)
                el.set(qn("w:val"), "single")
                el.set(qn("w:sz"), "4")
                el.set(qn("w:space"), "0")
                el.set(qn("w:color"), "BFBFBF")
                tbl_borders.append(el)
            cell_margin = tblPr.find(qn("w:tblCellMar"))
            if cell_margin is not None:
                cell_margin.addprevious(tbl_borders)
            else:
                tblPr.append(tbl_borders)
        for cond in table_style.element.findall(qn("w:tblStylePr")):
            if cond.get(qn("w:type")) != "firstRow":
                continue
            tcPr = cond.find(qn("w:tcPr"))
            if tcPr is not None and tcPr.find(qn("w:shd")) is None:
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), "E8EEF7")
                borders = tcPr.find(qn("w:tcBorders"))
                if borders is not None:
                    borders.addnext(shd)
                else:
                    tcPr.insert(0, shd)
            rPr = cond.find(qn("w:rPr"))
            if rPr is None:
                rPr = OxmlElement("w:rPr")
                cond.insert(0, rPr)
            if rPr.find(qn("w:b")) is None:
                rPr.append(OxmlElement("w:b"))

    # ---- document properties ----
    props = doc.core_properties
    props.title = title
    props.author = author
    props.subject = subtitle
    props.comments = ""
    props.language = "zh-CN"

    doc.save(str(out_docx))


# ---------------------------------------------------------------------------
# LibreOffice render + TOC page numbers
# ---------------------------------------------------------------------------


def _soffice_candidates(explicit):
    candidates = []
    if explicit:
        candidates.append(explicit)
    env = os.environ.get("SOFFICE", "")
    if env:
        candidates.append(env)
    which = shutil.which("soffice")
    if which:
        candidates.append(which)
    for path in sorted(Path("/opt").glob("libreoffice*/program/soffice"), reverse=True):
        candidates.append(str(path))
    for path in ("/usr/lib/libreoffice/program/soffice",):
        if os.path.exists(path):
            candidates.append(path)
    seen = set()
    result = []
    for c in candidates:
        if c and c not in seen and Path(c).exists():
            seen.add(c)
            result.append(c)
    return result


def _render_pdf(docx_path: Path, pdf_path: Path, candidates, workdir: Path) -> str:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    produced = pdf_path.parent / (docx_path.stem + ".pdf")
    last_err = ""
    for i, exe in enumerate(candidates):
        profile = workdir / ("lo-profile-%d" % i)
        if produced.exists():
            produced.unlink()
        try:
            res = subprocess.run(
                [
                    exe,
                    "-env:UserInstallation=%s" % profile.as_uri(),
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(pdf_path.parent),
                    str(docx_path),
                ],
                capture_output=True,
                text=True,
            )
            last_err = (res.stdout + res.stderr).strip()[-500:]
        except OSError as exc:
            last_err = str(exc)
            continue
        if produced.exists():
            if produced != pdf_path:
                produced.replace(pdf_path)
            return exe
    raise RuntimeError(
        "LibreOffice could not convert the document to PDF; pass --soffice "
        "(tried: %s). Last output: %s"
        % (", ".join(candidates), last_err)
    )


def _read_top_outline(pdf_path: Path):
    reader = PdfReader(str(pdf_path))

    def walk(items, depth=0):
        for item in items:
            if isinstance(item, list):
                yield from walk(item, depth + 1)
            else:
                try:
                    page = reader.get_destination_page_number(item) + 1
                except Exception:
                    page = None
                yield depth, str(item.title).strip(), page

    return [entry for entry in walk(reader.outline) if entry[0] <= 1], len(reader.pages)


def _fill_toc(src_docx: Path, dst_docx: Path, outline) -> None:
    doc = Document(str(src_docx))
    entries = [
        p for p in doc.paragraphs if p.style.name in ("TOC Level 1", "TOC Level 2")
    ]
    if len(entries) != len(outline):
        raise RuntimeError(
            "TOC entry count (%d) does not match the PDF outline (%d)"
            % (len(entries), len(outline))
        )
    for paragraph, (depth, title, page) in zip(entries, outline):
        level = 1 if paragraph.style.name == "TOC Level 1" else 2
        if level != depth + 1:
            raise RuntimeError("TOC level mismatch for %r" % paragraph.text)
        if paragraph.text.rsplit("\t", 1)[0].strip() != title:
            raise RuntimeError(
                "TOC title mismatch: %r != %r" % (paragraph.text, title)
            )
        paragraph.runs[-1].text = "\t%d" % page
    doc.save(str(dst_docx))


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a Word (.docx) book from the Sphinx documentation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--ref",
        help="git ref whose docs are built, e.g. origin/2.18.0 "
        "(default: the working tree)",
    )
    source_group.add_argument(
        "--source", help="docs source directory (default: <repo>/source)"
    )
    parser.add_argument(
        "--repo", default=None, help="repository root (default: parent of tools/)"
    )
    parser.add_argument(
        "--output", help="output .docx path (default: <repo>/VQNet-<version>-文档.docx)"
    )
    parser.add_argument("--title", help="cover and header title")
    parser.add_argument("--subtitle", default="API 与示例文档", help="cover subtitle")
    parser.add_argument("--author", default="本源量子", help="cover author")
    parser.add_argument(
        "--overview-title", default="概述", help="title of the index page part"
    )
    parser.add_argument("--date", help="cover date text (default: today)")
    parser.add_argument("--lang", default="zh-CN", help="HTML language tag")
    parser.add_argument("--soffice", help="path to the LibreOffice executable")
    parser.add_argument("--workdir", help="directory for intermediate files")
    parser.add_argument(
        "--keep-workdir", action="store_true", help="keep the intermediate files"
    )
    parser.add_argument(
        "--pdf", action="store_true", help="also write a PDF next to the .docx"
    )
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve() if args.repo else REPO
    temp_workdir = args.workdir is None
    work = (
        Path(tempfile.mkdtemp(prefix="vqnet-word-"))
        if temp_workdir
        else Path(args.workdir).resolve()
    )
    work.mkdir(parents=True, exist_ok=True)

    try:
        if args.ref:
            _export_ref(repo, args.ref, work / "src")
            src = work / "src" / "source"
        elif args.source:
            src = Path(args.source).resolve()
        else:
            src = repo / "source"
        if not (src / "conf.py").exists():
            _die("not a Sphinx source directory: %s" % src)

        release = _read_release(src)
        version = release.lstrip("vV") if release else ""
        title = args.title or (
            "VQNet %s 文档" % version if version else "VQNet 文档"
        )
        date_text = args.date or "%d 年 %d 月" % (_date.today().year, _date.today().month)
        output = (
            Path(args.output).resolve()
            if args.output
            else repo / ("VQNet-%s-文档.docx" % (version or "docs"))
        )
        output.parent.mkdir(parents=True, exist_ok=True)

        print("source :", src)
        print("release:", release)
        print("title  :", title)

        print("[1/5] building HTML ...")
        html_dir = work / "html"
        _build_html(src, html_dir)

        print("[2/5] merging pages ...")
        parts = _merge_pages(
            html_dir, src / "index.rst", work / "merged.html", args.overview_title, args.lang
        )
        print("      parts:", [caption for caption, _ in parts if caption])

        print("[3/5] converting HTML to DOCX ...")
        _to_docx(work / "merged.html", work / "raw.docx", title, html_dir)

        print("[4/5] post-processing DOCX ...")
        _stage_docx(
            work / "raw.docx",
            work / "stage.docx",
            title=title,
            subtitle=args.subtitle,
            author=args.author,
            date_text=date_text,
        )

        print("[5/5] filling TOC page numbers via LibreOffice ...")
        candidates = _soffice_candidates(args.soffice)
        if not candidates:
            _die("LibreOffice not found; pass --soffice or set SOFFICE")

        def render(docx_path, pdf_path):
            nonlocal candidates
            used = _render_pdf(docx_path, pdf_path, candidates, work)
            candidates = [used] + [c for c in candidates if c != used]
            return pdf_path

        render(work / "stage.docx", work / "stage.pdf")
        outline, _ = _read_top_outline(work / "stage.pdf")
        if not outline:
            _die("the rendered PDF has no outline; cannot number the TOC")
        _fill_toc(work / "stage.docx", work / "final.docx", outline)

        last_pdf = None
        stable = False
        for attempt in range(4):
            pdf = work / ("final-%d.pdf" % attempt)
            render(work / "final.docx", pdf)
            last_pdf = pdf
            fresh, _ = _read_top_outline(pdf)
            if [t[1] for t in fresh] != [t[1] for t in outline]:
                _die("the heading outline changed between passes")
            if [t[2] for t in fresh] == [t[2] for t in outline]:
                stable = True
                break
            print("      page numbers shifted, refilling TOC ...")
            _fill_toc(work / "final.docx", work / "final.docx", fresh)
            outline = fresh
        if not stable:
            print("warning: TOC page numbers did not stabilize", file=sys.stderr)

        shutil.copyfile(work / "final.docx", output)
        pages = len(PdfReader(str(last_pdf)).pages)
        print("output :", output)
        print("pages  :", pages, "| TOC entries:", len(outline))
        if args.pdf:
            pdf_out = output.with_suffix(".pdf")
            shutil.copyfile(last_pdf, pdf_out)
            print("pdf    :", pdf_out)
        return 0
    finally:
        if temp_workdir and not args.keep_workdir:
            shutil.rmtree(work, ignore_errors=True)
        elif args.keep_workdir:
            print("workdir:", work)


if __name__ == "__main__":
    sys.exit(main())
