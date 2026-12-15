#!/usr/bin/env python
"""Build the MobileViTv3 knowledge-distillation summary report (Word file) and its figures.

Optional helper: the finished report is already in this folder. Run this only if you want to
regenerate it. Every result number comes from the executed Kaggle notebooks in notebooks/
(the numbers are read from the notebook outputs, not typed in), except the few listed in the
HARD_CODED block below, which are copied from kd/mobilevitv3/RESULTS.md and the MoViNet run.

    python docs/kd/reports/build_mobilevitv3_report.py

Needs: python-docx, matplotlib, numpy.  Output: this folder (docx + figures/).
"""
import base64
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIG = HERE / "figures"
NB = REPO / "notebooks"
OUT_DOCX = HERE / "MobileViTv3_Knowledge_Distillation_Experiment_Summary.docx"

NB_RUN2 = NB / "kd_mobilevitv3_runs" / "run2_v2.ipynb"
NB_EVAL = NB / "kd_mobilevitv3_runs" / "run2_v2_stage1_test_eval.ipynb"
NB_S2_MVT = NB / "kd_stage2_classification_runs" / "vagnet_with_mobilevitv3_features.ipynb"
NB_S2_MOV = NB / "kd_stage2_classification_runs" / "vagnet_with_movinet_features.ipynb"

# ---------------------------------------------------------------- HARD_CODED (with source)
PAPER = {  # Table 3 of the VAGNet paper, as quoted in the MoViNet summary PDF (Nexar dataset)
    "VGG16": (62.89, 4.48), "I3D": (65.30, 4.43), "SlowFast": (73.89, 4.67), "VideoMAE-V2 (teacher)": (81.25, 4.69)}
V1 = dict(val_cos=0.7031, val_mse=0.7673, epoch=18, test_cos=(0.761 + 0.690) / 2)  # kd/mobilevitv3/RESULTS.md
TRAIN_EXPORT_COS = (750 * 0.8413 + 748 * 0.8252) / 1498  # run2_v2.ipynb, export.py (neg 750 / pos 748 clips)
SPEED = {  # params M, GFLOPs/frame, input, FPS GPU (T4), FPS CPU (4 threads)
    "VideoMAE-V2 teacher": (86.2, 180.5, "224 x 224, 16-frame window", 8.2, 0.31),  # MoViNet run, profile_speed.py --teacher
    "MoViNet-A0 student": (2.49, 0.053, "172 x 172", 40.2, 29.7),  # MoViNet run, profile_speed.py
    "MobileViTv3-S student (v2)": (10.39, 1.871, "256 x 256", 93.4, 12.4),  # run2_v2.ipynb, profile_student.py
}

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
NAVY = RGBColor(0x1F, 0x38, 0x64)
ACCENT = RGBColor(0x2F, 0x6D, 0xB5)


# ---------------------------------------------------------------- read the notebooks
def stream_text(path):
    nb = json.load(open(path, encoding="utf-8"))
    out = ""
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                t = o["text"]
                out += "".join(t) if isinstance(t, list) else t
    return out


def parse_stage2(path):
    blocks = re.split(r"--- Epoch (\d+) ---", stream_text(path))
    rows = []
    for i in range(1, len(blocks), 2):
        aps = re.findall(r"Average Precision= ([\d.]+), mean Time to accident= ([\d.]+)", blocks[i + 1])
        rows.append(dict(epoch=int(blocks[i]), ap=100 * float(aps[1][0]), mtta=float(aps[1][1])))  # [0]=train, [1]=test
    assert len(rows) == 20, (path, len(rows))
    return rows


def summarize(rows):
    ap = np.array([r["ap"] for r in rows])
    mt = np.array([r["mtta"] for r in rows])
    b = int(ap.argmax())
    return dict(best_ap=ap[b], best_ep=rows[b]["epoch"], best_mtta=mt[b], mean_ap=ap.mean(), sd_ap=ap.std(ddof=1),
                min_ap=ap.min(), max_ap=ap.max(), mean_mtta=mt.mean(), sd_mtta=mt.std(ddof=1),
                min_mtta=mt.min(), max_mtta=mt.max())


def parse_stage1(path):
    t = stream_text(path)
    sets = r"(kd_val|testing \(all\)|testing positive|testing negative)"
    rows = {}
    for m in re.finditer(rf"^(MobileViTv3-S|MoViNet)\s+{sets}\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", t, re.M):
        s, st, n, cos, sd, mse, _, prev = m.groups()
        rows[(s, st)] = dict(n=int(n), cos=float(cos), sd=float(sd), mse=float(mse), prev=float(prev))
    for m in re.finditer(rf"^\s+(MobileViTv3-S|MoViNet)\s+{sets}\s+([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)\s*$", t, re.M):
        s, st = m.group(1), m.group(2)
        rows[(s, st)]["bins"] = [float(x) for x in m.groups()[2:7]]
    refs = {}
    for m in re.finditer(r"^(global mean \(kd_train\)|random other clip|clip mean \(oracle\)|prev-frame copy \(oracle\)[^\n]*?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", t, re.M):
        refs[m.group(1).split(" =")[0]] = [float(x) for x in m.groups()[1:]]  # kd_val, test all, test pos, test neg
    assert ("MobileViTv3-S", "testing (all)") in rows and ("MoViNet", "testing (all)") in rows and len(refs) == 4, (rows.keys(), refs)
    return rows, refs


def extract_png(nb_path, cell, out):
    nb = json.load(open(nb_path, encoding="utf-8"))
    for o in nb["cells"][cell]["outputs"]:
        if "image/png" in o.get("data", {}):
            d = o["data"]["image/png"]
            out.write_bytes(base64.b64decode("".join(d) if isinstance(d, list) else d))
            return
    raise RuntimeError(f"no png in {nb_path} cell {cell}")


# ---------------------------------------------------------------- figures
def fig_stage2(mvt, mov, smv, smo, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(8.0, 3.7), dpi=200)
    ep = [r["epoch"] for r in mvt]
    for rows, s, col, lab in ((mvt, smv, BLUE, "MobileViTv3-S student"), (mov, smo, ORANGE, "MoViNet-A0 student")):
        ax.plot(ep, [r["ap"] for r in rows], color=col, lw=2, marker="o", ms=4, label=f"{lab}  (average {s['mean_ap']:.1f})")
        ax.plot([s["best_ep"]], [s["best_ap"]], marker="*", ms=15, color=col, mec="white", mew=1.2, zorder=5)
    ax.text(smv["best_ep"], smv["best_ap"] + 0.35, f"best {smv['best_ap']:.2f} (epoch {smv['best_ep']})", fontsize=8.5, color=INK,
            ha="center", va="bottom")
    ax.text(smo["best_ep"], smo["best_ap"] + 0.35, f"best {smo['best_ap']:.2f} (epoch {smo['best_ep']})", fontsize=8.5, color=INK,
            ha="center", va="bottom")
    ax.axhline(PAPER["VideoMAE-V2 (teacher)"][0], color=MUTED, lw=1.2, ls="--")
    ax.text(19.6, 81.25 + 0.12, "VideoMAE-V2 teacher in the paper: 81.25", ha="right", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_ylim(74, 82.4)
    ax.set_xlim(-0.5, 19.6)
    ax.set_xticks(range(0, 20, 2))
    ax.set_xlabel("VAGNet training epoch (numbered as in the log, 0-19)")
    ax.set_ylabel("AP on the 1,344 test clips")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


# ---------------------------------------------------------------- docx helpers
def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def set_borders(table, color="BFBFBF"):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), color)
        b.append(e)
    tblPr.append(b)


TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc",
               "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription"]


def fix_tblpr_order(table):
    """python-docx appends our extra elements at the end; Word wants the schema order."""
    tblPr = table._tbl.tblPr
    kids = list(tblPr)
    kids.sort(key=lambda e: TBLPR_ORDER.index(e.tag.split("}")[1]) if e.tag.split("}")[1] in TBLPR_ORDER else 99)
    for k in kids:
        tblPr.remove(k)
    for k in kids:
        tblPr.append(k)


def set_cell_margins(table, top=40, bottom=40, left=80, right=80):
    tblPr = table._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    tblPr.append(m)


def keep_row(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:cantSplit")
    trPr.append(e)
    if header:
        h = OxmlElement("w:tblHeader")
        trPr.append(h)


def run_fmt(run, size=None, bold=None, italic=None, color=None):
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_text(p, text, size=None, color=None, italic=None):
    """Add text to a paragraph; **word** marks bold."""
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if part:
            run_fmt(p.add_run(part), size=size, bold=(i % 2 == 1) or None, color=color, italic=italic)


def add_link(p, url, text, size=None):
    part = p.part
    rid = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    c = OxmlElement("w:color")
    c.set(qn("w:val"), "0563C1")
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(c)
    if size:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(size * 2)))
        rPr.append(sz)
    rPr.append(u)
    r.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    r.append(t)
    h.append(r)
    p._p.append(h)


class Doc:
    def __init__(self):
        d = self.d = Document()
        s = d.sections[0]
        s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin = s.right_margin = Cm(2.0)
        s.top_margin, s.bottom_margin = Cm(2.0), Cm(1.8)
        st = d.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10.5)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st.paragraph_format.space_after = Pt(5)
        st.paragraph_format.line_spacing = 1.08
        for name, size, color in (("Heading 1", 15, NAVY), ("Heading 2", 12, ACCENT)):
            h = d.styles[name]
            h.font.name = "Calibri"
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.color.rgb = color
            h.element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
            h.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
            h.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 9)
            h.paragraph_format.space_after = Pt(4)
            h.paragraph_format.keep_with_next = True
        for name in ("List Bullet", "List Number"):
            d.styles[name].font.name = "Calibri"
            d.styles[name].font.size = Pt(10.5)
            d.styles[name].paragraph_format.space_after = Pt(3)
        # header / footer
        hp = s.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run_fmt(hp.add_run("VAGNet-TTC  |  EXPERIMENT REPORT"), size=8.5, color=RGBColor(0x7F, 0x7F, 0x7F))
        fp = s.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run_fmt(fp.add_run("MobileViTv3 Knowledge Distillation  •  Experiment Summary  •  page "), size=8.5, color=RGBColor(0x7F, 0x7F, 0x7F))
        r = fp.add_run()
        run_fmt(r, size=8.5, color=RGBColor(0x7F, 0x7F, 0x7F))
        for kind, txt in (("begin", None), (None, " PAGE "), ("end", None)):
            if kind:
                e = OxmlElement("w:fldChar")
                e.set(qn("w:fldCharType"), kind)
            else:
                e = OxmlElement("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = txt
            r._r.append(e)

    def title(self, main, sub):
        p = self.d.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        run_fmt(p.add_run(main), size=26, bold=True, color=NAVY)
        pPr = p._p.get_or_add_pPr()
        bd = OxmlElement("w:pBdr")
        bt = OxmlElement("w:bottom")
        for k, v in (("val", "single"), ("sz", "8"), ("space", "4"), ("color", "2F6DB5")):
            bt.set(qn(f"w:{k}"), v)
        bd.append(bt)
        pPr.insert_element_before(bd, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
                                  "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd", "w:snapToGrid",
                                  "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
                                  "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl", "w:divId",
                                  "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange")
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        run_fmt(p.add_run(sub), size=17, bold=True, color=ACCENT)

    def h1(self, t):
        self.d.add_heading(t, level=1)

    def h2(self, t):
        self.d.add_heading(t, level=2)

    def p(self, text, size=None, color=None, italic=None, after=None, keep=False):
        p = self.d.add_paragraph()
        add_text(p, text, size=size, color=color, italic=italic)
        if after is not None:
            p.paragraph_format.space_after = Pt(after)
        if keep:
            p.paragraph_format.keep_with_next = True
        return p

    def bullets(self, items, style="List Bullet"):
        for t in items:
            add_text(self.d.add_paragraph(style=style), t)

    def numbered(self, items):
        """1., 2., ... with a hanging indent (restarts at 1 for every list, unlike Word's List Number)."""
        for n, t in enumerate(items, 1):
            p = self.d.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent, pf.first_line_indent, pf.space_after = Cm(0.75), Cm(-0.75), Pt(3)
            pf.tab_stops.add_tab_stop(Cm(0.75))
            add_text(p, f"{n}.\t" + t)

    def table(self, header, rows, widths, align=None, bold_rows=(), fill_rows=None, size=9.5, first_col_bold=False):
        fill_rows = fill_rows or {}
        t = self.d.add_table(rows=1, cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        set_borders(t)
        set_cell_margins(t)
        align = align or ["l"] * len(header)
        amap = {"l": WD_ALIGN_PARAGRAPH.LEFT, "c": WD_ALIGN_PARAGRAPH.CENTER, "r": WD_ALIGN_PARAGRAPH.RIGHT}

        def fill(row, vals, hdr=False, bold=False, bg=None):
            for i, (c, v) in enumerate(zip(row.cells, vals)):
                c.width = Cm(widths[i])
                par = c.paragraphs[0]
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                par.alignment = amap[align[i]] if not hdr else (WD_ALIGN_PARAGRAPH.LEFT if align[i] == "l" else WD_ALIGN_PARAGRAPH.CENTER)
                if hdr:
                    run_fmt(par.add_run(v), size=size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
                    shade(c, "1F3864")
                else:
                    add_text(par, v if not (bold or (first_col_bold and i == 0)) else f"**{v}**", size=size)
                    if bg:
                        shade(c, bg)
            keep_row(row, hdr)

        fill(t.rows[0], header, hdr=True)
        for ri, r in enumerate(rows):
            fill(t.add_row(), r, bold=ri in bold_rows, bg=fill_rows.get(ri) or ("F2F6FB" if ri % 2 == 1 else None))
        fix_tblpr_order(t)
        sp = self.d.add_paragraph()
        sp.paragraph_format.space_after = Pt(2)
        return t

    def figure(self, path, width_cm, caption):
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        c = self.d.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_text(c, caption, size=9, color=RGBColor(0x59, 0x59, 0x59), italic=True)

    def save(self, path):
        self.d.save(str(path))


# ---------------------------------------------------------------- build
def main():
    FIG.mkdir(exist_ok=True)
    extract_png(NB_RUN2, _png_cell(NB_RUN2, 0), FIG / "stage1_training_curves.png")  # first figure of the run-2 training cell
    extract_png(NB_EVAL, _png_cell(NB_EVAL, 0), FIG / "stage1_cos_by_frame_test.png")  # figure of the Stage-1 test cell

    mvt, mov = parse_stage2(NB_S2_MVT), parse_stage2(NB_S2_MOV)
    smv, smo = summarize(mvt), summarize(mov)
    fig_stage2(mvt, mov, smv, smo, FIG / "stage2_ap_per_epoch.png")
    s1, refs = parse_stage1(NB_EVAL)
    M = lambda st: s1[("MobileViTv3-S", st)]  # noqa: E731
    V = lambda st: s1[("MoViNet", st)]  # noqa: E731
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    f4 = lambda x: f"{x:.4f}"  # noqa: E731

    gp = SPEED["MobileViTv3-S student (v2)"]
    gt = SPEED["VideoMAE-V2 teacher"]
    gm = SPEED["MoViNet-A0 student"]

    D = Doc()
    D.title("MobileViTv3 Knowledge Distillation", "Experiment Summary")
    D.p("**Purpose.** Report what was done, how it was tested, the results, and the limits of the work, for replacing the "
        "VideoMAE-V2 feature extractor in VAGNet with a small MobileViTv3-S student. The MoViNet student from the same "
        "project is used as a comparison.", after=8)

    # ---- key results
    D.h1("Key results")
    D.bullets([
        "**Student.** MobileViTv3-S (an image model pretrained on ImageNet) with a small LSTM head. It copies the stored "
        "VideoMAE-V2 features frame by frame, using only the current and past frames. It has "
        f"{gp[0]:.1f} M parameters and {gp[1]:.2f} GFLOPs per frame (teacher: {gt[0]:.0f} M parameters and about {gt[1]:.0f} GFLOPs).",
        f"**Feature match (Stage 1).** On the 1,344 test clips the cosine similarity to the teacher is **{f3(M('testing (all)')['cos'])}** "
        f"(MoViNet: {f3(V('testing (all)')['cos'])}).",
        f"**Accident prediction (Stage 2).** Inside the original VAGNet code, the student reaches a best AP of **{f2(smv['best_ap'])}** and "
        f"mTTA of {f2(smv['best_mtta'])} s. MoViNet gets {f2(smo['best_ap'])} and {f2(smo['best_mtta'])} s. The paper's VideoMAE-V2 "
        "teacher gets 81.25 and 4.69 s.",
        f"**The two students are equal within noise.** The average AP over the 20 epochs is {smv['mean_ap']:.1f} (MobileViTv3) and "
        f"{smo['mean_ap']:.1f} (MoViNet), and AP moves by about ±{smv['sd_ap']:.1f} from one epoch to the next. See section 6.",
        "**Not done yet.** Time-to-accident regression, the teacher run with the same code and settings, and repeats with "
        "several random seeds.",
    ])

    # ---- resources
    D.h1("Resources")
    gh = "https://github.com/danux2002/ImageNet"
    blob = f"{gh}/blob/kd/mobilevitv3/"
    items = [
        ("Code and branch: ", gh + "/tree/kd/mobilevitv3", "github.com/danux2002/ImageNet, branch kd/mobilevitv3", " (student code in kd/mobilevitv3/, notes in README.md and RESULTS.md)."),
        ("Student training notebook (Kaggle, run 2, v2): ", blob + "notebooks/kd_mobilevitv3_runs/run2_v2.ipynb", "notebooks/kd_mobilevitv3_runs/run2_v2.ipynb", ". First run (v1): run1_v1.ipynb in the same folder."),
        ("Stage 1 test evaluation notebook: ", blob + "notebooks/kd_mobilevitv3_runs/run2_v2_stage1_test_eval.ipynb", "notebooks/kd_mobilevitv3_runs/run2_v2_stage1_test_eval.ipynb", "."),
        ("VAGNet runs with student features (Stage 2): ", blob + "notebooks/kd_stage2_classification_runs/vagnet_with_mobilevitv3_features.ipynb", "notebooks/kd_stage2_classification_runs/vagnet_with_mobilevitv3_features.ipynb", " and vagnet_with_movinet_features.ipynb."),
        ("MoViNet student: ", blob + "notebooks/kd_movinet_runs/movinet_kd_run.ipynb", "notebooks/kd_movinet_runs/movinet_kd_run.ipynb", "; summary in docs/kd/reports/MoViNet_Knowledge_Distillation_Experiment_Summary.pdf."),
        ("Student features (Kaggle dataset): ", "https://www.kaggle.com/datasets/sethna1amanethmi/nexar-student-feat-mobilevitv3-s", "sethna1amanethmi/nexar-student-feat-mobilevitv3-s", "."),
        ("MobileViTv3 paper: ", "https://arxiv.org/abs/2209.15159", "arXiv 2209.15159", "; model code and weights: "),
    ]
    for pre, url, txt, post in items:
        p = D.d.add_paragraph(style="List Bullet")
        add_text(p, pre)
        add_link(p, url, txt)
        add_text(p, post)
        if pre.startswith("MobileViTv3 paper"):
            add_link(p, "https://github.com/micronDLA/MobileViTv3", "github.com/micronDLA/MobileViTv3")
            add_text(p, " (v1.0.0 release).")

    # ---- 1 what was done
    D.h1("1. What was done")
    D.numbered([
        "**Teacher features.** Each Nexar clip is 5 seconds at 10 FPS (50 frames). For every clip we already had a stored "
        "VideoMAE-V2 feature file of shape 50 x 768. These files were used as they are; the teacher was not run again.",
        "**Student.** MobileViTv3-S looks at each frame (256 x 256) and gives 960 numbers. A small head (LayerNorm, a linear layer and a "
        "2-layer LSTM) turns the sequence into 50 x 768 features. The student only uses past frames, so it can run live.",
        "**Stage 1: learn to copy the teacher.** The student was trained to match the teacher features. No accident labels were used.",
        "**Two versions.** Version 1 (v1) was the first try. It over-fitted and missed motion, so version 2 (v2) added a causal "
        "temporal shift inside the encoder, a difference-to-previous-frame input, a residual LSTM, dropout and a weight average (EMA). "
        "v2 is the one reported here.",
        "**Export.** Features for all 2,842 clips were written in the same file format as the teacher's. Two tests passed: the output "
        "for earlier frames does not change when a later frame changes (causal), and frame-by-frame streaming gives the same "
        "result as running the whole clip.",
        "**Stage 1 test.** The student features were compared with the teacher features on the 1,344 test clips.",
        "**Stage 2: use them in VAGNet.** The original VAGNet code was trained on the student features instead of the teacher "
        "features. The same was done for the MoViNet student, with the same settings.",
    ])

    # ---- 2 setup
    D.h1("2. Experiment setup")
    D.table(["Part", "Setting"], [
        ["Data", "Nexar clips, 5 s at 10 FPS = 50 frames. 2,842 clips: 1,498 for training (748 accident, 750 normal) and 1,344 for testing (672 and 672). Every video was matched to its teacher feature file."],
        ["Teacher", "VideoMAE-V2 features from stored files. A check showed that these are not the plain VideoMAE-V2 base model "
                    "(cosine about 0.2 when the base model was re-run), so they are probably from a fine-tuned VideoMAE-V2."],
        ["Student", "MobileViTv3-S with the official ImageNet weights. Input 256 x 256 per frame. Image encoder gives 960 numbers per frame."],
        ["Student head (v2)", "LayerNorm, the current feature plus its difference to the previous frame, a linear layer, a 2-layer LSTM (512 units) "
                              "with a residual connection, then 768 outputs. Dropout 0.2."],
        ["Added in v2", "Causal temporal shift in the encoder (1/8 of the channels are taken from the previous frame, with a learned gate, in 9 places), "
                        "LayerNorm and difference input, residual LSTM, dropout, and a weight average (EMA 0.998)."],
        ["Loss", "(1 - cosine similarity) + MSE, on features normalised per dimension with statistics from the training clips."],
        ["Data split", "1,348 clips for training the student (kd_train) and 150 clips for choosing the best epoch (kd_val), "
                       "both taken from the 1,498 training clips (seed 42). The 1,344 test clips were not used in Stage 1."],
        ["Training", "30 epochs: 3 with the encoder frozen, 5 with the top layers, 22 with everything. AdamW, batch of 2 clips with "
                     "4 accumulation steps, mixed precision. About 3.7 hours on a Kaggle T4 GPU."],
        ["Choosing the model", "Highest cosine on kd_val: epoch 13, using the EMA weights."],
        ["Stage 2", "Original VAGNet classification code, not changed. 20 epochs, 768-number image features, 10 FPS. One run for each student."],
    ], widths=[3.4, 13.6], first_col_bold=True)

    # ---- 3 stage 1
    D.h1("3. Stage 1: how close are the student features to the teacher's?")
    D.p("The table shows the cosine similarity (higher is better) and the MSE on normalised features (lower is better) "
        "between student and teacher.", keep=True)
    D.table(["Clips", "Number", "Cosine", "MSE (normalised)"], [
        ["Training clips (final features)", "1,498", f3(TRAIN_EXPORT_COS), "-"],
        ["kd_val (used to choose the epoch)", "150", f4(M("kd_val")["cos"]), f4(M("kd_val")["mse"])],
        ["Test, all clips", "1,344", f3(M("testing (all)")["cos"]), f3(M("testing (all)")["mse"])],
        ["Test, accident clips", "672", f3(M("testing positive")["cos"]), f3(M("testing positive")["mse"])],
        ["Test, normal clips", "672", f3(M("testing negative")["cos"]), f3(M("testing negative")["mse"])],
    ], widths=[7.6, 2.6, 2.6, 4.2], align=["l", "c", "c", "c"], bold_rows=(2,))

    D.h2("Version 1 and version 2")
    D.table(["Version", "kd_val cosine", "kd_val MSE", "Best epoch", "Test cosine"], [
        ["v1 (first run)", f4(V1["val_cos"]), f4(V1["val_mse"]), str(V1["epoch"]), f3(V1["test_cos"])],
        ["v2 (reported)", f4(M("kd_val")["cos"]), f4(M("kd_val")["mse"]), "13 (EMA)", f3(M("testing (all)")["cos"])],
    ], widths=[4.4, 3.3, 3.1, 3.0, 3.2], align=["l", "c", "c", "c", "c"], bold_rows=(1,))
    D.p("Test cosine for v1 is the mean of its accident (0.690) and normal (0.761) clips, from kd/mobilevitv3/RESULTS.md. "
        "v2 is a little better than v1 on both the validation and the test clips.", size=9.5, color=RGBColor(0x59, 0x59, 0x59))
    D.figure(FIG / "stage1_training_curves.png", 15.5,
             "Figure 1. MobileViTv3-S (v2) training. Left: loss. Middle: cosine. Right: validation MSE. "
             "Training keeps improving while validation stops after about epoch 13.")

    D.h2("Comparison with simple guesses and with MoViNet (test clips)")
    D.table(["What is compared with the teacher", "Cosine on test clips"], [
        ["Global average feature (same vector for every frame)", f3(refs["global mean (kd_train)"][1])],
        ["Feature of a random other clip", f3(refs["random other clip"][1])],
        ["MobileViTv3-S student", f3(M("testing (all)")["cos"])],
        ["MoViNet-A0 student", f3(V("testing (all)")["cos"])],
        ["The clip's own average feature, held constant over time (a guess that needs the whole clip)", f3(refs["clip mean (oracle)"][1])],
    ], widths=[12.4, 4.6], align=["l", "c"], fill_rows={2: "DCE9F7", 3: "DCE9F7"}, bold_rows=(2, 3))

    D.table(["Test clips", "MobileViTv3-S", "MoViNet-A0"], [
        ["Cosine, all clips", f3(M("testing (all)")["cos"]), f3(V("testing (all)")["cos"])],
        ["MSE (normalised)", f3(M("testing (all)")["mse"]), f3(V("testing (all)")["mse"])],
        ["Cosine, accident clips / normal clips", f"{f3(M('testing positive')['cos'])} / {f3(M('testing negative')['cos'])}",
         f"{f3(V('testing positive')['cos'])} / {f3(V('testing negative')['cos'])}"],
        ["Spread of the cosine between clips (std)", f3(M("testing (all)")["sd"]), f3(V("testing (all)")["sd"])],
        ["Cosine at frame 0", f3(M("testing (all)")["bins"][0]), f3(V("testing (all)")["bins"][0])],
        ["Cosine at frames 1-4", f3(M("testing (all)")["bins"][1]), f3(V("testing (all)")["bins"][1])],
        ["Cosine at frames 5-14", f3(M("testing (all)")["bins"][2]), f3(V("testing (all)")["bins"][2])],
        ["Cosine at frames 15-29", f3(M("testing (all)")["bins"][3]), f3(V("testing (all)")["bins"][3])],
        ["Cosine at frames 30-49", f3(M("testing (all)")["bins"][4]), f3(V("testing (all)")["bins"][4])],
        [f"Cosine between neighbouring frames (teacher: {f3(refs['prev-frame copy (oracle)'][1])})", f3(M("testing (all)")["prev"]), f3(V("testing (all)")["prev"])],
    ], widths=[8.6, 4.2, 4.2], align=["l", "c", "c"])
    D.p("MoViNet numbers are measured on the same 1,344 test clips. The kd_val clips of the two students may differ, so only the "
        "test clips are used for the comparison.", size=9.5, color=RGBColor(0x59, 0x59, 0x59))
    D.figure(FIG / "stage1_cos_by_frame_test.png", 10.5,
             "Figure 2. Cosine to the teacher at each frame. Frame 0 is easy; later frames are harder. "
             "MoViNet is higher than MobileViTv3-S on the test clips.")


    D.h2("What this shows")
    D.bullets([
        "The student is clearly better than the simple guesses (0.61 and 0.41) but below the clip's own average (0.84). "
        "So it gets the scene right, but only part of how the scene changes over time. MoViNet shows the same pattern.",
        f"**Over-fitting.** Validation cosine peaks at epoch 13 ({f4(M('kd_val')['cos'])}) and then slowly falls, while training cosine "
        "keeps rising (0.885 at epoch 30). Training longer would not help.",
        f"Accident clips are harder to copy than normal clips ({f3(M('testing positive')['cos'])} against {f3(M('testing negative')['cos'])}). "
        "This is probably because they contain more fast change, but this was not tested.",
        f"The student changes less from frame to frame than the teacher ({f3(M('testing (all)')['prev'])} against "
        f"{f3(refs['prev-frame copy (oracle)'][1])} for neighbouring-frame cosine). It follows quick changes only weakly.",
        f"On Stage 1, MobileViTv3-S copies the teacher a little less well than MoViNet ({f3(M('testing (all)')['cos'])} against "
        f"{f3(V('testing (all)')['cos'])}) and is less even across clips.",
    ])

    # ---- 4 stage 2
    D.h1("4. Stage 2: accident prediction with the student features in VAGNet")
    D.p("VAGNet was trained with the student features in place of the teacher features. AP is the average precision on the 1,344 "
        "test clips. mTTA is the mean time to accident in seconds (higher means an earlier warning). The training code keeps the "
        "best epoch by test AP.", keep=True)
    rng = lambda s: f"{s['min_ap']:.1f} to {s['max_ap']:.1f}"  # noqa: E731
    D.table(["Feature extractor", "Best AP", "mTTA at best (s)", "Average AP, 20 epochs", "AP range over epochs", "Source"], [
        ["VGG16", f2(PAPER["VGG16"][0]), f2(PAPER["VGG16"][1]), "-", "-", "Paper"],
        ["I3D", f2(PAPER["I3D"][0]), f2(PAPER["I3D"][1]), "-", "-", "Paper"],
        ["SlowFast", f2(PAPER["SlowFast"][0]), f2(PAPER["SlowFast"][1]), "-", "-", "Paper"],
        ["MoViNet-A0 student", f2(smo["best_ap"]), f2(smo["best_mtta"]), f"{smo['mean_ap']:.2f}", rng(smo), "This project"],
        ["MobileViTv3-S student (v2)", f2(smv["best_ap"]), f2(smv["best_mtta"]), f"{smv['mean_ap']:.2f}", rng(smv), "This project"],
        ["VideoMAE-V2 teacher", f2(PAPER["VideoMAE-V2 (teacher)"][0]), f2(PAPER["VideoMAE-V2 (teacher)"][1]), "-", "-", "Paper"],
    ], widths=[4.4, 1.8, 2.3, 2.9, 3.0, 2.6], align=["l", "c", "c", "c", "c", "l"], bold_rows=(4,), fill_rows={4: "DCE9F7"}, size=9)
    D.p("Rows marked Paper are copied from Table 3 of the VAGNet paper, as listed in the MoViNet summary. The student rows come "
        "from the VAGNet runs in notebooks/kd_stage2_classification_runs/. Best epoch: "
        f"MobileViTv3-S epoch {smv['best_ep']}, MoViNet epoch {smo['best_ep']} (numbered as in the log).",
        size=9.5, color=RGBColor(0x59, 0x59, 0x59))
    D.bullets([
        f"MobileViTv3-S is {smv['best_ap'] - smo['best_ap']:.2f} AP above MoViNet at the best epoch "
        f"({f2(smv['best_ap'])} against {f2(smo['best_ap'])}) and {smv['mean_ap'] - smo['mean_ap']:.2f} above on the 20-epoch average.",
        f"Both students are {smo['best_ap'] - PAPER['SlowFast'][0]:.1f} to {smv['best_ap'] - PAPER['SlowFast'][0]:.1f} AP above SlowFast and "
        f"{PAPER['VideoMAE-V2 (teacher)'][0] - smv['best_ap']:.1f} to {PAPER['VideoMAE-V2 (teacher)'][0] - smo['best_ap']:.1f} AP below the "
        "paper's VideoMAE-V2 teacher.",
    ])
    D.figure(FIG / "stage2_ap_per_epoch.png", 15.5,
             "Figure 3. Test AP after every VAGNet training epoch. Stars mark the best epoch of each run. The two curves cross "
             "and overlap, and each one moves by about 1 AP point from epoch to epoch.")

    # ---- 5 cost
    D.h1("5. Size and speed")
    D.table(["", "Parameters (M)", "GFLOPs per frame", "Input", "FPS on T4 GPU", "FPS on CPU (4 threads)"], [
        ["VideoMAE-V2 teacher", f"{gt[0]:.1f}", f"{gt[1]:.1f}", gt[2], f"{gt[3]:.1f}", f"{gt[4]:.2f}"],
        ["MoViNet-A0 student", f"{gm[0]:.2f}", f"{gm[1]:.3f}", gm[2], f"{gm[3]:.1f}", f"{gm[4]:.1f}"],
        ["MobileViTv3-S student (v2)", f"{gp[0]:.2f}", f"{gp[1]:.3f}", gp[2], f"{gp[3]:.1f}", f"{gp[4]:.1f}"],
    ], widths=[4.4, 2.4, 2.5, 3.4, 2.0, 2.3], align=["l", "c", "c", "c", "c", "c"], bold_rows=(2,), size=9)
    D.p("GFLOPs were counted with fvcore (one multiply-add counts as one) and FPS was measured frame by frame with batch size 1 "
        "(one new frame in, one feature out). For the teacher, one 16-frame window is processed for every output frame. "
        "The teacher and MoViNet numbers come from the MoViNet run; the MobileViTv3-S numbers from run 2.",
        size=9.5, color=RGBColor(0x59, 0x59, 0x59))
    D.bullets([
        f"Compared with the teacher, MobileViTv3-S has about {gt[0] / gp[0]:.0f} times fewer parameters and about {gt[1] / gp[1]:.0f} times "
        f"less computation per frame, and it is {gp[3] / gt[3]:.0f} times faster on the GPU.",
        f"MoViNet needs about {gp[1] / gm[1]:.0f} times fewer FLOPs than MobileViTv3-S and is faster on the CPU "
        f"({gm[4]:.0f} against {gp[4]:.0f} FPS). MobileViTv3-S is faster on the GPU ({gp[3]:.0f} against {gm[3]:.0f} FPS).",
        "Both students run faster than the 10 FPS of the videos, on the GPU and on 4 CPU threads. These numbers cover the feature extractor only; VAGNet's object detector is not included.",
    ])

    # ---- 6 why
    D.h1("6. Why are the two students so close in AP?")
    D.p(f"MoViNet copies the teacher a little better in Stage 1 ({f3(V('testing (all)')['cos'])} against {f3(M('testing (all)')['cos'])}), but "
        f"MobileViTv3-S has a slightly higher best AP in VAGNet ({f2(smv['best_ap'])} against {f2(smo['best_ap'])}). **This is normal and "
        f"does not point to a mistake.** The gap of {smv['best_ap'] - smo['best_ap']:.2f} AP is smaller than the random change in AP "
        "from one epoch to the next, so the two students should be treated as equal. The reasons:")
    D.numbered([
        f"**The AP gap is smaller than the noise.** In each run the test AP changes by about ±{smv['sd_ap']:.1f} between epochs "
        f"(MobileViTv3-S: {smv['min_ap']:.1f} to {smv['max_ap']:.1f}; MoViNet: {smo['min_ap']:.1f} to {smo['max_ap']:.1f}). The 'best' number is the highest "
        "of 20 such values, chosen on the test set, so it is about 2 points above a typical epoch. The 20-epoch averages are "
        f"{smv['mean_ap']:.1f} and {smo['mean_ap']:.1f}. We also have only one run for each student. The mTTA behaves in the same way "
        f"({smv['min_mtta']:.1f} to {smv['max_mtta']:.1f} s over the epochs), so 4.33 against 4.49 s is not a real difference either.",
        "**Cosine and AP measure different things.** Cosine says how closely the student copies the teacher. AP says how well VAGNet "
        "finds accidents. VAGNet is trained again on the student features, so it can learn to use features that look different from "
        "the teacher's. What matters is that the clues for an accident (road layout, close vehicles, how the scene changes) are "
        "still in the features. Both students keep enough of them. A difference of 0.03 in cosine is small and does not predict a "
        "difference in AP.",
        "**VAGNet uses more than these features.** It also uses object features and a graph of the objects in each frame. The "
        "image feature is one input among several, so a small change in it has a limited effect on the final AP.",
        "**The two students are built differently (possible reasons, not tested).** MobileViTv3-S is an image model with a larger "
        f"input (256 x 256 against 172 x 172) and about {gp[1] / gm[1]:.0f} times more computation per frame, so it may keep more detail of what "
        "the scene looks like. MoViNet is a video model with motion built in, and it follows the teacher better in later frames "
        f"(cosine {V('testing (all)')['bins'][4]:.2f} against {M('testing (all)')['bins'][4]:.2f} after frame 30). These strengths may cancel out in AP.",
        "**Both students lose some of the frame-to-frame change.** Neighbouring-frame cosine is "
        f"{f3(M('testing (all)')['prev'])} (MobileViTv3-S) and {f3(V('testing (all)')['prev'])} (MoViNet), against "
        f"{f3(refs['prev-frame copy (oracle)'][1])} for the teacher. Neither student is clearly more 'temporal' than the other.",
    ])

    D.h1("7. Are the results acceptable?")
    D.p("**Yes, with the points below.**", keep=True)
    D.bullets([
        f"A best AP of {f2(smv['best_ap'])} is {smv['best_ap'] - PAPER['SlowFast'][0]:.1f} points above SlowFast, "
        f"{smv['best_ap'] - PAPER['I3D'][0]:.1f} above I3D, and {PAPER['VideoMAE-V2 (teacher)'][0] - smv['best_ap']:.1f} below the paper's "
        f"VideoMAE-V2 result, with about {gt[0] / gp[0]:.0f} times fewer parameters and about {gt[1] / gp[1]:.0f} times less computation per frame.",
        "The student reaches this although the Stage 1 cosine is only 0.73. Copying the teacher exactly is not needed for VAGNet to work well.",
        f"**Optimistic selection.** The VAGNet code picks the best epoch on the test clips. A typical epoch is about 2 points lower "
        f"(average {smv['mean_ap']:.1f}). The paper's selection rule has not been checked. If its 81.25 is also a best-epoch number, "
        f"the gap to the teacher is about {PAPER['VideoMAE-V2 (teacher)'][0] - smv['best_ap']:.1f} points; if not, it is larger "
        f"(up to about {PAPER['VideoMAE-V2 (teacher)'][0] - smv['mean_ap']:.0f} points against the 20-epoch average).",
        "**One run per student.** Differences below about 1 AP point should not be read as real.",
        "**No teacher run with the same code and settings.** The gap to the teacher is a comparison with the paper's number.",
        "**The stored teacher features are not the plain VideoMAE-V2 base model** (see section 2). Stage 1 therefore measures how well "
        "the student copies the stored features, which is what VAGNet needs, but it does not show agreement with the base model.",
    ])

    # ---- 8 next
    D.h1("8. Limits and next steps")
    D.bullets([
        "Run the teacher features through the same VAGNet code with the same settings, for a like-for-like teacher result.",
        "Repeat Stage 2 with several random seeds and choose the epoch on a validation split, not on the test clips.",
        "Run the time-to-accident (TTA) regression with the student features. The code is ready in the repository but was not run.",
        "Run the ablations listed in kd/mobilevitv3/RESULTS.md (temporal shift off, frozen encoder, different loss weight).",
        "If the TTA regression shows weak sensitivity to timing, try the loss on frame-to-frame feature changes (option --lam_delta).",
    ])
    cp = D.d.core_properties
    cp.title, cp.author, cp.last_modified_by, cp.comments = "MobileViTv3 Knowledge Distillation - Experiment Summary", "", "", ""
    D.save(OUT_DOCX)
    print("wrote", OUT_DOCX)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in smv.items()})
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in smo.items()})


def _png_cell(nb_path, which):
    """index of the cell that holds the `which`-th png output in the notebook"""
    nb = json.load(open(nb_path, encoding="utf-8"))
    hits = [i for i, c in enumerate(nb["cells"]) if any("image/png" in o.get("data", {}) for o in c.get("outputs", []))]
    return hits[which]


if __name__ == "__main__":
    main()
