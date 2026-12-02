"""Renderizadores Word (formato Ingeniare), PDF y Excel a partir de la lista de bloques."""
from pathlib import Path
from xml.sax.saxutils import escape

COLS_MAX = 60


def _split_cap(cap):
    label, _, rest = cap.partition(". ")
    return label + ". ", rest


def to_docx(blocks, path: Path):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)  # papel Carta
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
    n = d.styles["Normal"]
    n.font.name, n.font.size = "Calibri", Pt(12)
    n.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    n.paragraph_format.space_after, n.paragraph_format.line_spacing = Pt(6), 1.0

    def para(text="", size=12, bold=False, italic=False, center=False, color=None, just=False):
        p = d.add_paragraph()
        r = p.add_run(text)
        r.font.size, r.bold, r.italic = Pt(size), bold, italic
        if color:
            r.font.color.rgb = RGBColor(*color)
        p.alignment = AL.CENTER if center else (AL.JUSTIFY if just else AL.LEFT)
        return p

    def note(text):
        p = d.add_paragraph()
        p.alignment = AL.JUSTIFY
        for part in text.replace("Implicación:", "|Implicación:").replace("Limitación:", "|Limitación:").split("|"):
            head, _, body = part.partition(":")
            r1 = p.add_run(head + ":")
            r1.bold = True
            r1.font.size = Pt(10)
            r2 = p.add_run(body + " ")
            r2.font.size = Pt(10)

    for b in blocks:
        t = b["t"]
        if t == "title":
            para(b["es"], 16, bold=True, center=True)
            para(b["en"], 14, bold=True, italic=True, center=True)
            para("[Autores, filiaciones y correo de correspondencia: completar según la plantilla de Ingeniare]", 10, italic=True, center=True)
        elif t == "banner":
            para(b["x"], 11, bold=True, center=True, color=(0xB4, 0x23, 0x18))
        elif t == "h1":
            para(b["x"].upper(), 16, bold=True, center=True)
        elif t == "h2":
            para(b["x"], 14, bold=True, center=True)
        elif t == "p":
            para(b["x"], 12, just=True)
        elif t == "table":
            lab, rest = _split_cap(b["cap"])
            p = d.add_paragraph()
            p.alignment = AL.CENTER
            p.add_run(lab).bold = True
            p.add_run(rest)
            tb = d.add_table(rows=1, cols=len(b["cols"]))
            tb.style = "Table Grid"
            tb.alignment = 1
            for i, c in enumerate(b["cols"]):
                r = tb.rows[0].cells[i].paragraphs[0].add_run(c)
                r.bold, r.font.size = True, Pt(9)
            for row in b["rows"]:
                cells = tb.add_row().cells
                for i, v in enumerate(row):
                    cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(9)
            para(b["src"].replace("Fuente:", "Fuente:", 1), 10, center=True)
            if b.get("note"):
                note(b["note"])
        elif t == "fig":
            para(b["src"], 10, center=True)  # Ingeniare: la 'Fuente' va en el encabezado de la figura (10 pt, centrada)
            d.add_picture(b["path"], width=Inches(6.3))
            d.paragraphs[-1].alignment = AL.CENTER
            lab, rest = _split_cap(b["cap"])
            p = d.add_paragraph()
            p.alignment = AL.CENTER
            p.add_run(lab).bold = True
            p.add_run(rest)
            if b.get("note"):
                note(b["note"])
    d.save(path)


def _pdf_font():
    try:
        import matplotlib
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont

        base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        pdfmetrics.registerFont(TTFont("DV", str(base / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DV-B", str(base / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV", boldItalic="DV-B")
        return "DV", "DV-B"
    except Exception:
        return "Helvetica", "Helvetica-Bold"


def to_pdf(blocks, path: Path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    f, fb = _pdf_font()
    st = {k: ParagraphStyle(k, fontName=fb if bold else f, fontSize=size, leading=size * 1.25, alignment=al, textColor=col, spaceAfter=6)
          for k, size, bold, al, col in [("title", 16, True, 1, colors.black), ("en", 13, True, 1, colors.black), ("h1", 15, True, 1, colors.black),
                                         ("h2", 13, True, 1, colors.black), ("p", 10.5, False, 4, colors.black), ("cap", 10.5, False, 1, colors.black),
                                         ("src", 8.5, False, 1, colors.black), ("note", 8.5, False, 4, colors.black), ("cell", 7.5, False, 0, colors.black),
                                         ("head", 7.5, True, 0, colors.black), ("banner", 10, True, 1, colors.HexColor("#B42318"))]}
    story = []

    def cap(text):
        lab, rest = _split_cap(text)
        return Paragraph(f"<b>{escape(lab)}</b>{escape(rest)}", st["cap"])

    def note(text):
        t = escape(text).replace("Hallazgo:", "<b>Hallazgo:</b>").replace("Implicación:", "<b>Implicación:</b>").replace("Limitación:", "<b>Limitación:</b>")
        return Paragraph(t, st["note"])

    for b in blocks:
        t = b["t"]
        if t == "title":
            story += [Paragraph(escape(b["es"]), st["title"]), Paragraph(escape(b["en"]), st["en"]), Spacer(1, 6)]
        elif t == "banner":
            story.append(Paragraph(escape(b["x"]), st["banner"]))
        elif t in ("h1", "h2"):
            story.append(Paragraph(escape(b["x"].upper() if t == "h1" else b["x"]), st[t]))
        elif t == "p":
            story.append(Paragraph(escape(b["x"]), st["p"]))
        elif t == "table":
            w = 6.5 * inch / len(b["cols"])
            data = [[Paragraph(escape(c), st["head"]) for c in b["cols"]]] + [[Paragraph(escape(str(v)), st["cell"]) for v in r] for r in b["rows"]]
            tb = Table(data, colWidths=[w] * len(b["cols"]), repeatRows=1)
            tb.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEEEEE")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [cap(b["cap"]), tb, Paragraph(escape(b["src"]), st["src"])]
            if b.get("note"):
                story.append(note(b["note"]))
            story.append(Spacer(1, 8))
        elif t == "fig":
            w0, h0 = ImageReader(b["path"]).getSize()
            w = 6.3 * inch
            blk = [Paragraph(escape(b["src"]), st["src"]), Image(b["path"], width=w, height=w * h0 / w0), cap(b["cap"])]  # 'Fuente' arriba, leyenda abajo
            if b.get("note"):
                blk.append(note(b["note"]))
            story += [KeepTogether(blk), Spacer(1, 8)]
    SimpleDocTemplate(str(path), pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=inch, bottomMargin=inch).build(story)


def to_xlsx(blocks, path: Path, meta: dict):
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Resumen"
    ws.append(["Informe AP-03"])
    ws["A1"].font = Font(bold=True, size=14)
    for k, v in meta.items():
        ws.append([k, str(v)])
    ws.append([])
    ws.append(["Hoja", "Contenido"])
    ws.cell(ws.max_row, 1).font = ws.cell(ws.max_row, 2).font = Font(bold=True)
    for b in blocks:
        if b["t"] != "table":
            continue
        ws.append([b["sheet"], b["cap"]])
        s = wb.create_sheet(b["sheet"])
        s.append([b["cap"]])
        s["A1"].font = Font(bold=True)
        s.append(b["cols"])
        for c in s[2]:
            c.font = Font(bold=True)
        for r in b["rows"]:
            s.append([str(v) for v in r])
        s.append([])
        s.append([b["src"]])
        if b.get("note"):
            s.append([b["note"]])
        for col in s.columns:
            s.column_dimensions[col[0].column_letter].width = min(COLS_MAX, max(10, max(len(str(c.value or "")) for c in col[1:-2] or col) + 2))
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 34, 90
    wb.save(path)
