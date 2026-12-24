"""Technical_Documentation.md -> .docx and .pdf (needs Microsoft Word for the PDF)."""
import os, re, sys
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.shared import Inches, Pt, RGBColor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/../thesis')
from build_thesis import finish, shade

doc = docx.Document(); n = doc.styles['Normal']; n.font.name = 'Times New Roman'; n.font.size = Pt(11)
n.paragraph_format.space_after = Pt(6)
for i, size in ((1, 14), (2, 12)):
    h = doc.styles[f'Heading {i}']; h.font.size = Pt(size); h.font.color.rgb = RGBColor(0, 0, 0)
    h.element.rPr.rFonts.attrib.clear(); h.font.name = 'Times New Roman'
for s in doc.sections:
    s.page_width, s.page_height, s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = map(Inches, (8.5, 11, 1, 1, 1, 1))


def runs(p, text, **kw):
    for part in re.split(r'(`[^`]+`)', text):
        r = p.add_run(part.strip('`')); r.bold = kw.get('bold'); r.font.size = kw.get('size')
        if part.startswith('`'):
            r.font.name = 'Consolas'; r.font.size = Pt(9.5)
        if 'color' in kw:
            r.font.color.rgb = kw['color']


lines = open(f'{HERE}/Technical_Documentation.md', encoding='utf8').read().split('\n'); i = 0
while i < len(lines):
    l = lines[i]
    if l.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            c = [x.strip() for x in lines[i].strip('|').split('|')]; i += 1
            if not all(set(x) <= set('- ') for x in c):
                rows.append(c)
        t = doc.add_table(len(rows), len(rows[0])); t.style = 'Table Grid'
        for a, row in enumerate(rows):
            for b, text in enumerate(row):
                c = t.cell(a, b); c.paragraphs[0].paragraph_format.space_after = Pt(2)
                c.paragraphs[0].paragraph_format.keep_with_next = a < len(rows) - 1      # do not split a table
                runs(c.paragraphs[0], text, bold=a == 0, size=Pt(10), **({'color': RGBColor(255, 255, 255)} if a == 0 else {}))
                if a == 0 or a % 2 == 0:
                    shade(c, '1F3864' if a == 0 else 'DCE6F1')
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
        continue
    if l.startswith('# '):
        p = doc.add_paragraph(); p.alignment = AL.CENTER; runs(p, 'Exoplanet Transit Detection: ' + l[2:], bold=True, size=Pt(17))
    elif l.startswith('## '):
        doc.add_heading(l[3:], 1)
    elif l.startswith('### '):
        doc.add_heading(l[4:], 2)
    elif l.startswith('- '):
        runs(doc.add_paragraph(style='List Bullet'), l[2:])
    elif l.strip():
        runs(doc.add_paragraph(), l)
    i += 1
doc.core_properties.title = 'Technical Documentation'; doc.core_properties.author = 'Kaniz Fatema and Fahim Ferdous'
out = os.path.abspath(f'{HERE}/Technical_Documentation.docx'); doc.save(out); finish(out)
