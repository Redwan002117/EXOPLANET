"""Build the thesis in the format of supervisor_format_reference.pdf.

    python docs/thesis/make_figures.py     # figures from the saved results
    python docs/thesis/build_thesis.py     # Thesis_Report.docx + Thesis_Report.pdf

The text is in thesis.md. Every number in it comes from the prediction files in
THESIS_CV (default results/cv_full), so new results only need a rebuild. The cover and
signature pages are kept from the approved Word file.
"""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, 'src')
import docx
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from results_text import tables_and_text

HERE = 'docs/thesis'
TEMPLATE = 'archive/old_documents/thesisreport_final.docx'
CV = os.environ.get('THESIS_CV', 'results/cv_full')
NAVY, STRIPE = '1F3864', 'DCE6F1'


# ── small Word helpers ──────────────────────────────────────────────────────
def field(par, code, text='1'):
    for kind, val in (('begin', None), (None, code), ('separate', None), ('text', text), ('end', None)):
        r = par.add_run()
        if kind == 'text':
            r.text = val
        elif kind is None:
            e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = val; r._r.append(e)
        else:
            e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), kind); r._r.append(e)


def style(doc, name, size, bold=False, align=None, line=1.0, before=0, after=0, base='Normal', left=0, first=0, keep=False, outline=None):
    names = [s.name for s in doc.styles]
    st = doc.styles[name] if name in names else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH, builtin=name.startswith('toc'))
    if base and name != base and base in names:
        st.base_style = doc.styles[base]
    st.font.name, st.font.size, st.font.bold, st.font.italic = 'Times New Roman', Pt(size), bold, False
    st.font.color.rgb = RGBColor(0, 0, 0)
    rf = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ('ascii', 'hAnsi', 'cs', 'eastAsia'):
        rf.set(qn('w:' + a), 'Times New Roman')
    f = st.paragraph_format
    f.alignment, f.line_spacing, f.space_before, f.space_after = align, line, Pt(before), Pt(after)
    f.left_indent, f.first_line_indent, f.keep_with_next, f.widow_control = Inches(left), Inches(first), keep, True
    if outline is not None:
        p = st.element.get_or_add_pPr(); [p.remove(o) for o in p.findall(qn('w:outlineLvl'))]
        o = OxmlElement('w:outlineLvl'); o.set(qn('w:val'), str(outline)); p.append(o)
    return st


def runs(par, text):
    for part in re.split(r'(\*\*.+?\*\*|\*[^*]+?\*)', text):
        if part.startswith('**'):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith('*') and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        elif part:
            par.add_run(part)
    return par


def shade(cell, colour):
    s = OxmlElement('w:shd'); s.set(qn('w:val'), 'clear'); s.set(qn('w:color'), 'auto'); s.set(qn('w:fill'), colour)
    cell._tc.get_or_add_tcPr().append(s)


def table(doc, rows, widths, header=True):
    n = len(rows[0]); widths = widths or [6.0 / n] * n; k = 6.0 / sum(widths)
    t = doc.add_table(len(rows), n); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    pr = t._tbl.tblPr; b = OxmlElement('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        e = OxmlElement('w:' + side)
        for a, v in (('val', 'single'), ('sz', '4'), ('space', '0'), ('color', 'A6A6A6')):
            e.set(qn('w:' + a), v)
        b.append(e)
    pr.append(b)
    for i, row in enumerate(rows):
        tr = t.rows[i]._tr.get_or_add_trPr(); tr.append(OxmlElement('w:cantSplit'))
        if header and i == 0:
            tr.append(OxmlElement('w:tblHeader'))
        for j, text in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j] * k); p = c.paragraphs[0]; p.style = doc.styles['Table Text']
            runs(p, text)
            if header and i == 0:
                shade(c, NAVY)
                for r in p.runs:
                    r.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)
            elif i % 2 == 0:
                shade(c, STRIPE)
            if not header and j == 0:
                for r in p.runs:
                    r.bold = True
            if i < min(3, len(rows)) - 1 or (len(rows) <= 9 and i < len(rows) - 1):
                p.paragraph_format.keep_with_next = True
    doc.add_paragraph(style='Table Space')


# ── front matter kept from the approved file ────────────────────────────────
def set_text(par, text):
    par.runs[0].text = text
    for r in par.runs[1:]:
        r.text = ''


def fix_front(doc):
    """Keep pages 1 to 5, correct their mistakes, drop everything after them."""
    body = doc.element.body
    for e in list(body)[86:]:
        if e.tag != qn('w:sectPr'):
            body.remove(e)
    # the cover title is a floating shape: a plain paragraph of its height keeps the names below it
    cover = doc.paragraphs[0]; cover.style = doc.styles['Cover Spacer']
    for p in doc.paragraphs:
        t = p.text.strip()
        if t == 'Spring 2025':
            set_text(p, 'Spring 2026')
        elif t.startswith('I am pleased to submit my thesis'):
            title = '"Exoplanet Transit Detection Using Traditional ML and 1D Convolutional Deep Networks"'
            set_text(p, f'We are pleased to submit our thesis report titled {title} as partial fulfillment of the requirements for the '
                     'Bachelor of Computer Science and Engineering degree. This work explores machine learning and deep learning techniques '
                     'for detecting exoplanets in light curve data provided by NASA. The project implements a complete pipeline: data '
                     'acquisition, preprocessing, a baseline XGBoost model with SHAP explanations, a 1D CNN with Grad-CAM visualizations, '
                     'a Bidirectional LSTM with attention, an evaluation on unseen stars, and an interactive HTML prototype for exploring the results.')
            for r in p.runs:
                r.bold = False
        elif t.startswith('I express my gratitude to my supervisor'):
            set_text(p, 'We express our gratitude to our supervisor and the department for their guidance.')
        elif t.startswith('I hereby declare that this thesis is my own'):
            set_text(p, t.replace('I hereby declare that this thesis is my own', 'We hereby declare that this thesis is our own'))
        elif t == 'Supervisor and Supervisor Designation':
            set_text(p, 'Lecturer and Supervisor')


def footer(section, numbered, start=None):
    section.footer.is_linked_to_previous = False
    section.different_first_page_header_footer = False
    f = section.footer
    for e in list(f._element):
        f._element.remove(e)
    p = f.add_paragraph(); p.alignment = AL.CENTER; p.paragraph_format.first_line_indent = Inches(0)
    if numbered:
        field(p, 'PAGE')
        for r in p.runs:
            r.font.name, r.font.size = 'Times New Roman', Pt(12)
    for e in section._sectPr.findall(qn('w:pgNumType')):
        section._sectPr.remove(e)
    if start:
        e = OxmlElement('w:pgNumType'); e.set(qn('w:fmt'), 'decimal'); e.set(qn('w:start'), str(start)); section._sectPr.append(e)


def contents_page(doc, title, code):
    doc.add_paragraph(title, style='Front Heading')
    field(doc.add_paragraph(), code, 'Right-click and choose Update Field')


# ── body ────────────────────────────────────────────────────────────────────
def blocks(text):
    """thesis.md -> (kind, payload) items."""
    lines, i = text.split('\n'), 0
    while i < len(lines):
        l = lines[i]
        if l.startswith('Table ') and i + 1 < len(lines) and re.match(r'widths:|\||noheader', lines[i + 1]):
            cap, widths, header, rows = l, None, True, []; i += 1
            while i < len(lines) and lines[i].strip():
                if lines[i].startswith('widths:'):
                    widths = [float(x) for x in lines[i][7:].split()]
                elif lines[i].startswith('noheader'):
                    header = False
                else:
                    rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')])
                i += 1
            yield 'table', (cap, widths, header, rows)
        elif l.strip():
            yield 'line', l.strip()
        i += 1


def build():
    values, special = tables_and_text(CV)
    text = open(f'{HERE}/thesis.md', encoding='utf8').read()
    for k, v in special.items():
        text = text.replace(f'%{k}%', v)
    for _ in range(2):                                      # snippets may contain values
        text = re.sub(r'\{([A-Za-z_][\w.]*)\}', lambda m: str(values[m[1]]), text)
    left = re.findall(r'%[A-Z_]+%|VERIFY|TODO|\bnan\b', text)
    assert not left, f'unfinished text: {left}'

    doc = docx.Document(TEMPLATE)
    J, C = AL.JUSTIFY, AL.CENTER
    base = [s.name for s in doc.styles if (s.name or '').lower() == 'normal'][0]
    style(doc, base, 12)
    style(doc, 'Cover Spacer', 9, False, AL.LEFT, 1.0, 0, 196, base)
    fix_front(doc)
    style(doc, 'Front Heading', 14, True, C, 1.0, 20, 22, base, keep=True, outline=0)
    style(doc, 'Heading 1', 14, True, C, 1.0, 6, 22, base, keep=True)
    style(doc, 'Heading 2', 13, True, AL.LEFT, 1.5, 14, 6, base, keep=True)
    style(doc, 'Heading 3', 12, True, AL.LEFT, 1.5, 10, 4, base, keep=True)
    style(doc, 'Thesis Body', 12, False, J, 2.0, 0, 8, base)
    style(doc, 'Thesis Abstract', 12, False, J, 2.0, 0, 0, base, first=.3)
    style(doc, 'Thesis List', 12, False, J, 1.5, 0, 6, base, left=.75, first=-.25)
    style(doc, 'Thesis Formula', 12, False, C, 1.5, 0, 8, base)
    style(doc, 'Thesis Reference', 12, False, J, 1.15, 0, 8, base, left=.5, first=-.5)
    style(doc, 'Table Text', 10.5, False, AL.LEFT, 1.0, 2.5, 2.5, base)
    style(doc, 'Table Space', 6, False, None, 1.0, 0, 6, base)
    style(doc, 'Table Caption', 12, False, C, 1.15, 10, 6, base, keep=True)
    style(doc, 'Figure', 12, False, C, 1.0, 6, 4, base, keep=True)
    style(doc, 'Figure Caption', 12, False, C, 1.15, 0, 14, base)
    for n, ind in ((1, .25), (2, .25), (3, .5)):
        st = style(doc, f'toc {n}', 11, n == 1, AL.LEFT, 1.0, 0, 2.5, base, left=ind)
        st.paragraph_format.tab_stops.add_tab_stop(Inches(6), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.SPACES)
    # heading styles of the template may carry list numbers: remove them
    for n in ('Heading 1', 'Heading 2', 'Heading 3'):
        ppr = doc.styles[n].element.get_or_add_pPr()
        for e in ppr.findall(qn('w:numPr')):
            ppr.remove(e)

    # Letter, Declaration and Certification must appear in the contents
    for p in doc.paragraphs:
        if p.text.strip() in ('Letter of Transmittal', 'Student’s Declaration', 'Supervisor’s Certification'):
            p.style = doc.styles['Front Heading']
            for r in p.runs:
                r.font.size = Pt(14)

    def new_page(kind=WD_SECTION.NEW_PAGE):
        s = doc.add_section(kind)
        s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Inches(1.25), Inches(1), Inches(1), Inches(1)
        return s

    chapters, numbered = False, 0
    for kind, data in blocks(text):
        if kind == 'table':
            cap, widths, header, rows = data
            doc.add_paragraph(cap, style='Table Caption'); table(doc, rows, widths, header); continue
        l = data
        if l.startswith('# '):
            title = l[2:]
            if title.startswith('Chapter 1'):
                new_page(); contents_page(doc, 'Table of Contents', r'TOC \o "1-3" \t "Front Heading,1" \h \z')
                new_page(); contents_page(doc, 'List of Figures', r'TOC \h \z \t "Figure Caption,2"')
                new_page(); contents_page(doc, 'List of Tables', r'TOC \h \z \t "Table Caption,2"')
                chapters = True; s = new_page(); footer(s, True, 1)
            else:
                if numbered:                 # the first one uses the page left by the signature section
                    new_page()
            numbered += 1
            doc.add_paragraph(title, style='Heading 1' if chapters else 'Front Heading')
        elif l.startswith('### '):
            doc.add_paragraph(l[4:], style='Heading 3')
        elif l.startswith('## '):
            doc.add_paragraph(l[3:], style='Heading 2')
        elif l.startswith('!['):
            cap, f, w = re.match(r'!\[(.*?)\]\((.*?)\)\{(.*?)\}', l).groups()
            p = doc.add_paragraph(style='Figure'); pic = p.add_run().add_picture(f'{HERE}/figures/{f}', width=Inches(float(w)))
            pic._inline.docPr.set('descr', cap)
            doc.add_paragraph(cap, style='Figure Caption')
        elif l.startswith('- '):
            runs(doc.add_paragraph(style='Thesis List'), '•\t' + re.sub(r'^([A-Z][^.:]{2,40}):', r'**\1:**', l[2:]))
        elif re.match(r'\d+\. ', l):
            runs(doc.add_paragraph(style='Thesis List'), re.sub(r'^(\d+\.) ([^:]{2,40}):', r'\1\t**\2:**', l))
        elif l.startswith('= '):
            doc.add_paragraph(l[2:], style='Thesis Formula')
        elif l.startswith('~'):
            runs(doc.add_paragraph(style='Thesis Reference'), l[1:])
        elif l.startswith('>'):
            runs(doc.add_paragraph(style='Thesis Abstract'), l[1:])
        else:
            runs(doc.add_paragraph(style='Thesis Body'), l)

    secs = doc.sections
    footer(secs[0], False); footer(secs[1], False)
    first_chapter = next(i for i, s in enumerate(secs) if s._sectPr.find(qn('w:pgNumType')) is not None and i > 2 and not s.footer.is_linked_to_previous)
    for i in range(2, len(secs)):
        footer(secs[i], True, 3 if i == 2 else 1 if i == first_chapter else None)
    doc.core_properties.title = 'Exoplanet Transit Detection Using Traditional ML and 1D Convolutional Deep Networks'
    doc.core_properties.author = 'Kaniz Fatema and Fahim Ferdous'
    out = os.path.abspath(f"{HERE}/{os.environ.get('THESIS_NAME', 'Thesis_Report')}.docx"); doc.save(out); print('saved', out)
    return out


def finish(path):
    """Word fills in the contents and page numbers, then exports the PDF."""
    import subprocess
    ps = f"""
$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
try {{
  $d = $w.Documents.Open('{path}'); $d.Repaginate()
  foreach ($t in $d.TablesOfContents) {{ $t.Update() }}
  $null = $d.Fields.Update(); $d.Repaginate(); foreach ($t in $d.TablesOfContents) {{ $t.UpdatePageNumbers() }}
  $d.Save(); $d.ExportAsFixedFormat('{path[:-5]}.pdf', 17, $false, 0, 0, 1, 1, 0, $true, $true, 1)
  'pages: ' + $d.ComputeStatistics(2) + '  words: ' + $d.ComputeStatistics(0)
}} finally {{ if ($d) {{ $d.Close(0) }}; $w.Quit() }}"""
    print(subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=110))
    d = docx.Document(path); d.core_properties.last_modified_by = d.core_properties.author; d.save(path)   # not the Windows user name


if __name__ == '__main__':
    p = build()
    if '--no-pdf' not in sys.argv:
        finish(p)
