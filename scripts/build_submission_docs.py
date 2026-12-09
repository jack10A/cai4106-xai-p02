"""Export the existing Markdown report and memo; never creates slides.

Dependencies: reportlab, markdown, pypdf. Run from any working directory.
"""
from html import escape
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import markdown
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FONT = Path('C:/Windows/Fonts')
if (FONT / 'arial.ttf').exists():
    for name, file in [('Body', 'arial.ttf'), ('BodyBold', 'arialbd.ttf'), ('BodyItalic', 'ariali.ttf'), ('BodyBoldItalic', 'arialbi.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(FONT / file)))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='BodyBold', italic='BodyItalic', boldItalic='BodyBoldItalic')
else:
    raise RuntimeError('Arial font files unavailable. Configure a Unicode font family before exporting.')

WIDTH = A4[0] - 88
STYLES = {
    'p': ParagraphStyle('body', fontName='Body', fontSize=9.6, leading=12.4, spaceAfter=7, alignment=TA_LEFT),
    'h1': ParagraphStyle('title', fontName='BodyBold', fontSize=17, leading=20, spaceAfter=12),
    'h2': ParagraphStyle('heading', fontName='BodyBold', fontSize=12.5, leading=16, spaceBefore=5, spaceAfter=8, keepWithNext=True),
    'h3': ParagraphStyle('subheading', fontName='BodyBold', fontSize=10.5, leading=13, spaceBefore=4, spaceAfter=6, keepWithNext=True),
    'cell': ParagraphStyle('cell', fontName='Body', fontSize=8.2, leading=10.4),
    'caption': ParagraphStyle('caption', fontName='BodyItalic', fontSize=8.5, leading=10.6, spaceAfter=8),
}


def inline(element):
    result = escape(element.text or '')
    for child in element:
        content = inline(child)
        if child.tag in ('strong', 'b'):
            result += '<b>' + content + '</b>'
        elif child.tag in ('em', 'i'):
            result += '<i>' + content + '</i>'
        elif child.tag == 'code':
            result += content  # Unicode body font also wraps long evidence paths.
        elif child.tag == 'a' and child.get('href', '').startswith('https://'):
            result += '<link href="' + escape(child.get('href'), quote=True) + '" color="#174e76">' + content + '</link>'
        elif child.tag == 'br':
            result += '<br/>'
        else:
            result += content
        result += escape(child.tail or '')
    return result


def blocks(section):
    tree = ET.fromstring('<root>' + markdown.markdown(section, extensions=['tables']) + '</root>')
    out = []
    for node in tree:
        if node.tag == 'p' and node.find('img') is not None:
            path = ROOT / node.find('img').get('src')
            picture = Image(str(path))
            ratio = min(WIDTH / picture.imageWidth, 155 / picture.imageHeight)
            picture.drawWidth = picture.imageWidth * ratio
            picture.drawHeight = picture.imageHeight * ratio
            out.extend([picture, Spacer(1, 5)])
        elif node.tag == 'table':
            rows = [[Paragraph(inline(cell), STYLES['cell']) for cell in row] for row in node.findall('.//tr')]
            count = len(rows[0])
            proportions = {3: [0.30, 0.46, 0.24], 4: [0.49, 0.17, 0.17, 0.17], 6: [0.27, 0.12, 0.10, 0.10, 0.26, 0.15]}.get(count)
            table = Table(rows, colWidths=[WIDTH * x for x in proportions] if proportions else None, repeatRows=1)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eaf0f5')),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('LINEBELOW', (0, 0), (-1, 0), 0.6, colors.HexColor('#8193a0')),
                ('LINEBELOW', (0, 1), (-1, -1), 0.25, colors.HexColor('#d5dde3')),
                ('LEFTPADDING', (0, 0), (-1, -1), 5), ('RIGHTPADDING', (0, 0), (-1, -1), 5),
                ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ]))
            out.extend([table, Spacer(1, 9)])
        elif node.tag in ('p', 'h1', 'h2', 'h3'):
            is_caption = node.tag == 'p' and (
                ''.join(node.itertext()).startswith('Figure ')
                or (
                    len(node) == 1
                    and node[0].tag == 'em'
                    and not (node.text or '').strip()
                    and not (node[0].tail or '').strip()
                )
            )
            out.append(Paragraph(inline(node), STYLES['caption' if is_caption else node.tag]))
        else:
            raise ValueError(f'Unsupported block: {node.tag}')
    return out


def export(name, expected_pages):
    source = (ROOT / (name + '.md')).read_text(encoding='utf-8')
    sections = source.split('<!-- PAGEBREAK -->')
    story = []
    for i, section in enumerate(sections):
        if i:
            story.append(PageBreak())
        story.extend(blocks(section))
    destination = ROOT / (name + '.pdf')
    doc = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=38, bottomMargin=38,
                            title='P02 technical report' if name == 'REPORT' else 'P02 stakeholder recommendation',
                            author='CAI4106 P02 team, AAST University')

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont('Body', 8)
        canvas.setFillColor(colors.HexColor('#596b78'))
        canvas.drawString(44, 22, 'CAI4106 | P02 | 5 December 2026')
        canvas.drawRightString(A4[0] - 44, 22, str(document.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    reader = PdfReader(destination)
    if len(reader.pages) != expected_pages:
        raise RuntimeError(f'{name}: expected {expected_pages} pages, got {len(reader.pages)}; adjust layout before delivery')
    if any(not page.extract_text().strip() for page in reader.pages):
        raise RuntimeError('Blank page detected')
    print(f'{destination.name}: {len(reader.pages)} pages; {sum(len(p.extract_text().split()) for p in reader.pages)} words')


if __name__ == '__main__':
    export('REPORT', 6)
    export('MEMO', 1)
