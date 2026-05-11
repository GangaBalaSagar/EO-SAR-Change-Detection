import markdown
import re
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm, inch
from reportlab.lib import colors
from reportlab.platypus import (
    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak,
    KeepTogether, Preformatted
)


def parse_markdown_to_elements(md_text):
    """Parse markdown content into reportlab elements with proper formatting."""
    
    styles = getSampleStyleSheet()
    
    # Define custom styles
    heading1_style = ParagraphStyle(
        'CustomHeading1',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=colors.HexColor('#1a1a1a'),
        spaceAfter=12,
        spaceBefore=12,
        borderPadding=10,
    )
    
    heading2_style = ParagraphStyle(
        'CustomHeading2',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#333333'),
        spaceAfter=8,
        spaceBefore=10,
    )
    
    heading3_style = ParagraphStyle(
        'CustomHeading3',
        parent=styles['Heading3'],
        fontSize=12,
        textColor=colors.HexColor('#555555'),
        spaceAfter=6,
        spaceBefore=8,
    )
    
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontSize=11,
        leading=14,
        spaceAfter=8,
        alignment=0,
    )
    
    bullet_style = ParagraphStyle(
        'CustomBullet',
        parent=styles['BodyText'],
        fontSize=11,
        leading=13,
        leftIndent=20,
        spaceAfter=6,
    )
    
    code_style = ParagraphStyle(
        'Code',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=9,
        textColor=colors.HexColor('#333333'),
        backColor=colors.HexColor('#f5f5f5'),
        leftIndent=10,
        rightIndent=10,
        spaceAfter=8,
    )
    
    elements = []
    lines = md_text.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        
        # Skip empty lines
        if not stripped:
            elements.append(Spacer(1, 6))
            i += 1
            continue
        
        # Heading 1
        if stripped.startswith('# '):
            elements.append(Paragraph(stripped[2:], heading1_style))
            i += 1
            continue
        
        # Heading 2
        if stripped.startswith('## '):
            elements.append(Paragraph(stripped[3:], heading2_style))
            i += 1
            continue
        
        # Heading 3
        if stripped.startswith('### '):
            elements.append(Paragraph(stripped[4:], heading3_style))
            i += 1
            continue
        
        # Table detection
        if '|' in stripped:
            table_lines = [stripped]
            i += 1
            # Collect table rows
            while i < len(lines) and '|' in lines[i]:
                table_lines.append(lines[i].strip())
                i += 1
            
            # Parse table
            if len(table_lines) >= 3:
                rows = []
                for j, table_line in enumerate(table_lines):
                    if j == 1 and '---' in table_line:  # Skip separator
                        continue
                    cells = [cell.strip() for cell in table_line.split('|')]
                    # Remove empty cells from start and end
                    cells = [c for c in cells if c and not re.match(r'^-+$', c)]
                    if cells:
                        rows.append(cells)
                
                if rows and len(rows[0]) > 0:
                    col_width = (7 * inch) / max(len(row) for row in rows)
                    table = Table(rows, colWidths=[col_width] * len(rows[0]))
                    table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4472C4')),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('FONTSIZE', (0, 0), (-1, 0), 10),
                        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                        ('TOPPADDING', (0, 0), (-1, 0), 10),
                        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                        ('GRID', (0, 0), (-1, -1), 1, colors.black),
                        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                        ('FONTSIZE', (0, 1), (-1, -1), 9),
                        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')]),
                        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                        ('PADDINGLEFT', (0, 0), (-1, -1), 8),
                        ('PADDINGRIGHT', (0, 0), (-1, -1), 8),
                    ]))
                    elements.append(table)
                    elements.append(Spacer(1, 12))
            continue
        
        # Bullet point
        if stripped.startswith('- '):
            elements.append(Paragraph('• ' + stripped[2:], bullet_style))
            i += 1
            continue
        
        # Bold text (convert **text** to <b>text</b>)
        line_formatted = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', stripped)
        # Italic text (convert *text* to <i>text</i>)
        line_formatted = re.sub(r'\*(.+?)\*', r'<i>\1</i>', line_formatted)
        
        # Regular paragraph
        elements.append(Paragraph(line_formatted, body_style))
        i += 1
    
    return elements


def main():
    """Generate PDF from markdown report."""
    try:
        with open('report.md', 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        elements = parse_markdown_to_elements(md_content)
        
        doc = SimpleDocTemplate(
            'report.pdf',
            pagesize=A4,
            rightMargin=15*mm,
            leftMargin=15*mm,
            topMargin=15*mm,
            bottomMargin=15*mm
        )
        
        doc.build(elements)
        print('Report converted to PDF successfully.')
    
    except Exception as e:
        print(f'Error converting report to PDF: {e}')


if __name__ == '__main__':
    main()
