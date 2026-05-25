"""Shared Markdown/HTML/PDF writers for ops reports."""

from __future__ import annotations

from html import escape
from pathlib import Path

__all__ = ["_html_from_markdown", "_write_minimal_pdf", "_write_pdf_report"]


def _html_from_markdown(md_text: str, title: str) -> str:
    body_lines: list[str] = []
    for line in md_text.splitlines():
        if line.startswith("# "):
            body_lines.append(f"<h1>{escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body_lines.append(f"<h2>{escape(line[3:])}</h2>")
        elif line.startswith("- "):
            body_lines.append(f"<p>• {escape(line[2:])}</p>")
        elif line.startswith("|"):
            body_lines.append(f"<pre>{escape(line)}</pre>")
        elif not line.strip():
            body_lines.append("<br>")
        else:
            body_lines.append(f"<p>{escape(line)}</p>")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{escape(title)}</title>
  <style>
    body {{ font-family: "Microsoft YaHei", "SimSun", sans-serif; margin: 32px; color: #111827; }}
    h1 {{ color: #0369A1; }}
    h2 {{ margin-top: 24px; color: #0F172A; border-bottom: 1px solid #E5E7EB; padding-bottom: 6px; }}
    p {{ line-height: 1.65; }}
    pre {{ background: #F8FAFC; padding: 8px; border-radius: 6px; overflow-x: auto; }}
  </style>
</head>
<body>
{chr(10).join(body_lines)}
</body>
</html>
"""


def _write_minimal_pdf(path: Path, title: str, lines: list[str]) -> None:
    safe_lines = [title, "PDF 简版报告，完整中文内容请查看同目录 HTML/Markdown 文件。"]
    safe_lines.extend(lines[:45])
    content_lines = ["BT", "/F1 11 Tf", "50 790 Td"]
    for line in safe_lines:
        safe = str(line).encode("latin-1", errors="replace").decode("latin-1")
        safe = safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        content_lines.append(f"({safe[:95]}) Tj")
        content_lines.append("0 -16 Td")
    content_lines.append("ET")
    stream = "\n".join(content_lines).encode("latin-1", errors="replace")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj",
        b"5 0 obj << /Length " + str(len(stream)).encode("ascii") + b" >> stream\n" + stream + b"\nendstream endobj",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(payload))
        payload.extend(obj + b"\n")
    xref_pos = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        payload.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    payload.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(payload))


def _write_pdf_report(path: Path, title: str, lines: list[str]) -> None:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfgen import canvas

        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        doc = canvas.Canvas(str(path), pagesize=A4)
        _width, height = A4
        y = height - 44
        doc.setFont("STSong-Light", 16)
        doc.drawString(44, y, title)
        y -= 28
        doc.setFont("STSong-Light", 10)
        for raw in lines:
            text = str(raw)
            chunks = [text[i:i + 48] for i in range(0, len(text), 48)] or [""]
            for chunk in chunks:
                if y < 48:
                    doc.showPage()
                    doc.setFont("STSong-Light", 10)
                    y = height - 44
                doc.drawString(44, y, chunk)
                y -= 15
        doc.save()
    except Exception:
        _write_minimal_pdf(path, title, lines)
