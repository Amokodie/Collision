"""Rasterise PDFs to PNG for visual inspection."""
from pathlib import Path
import pypdfium2 as pdfium

BASE = Path(__file__).resolve().parent.parent
for pdf in sorted((BASE / "reports").glob("*.pdf")):
    doc = pdfium.PdfDocument(str(pdf))
    page = doc[0]
    img = page.render(scale=2.0).to_pil()
    out = pdf.with_suffix(".preview.png")
    img.save(out)
    print(f"{pdf.name} -> {out.name}  ({img.size})")
