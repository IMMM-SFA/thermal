"""Derive the deck template from the IM3 single-slide template (original left untouched).

The IM3 "Title Only" layout's body placeholder ends at 5.8 in, an inch above the footer;
the deck builder uses that placeholder as its content region, so figures were squeezed.
This copy stretches it to 6.65 in. Nothing else (masters, logos, colors, fonts) changes.
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/d3y010/projects/im3/presentations/single_slide_template.pptx")
OUT = Path(__file__).resolve().parent / "im3_template_deck.pptx"

prs = Presentation(str(SRC))
for layout in prs.slide_layouts:
    if layout.name == "Title Only":
        for ph in layout.placeholders:
            if ph.placeholder_format.idx == 1:
                ph.top, ph.height = Inches(1.7), Inches(4.95)
prs.save(str(OUT))
print("saved", OUT)
