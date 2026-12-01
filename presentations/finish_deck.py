"""Post-build touch-up for thermal_overview.pptx: value labels on multi-series bar/column charts.

The builder only labels single-series charts; the grouped (stacked, null-padded) bar charts on
the Landsat and cross-plant slides need their values visible. Run after build_deck.py.
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.dml.color import RGBColor
from pptx.util import Pt

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "thermal_overview.pptx")
prs = Presentation(str(path))
n = 0
WHITE, INK = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0x1F, 0x23, 0x28)
for slide in prs.slides:
    for shape in slide.shapes:
        if not shape.has_chart:
            continue
        chart = shape.chart
        plot = chart.plots[0]
        if len(list(plot.series)) < 2:
            continue
        if chart.chart_type == XL_CHART_TYPE.BAR_STACKED:
            fmt, pos, color = "0.00", XL_LABEL_POSITION.INSIDE_BASE, WHITE
        elif chart.chart_type == XL_CHART_TYPE.COLUMN_CLUSTERED:
            fmt, pos, color = "0", XL_LABEL_POSITION.OUTSIDE_END, INK
        else:
            continue
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.position = pos
        dl.font.size, dl.font.bold = Pt(11), True
        dl.font.color.rgb = color
        n += 1
prs.save(str(path))
print(f"labelled {n} charts in {path.name}")
