"""The `{intervals}` directive: a drawing of intervals above a number line.

    ```{intervals}
    :alt: a and b overlap between 1 and 2
    a: 0 2
    b: 1 3
    ```

Each line has a name, the lower and the upper bound. The SVG is part of the page, so that it
takes its colors from the theme (`_static/site.css`), light or dark.
"""

from html import escape

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

WIDTH, LEFT, RIGHT, ROW = 480, 70, 25, 32


def draw(intervals: list[tuple[str, float, float]], alt: str) -> str:
    low, high = min(lb for _, lb, _ in intervals), max(ub for *_, ub in intervals)
    axis = ROW * len(intervals) + 14

    def x(value):
        return round(LEFT + (value - low) / (high - low) * (WIDTH - LEFT - RIGHT), 1)

    parts = [
        f'<svg class="intervals" role="img" aria-label="{escape(alt)}" '
        f'viewBox="0 0 {WIDTH} {axis + 28}" xmlns="http://www.w3.org/2000/svg">'
    ]
    for value in sorted({bound for _, *bounds in intervals for bound in bounds}):
        parts.append(
            f'<line class="axis" stroke-dasharray="2 4" x1="{x(value)}" y1="8" '
            f'x2="{x(value)}" y2="{axis}"/>'
            f'<text class="number" text-anchor="middle" x="{x(value)}" y="{axis + 18}">'
            f"{value:g}</text>"
        )
    parts.append(
        f'<line class="axis" x1="{LEFT - 15}" y1="{axis}" x2="{WIDTH - 5}" y2="{axis}"/>'
    )
    for row, (name, lb, ub) in enumerate(intervals):
        y = ROW * row + ROW // 2 + 4
        parts.append(f'<text x="5" y="{y + 5}">{escape(name)}</text>')
        parts.append(f'<line class="interval" x1="{x(lb)}" y1="{y}" x2="{x(ub)}" y2="{y}"/>')
        for bound in (lb, ub):
            parts.append(
                f'<line class="interval" x1="{x(bound)}" y1="{y - 7}" x2="{x(bound)}" y2="{y + 7}"/>'
            )
    return "".join(parts) + "</svg>"


class IntervalsDirective(SphinxDirective):
    has_content = True
    option_spec = {"alt": directives.unchanged_required}

    def run(self) -> list[nodes.Node]:
        if not self.options.get("alt"):
            raise self.error("a drawing needs alt text")
        intervals = []
        for line in self.content:
            name, bounds = line.rsplit(":", 1)
            lb, ub = map(float, bounds.split())
            intervals.append((name.strip(), lb, ub))
        self.env.note_dependency(__file__)
        return [nodes.raw("", draw(intervals, self.options["alt"]), format="html")]


def setup(app: Sphinx) -> dict[str, object]:
    app.add_directive("intervals", IntervalsDirective)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
