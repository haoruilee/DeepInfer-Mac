"""Shared, GitHub-adaptive palette and SVG primitives for README figures."""
from html import escape

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Noto Sans CJK SC', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'PingFang SC', 'Noto Sans Mono CJK SC', monospace"

THEME = """
  .card { fill: #fcfcfb; stroke: #e4e3df; }
  .t1 { fill: #0b0b0b; } .t2 { fill: #52514e; } .t3 { fill: #7a7974; }
  .ram { fill: #2a78d6; } .read { fill: #eb6834; } .spec { fill: #1baf7a; } .disk { fill: #dcdad3; } .attn { fill: #b9b7af; }
  .gpu { fill: #e9f1fc; stroke: #2a78d6; } .ssdbox { fill: #fdf0ea; stroke: #eb6834; }
  .box { fill: #ffffff; stroke: #c9c7bf; } .wire { stroke: #8a8984; } .ah { fill: #8a8984; }
  .wire-read { stroke: #eb6834; } .ah-read { fill: #eb6834; } .wire-spec { stroke: #1baf7a; } .ah-spec { fill: #1baf7a; }
  .accent { fill: #1c5cab; } .accent2 { fill: #c4501f; } .accent3 { fill: #11805a; }
  .grid { stroke: #e4e3df; } .axis { stroke: #8a8984; }
  .l-ov { stroke: #2a78d6; } .l-iw { stroke: #1baf7a; } .d-ov { fill: #2a78d6; } .d-iw { fill: #1baf7a; }
  .ring { stroke: #fcfcfb; }
  .l-m4 { stroke: #b47a27; } .l-m3 { stroke: #2a78d6; } .d-m4 { fill: #b47a27; } .d-m3 { fill: #2a78d6; }
  .o-m4 { stroke: #b47a27; fill: #fcfcfb; } .link { stroke: #b9b7af; }
  @media (prefers-color-scheme: dark) {
    .card { fill: #161b22; stroke: #30363d; }
    .t1 { fill: #f0efec; } .t2 { fill: #c3c2b7; } .t3 { fill: #94938c; }
    .ram { fill: #3987e5; } .read { fill: #d95926; } .spec { fill: #199e70; } .disk { fill: #3a3a37; } .attn { fill: #5b5a55; }
    .gpu { fill: #14243a; stroke: #3987e5; } .ssdbox { fill: #2e1c14; stroke: #d95926; }
    .box { fill: #0d1117; stroke: #484f58; } .wire { stroke: #8b949e; } .ah { fill: #8b949e; }
    .wire-read { stroke: #e0703f; } .ah-read { fill: #e0703f; } .wire-spec { stroke: #2bbd88; } .ah-spec { fill: #2bbd88; }
    .accent { fill: #86b6ef; } .accent2 { fill: #f08a5d; } .accent3 { fill: #5fd3a6; }
    .grid { stroke: #30363d; } .axis { stroke: #8b949e; }
    .l-ov { stroke: #3987e5; } .l-iw { stroke: #2bbd88; } .d-ov { fill: #3987e5; } .d-iw { fill: #2bbd88; }
    .ring { stroke: #161b22; }
    .l-m4 { stroke: #c48c3c; } .l-m3 { stroke: #3987e5; } .d-m4 { fill: #c48c3c; } .d-m3 { fill: #3987e5; }
    .o-m4 { stroke: #c48c3c; fill: #161b22; } .link { stroke: #5b5a55; }
  }
"""


def svg(w, h, body, title):
    title = escape(title)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-label="{title}">\n<title>{title}</title>\n<style>{THEME}  text {{ font-family: {SANS}; }}\n'
            f'  .mono {{ font-family: {MONO}; }}\n</style>\n{body}\n</svg>\n')


def card(w, h):
    return f'<rect class="card" x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="16"/>'


def legend(x, y, items, gap=34):
    out = []
    for cls, label in items:
        out.append(f'<rect class="{cls}" x="{x}" y="{y - 13}" width="16" height="16" rx="4"/>'
                   f'<text class="t2" x="{x + 24}" y="{y}" font-size="18">{label}</text>')
        x += 24 + 9.6 * len(label) + gap
    return "".join(out)


def esc(value):
    return escape(str(value), quote=False)


def text(x, y, value, size=22, cls="t1", weight=400, anchor="start"):
    return (f'<text class="{cls}" x="{x}" y="{y}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{esc(value)}</text>')


def rect(x, y, w, h, cls, radius=6, extra=""):
    return f'<rect class="{cls}" x="{x}" y="{y}" width="{w:.3f}" height="{h:.3f}" rx="{radius}" {extra}/>'


def line(x1, y1, x2, y2, cls="grid", width=1.5, extra=""):
    return f'<line class="{cls}" x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke-width="{width}" {extra}/>'


def circle(x, y, r, cls, extra=""):
    return f'<circle class="{cls}" cx="{x:.3f}" cy="{y:.3f}" r="{r}" {extra}/>'


def path(points, cls, width=3):
    coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
    return f'<polyline class="{cls}" points="{coords}" fill="none" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'


def arrow(x1, y1, x2, y2, kind=""):
    from math import atan2, cos, sin
    w, a = {"": ("wire", "ah"), "read": ("wire-read", "ah-read"), "spec": ("wire-spec", "ah-spec")}[kind]
    angle = atan2(y2-y1, x2-x1)
    end = (x2-3*cos(angle), y2-3*sin(angle))
    size, half = 12, 6
    head = [(x2, y2), (x2-size*cos(angle)+half*sin(angle), y2-size*sin(angle)-half*cos(angle)),
            (x2-size*cos(angle)-half*sin(angle), y2-size*sin(angle)+half*cos(angle))]
    return line(x1, y1, *end, w, 2.4) + f'<polygon class="{a}" points="{" ".join(f"{x:.3f},{y:.3f}" for x,y in head)}"/>'


def terminal_body(w, h, caption, lines):
    """The original macOS terminal frame, shared by both recorded examples."""
    return f"""<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="#0d1117" stroke="#30363d"/>
<path d="M0.5 14.5a14 14 0 0 1 14-14h{w - 29}a14 14 0 0 1 14 14v31h-{w - 1}z" fill="#161b22"/>
<circle cx="30" cy="23" r="7" fill="#ff5f57"/><circle cx="54" cy="23" r="7" fill="#febc2e"/><circle cx="78" cy="23" r="7" fill="#28c840"/>
<text x="{w / 2}" y="29" font-size="18" fill="#8b949e" text-anchor="middle">{esc(caption)}</text>
{chr(10).join(lines)}"""
