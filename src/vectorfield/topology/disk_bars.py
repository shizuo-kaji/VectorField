"""Standalone connected energy-bar view of a compact Morse disk carrier."""

from decimal import Decimal
from fractions import Fraction

from .disk_pcot import DiskPCOT


def _height_label(height: Fraction) -> str:
    exact = str(height)
    if len(exact) <= 16:
        return exact
    decimal = Decimal(height.numerator) / Decimal(height.denominator)
    return f"~{decimal:.4E}"


def _mark(role: str, x: int, y: float) -> str:
    if role == "Boundary":
        return f'<rect x="{x-4}" y="{y-4:.3f}" width="8" height="8" fill="#bd591f"/>'
    if role == "Saddle":
        return f'<path d="M{x} {y-4.5:.3f}l4.5 4.5-4.5 4.5-4.5-4.5z" fill="#714786"/>'
    if role == "Center":
        return f'<circle cx="{x}" cy="{y:.3f}" r="4" fill="#226b76"/>'
    return f'<circle cx="{x}" cy="{y:.3f}" r="3.5" fill="white" stroke="#455568" stroke-width="2"/>'


def connected_bars_svg(tree: DiskPCOT) -> str:
    """Draw true energy extents and a separate incidence row per orbit vertex."""
    count = len(tree.edges)
    left, right = 214, max(472, 214 + (count - 1) * 60)
    positions = ([left + (right - left) // 2] if count == 1 else
                 [left + i * (right - left) // (count - 1) for i in range(count)])
    top, bottom = 78, 468
    first_row = bottom + 77
    width, height = right + 46, first_row + 24 * len(tree.heights)
    minimum, maximum = min(tree.heights), max(tree.heights)
    y = [bottom - (bottom - top) * float((h - minimum) / (maximum - minimum)) for h in tree.heights]
    roles = ["Boundary" if v == tree.boundary else {1: "Center", 2: "Regular", 3: "Saddle"}[len(ports)]
             for v, ports in enumerate(tree.neighbors)]
    parts = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">'),
        '<title id="title">Connected orbit bands</title>',
        ('<desc id="description">Each vertical bar is a band between two orbit vertices. '
        'Colored endpoint marks identify its vertices. Each row below connects exactly the bands '
        'meeting at one vertex, including distinct vertices at the same height.</desc>'),
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#243341" font-size="13">',
        '<text x="20" y="29" font-size="21" font-weight="bold">Connected orbit bands</text>',
        f'<text x="20" y="51">Time orientation {tree.orientation:+d}</text>',
        '<text x="20" y="71" fill="#546678">Energy H</text>',
    ]

    # Show level ticks when they fit. Every vertex has a height in the table.
    last_y = float("-inf")
    for vertex in sorted(range(len(y)), key=y.__getitem__):
        ordinate = y[vertex]
        if ordinate - last_y < 16 or top < ordinate < bottom and bottom - ordinate < 16:
            continue
        exact = tree.heights[vertex]
        parts.append(f'<g><title>H = {exact}</title><text x="20" y="{ordinate+4:.3f}">'
                     f'{_height_label(exact)}</text><path d="M177 {ordinate:.3f}H{right+10}" '
                     'stroke="#e2e7eb" stroke-dasharray="3 5"/></g>')
        last_y = ordinate

    for band, (low, high) in enumerate(tree.edges):
        x = positions[band]
        parts.extend((
            f'<text x="{x}" y="{top-11}" text-anchor="middle">B{band}</text>',
            (f'<line id="band-{band}" data-low="{low}" data-high="{high}" x1="{x}" x2="{x}" '
            f'y1="{y[low]:.3f}" y2="{y[high]:.3f}" stroke="#385769" stroke-width="5">'
            f'<title>B{band}: V{low} to V{high}</title></line>'),
        ))

    # Crossbars that would overlap at exactly the same level are separated
    # in the incidence panel below. Only mark actual endpoints in the plot.
    shared_counts: dict[Fraction, int] = {}
    for vertex, ports in enumerate(tree.neighbors):
        if len(ports) > 1:
            h = tree.heights[vertex]
            shared_counts[h] = shared_counts.get(h, 0) + 1
    for vertex, ports in enumerate(tree.neighbors):
        if len(ports) > 1 and shared_counts[tree.heights[vertex]] == 1:
            xs = [positions[band] for _, band in ports]
            parts.append(f'<path d="M{min(xs)} {y[vertex]:.3f}H{max(xs)}" '
                         'stroke="#637988" stroke-width="1.5" stroke-dasharray="5 3"/>')
    for vertex, ports in enumerate(tree.neighbors):
        for _, band in ports:
            parts.append(f'<g data-port-vertex="{vertex}" data-port-band="{band}">'
                         f'<title>V{vertex}, {roles[vertex]}, H = {tree.heights[vertex]}, B{band}</title>'
                         f'{_mark(roles[vertex], positions[band], y[vertex])}</g>')

    parts.extend((
        f'<text x="20" y="{bottom+38}" font-size="16" font-weight="bold">Connections by vertex</text>',
        f'<text x="20" y="{first_row-17}" fill="#546678">Vertex</text>',
        f'<text x="107" y="{first_row-17}" fill="#546678">H</text>',
    ))
    for band, x in enumerate(positions):
        parts.append(f'<text x="{x}" y="{first_row-17}" text-anchor="middle" fill="#546678">B{band}</text>')
    for vertex, ports in enumerate(tree.neighbors):
        row = first_row + vertex * 24
        role = roles[vertex]
        bands = sorted(band for _, band in ports)
        xs = [positions[band] for band in bands]
        exact = tree.heights[vertex]
        parts.extend((
            (f'<g id="vertex-{vertex}" data-role="{role.lower()}" data-height="{exact}" '
            f'data-bands="{" ".join(map(str, bands))}">'),
            f'<title>V{vertex}, {role}, H = {exact}</title>',
            f'<text x="20" y="{row+4}">V{vertex} {role}</text>',
            f'<text x="107" y="{row+4}">{_height_label(exact)}</text>',
        ))
        if len(bands) > 1:
            parts.append(f'<path d="M{min(xs)} {row}H{max(xs)}" stroke="#637988" stroke-width="2"/>')
        for x in xs:
            parts.append(_mark(role, x, row))
        parts.append('</g>')
    parts.append('</g></svg>')
    return "\n".join(parts)
