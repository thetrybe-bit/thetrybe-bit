#!/usr/bin/env python3
"""Generate self-contained, theme-adaptive CSS-animated contribution-grid snake SVGs.

Produces:
  - assets/thetrybe-snake-light.svg
  - assets/thetrybe-snake-dark.svg
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import xml.etree.ElementTree as ET

COLS = 53
ROWS = 7
CELL = 12
GAP = 4
PITCH = CELL + GAP  # 16 px
PAD_X = 20
PAD_Y = 20
GRID_W = COLS * PITCH - GAP  # 844 px
GRID_H = ROWS * PITCH - GAP  # 108 px
BAR_Y = PAD_Y + GRID_H + 20  # 148 px
BAR_H = 8
VIEW_W = PAD_X * 2 + GRID_W  # 884 px
VIEW_H = BAR_Y + BAR_H + 20  # 176 px

DURATION_SEC = 18.0
ACTIVE_PCT = 66.0
HOLD_PCT = 94.0
RESET_PCT = 98.8

FONT_5X5: dict[str, list[str]] = {
    "T": [
        "#####",
        "..#..",
        "..#..",
        "..#..",
        "..#..",
    ],
    "H": [
        "#...#",
        "#...#",
        "#####",
        "#...#",
        "#...#",
    ],
    "E": [
        "#####",
        "#....",
        "####.",
        "#....",
        "#####",
    ],
    "R": [
        "####.",
        "#...#",
        "####.",
        "#..#.",
        "#...#",
    ],
    "Y": [
        "#...#",
        ".#.#.",
        "..#..",
        "..#..",
        "..#..",
    ],
    "B": [
        "####.",
        "#...#",
        "####.",
        "#...#",
        "####.",
    ],
}

WORD = "THETRYBE"

# Explicit natural human stroke order (dc, dr) within each 5x5 glyph
STROKE_ORDER_5X5: dict[str, list[tuple[int, int]]] = {
    "T": [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (2, 1), (2, 2), (2, 3), (2, 4)],
    "H": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 2), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)],
    "E": [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4), (4, 4)],
    "R": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (2, 0), (3, 0), (4, 1), (3, 2), (2, 2), (1, 2), (3, 3), (4, 4)],
    "Y": [(0, 0), (1, 1), (4, 0), (3, 1), (2, 2), (2, 3), (2, 4)],
    "B": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (2, 0), (3, 0), (4, 1), (3, 2), (2, 2), (1, 2), (4, 3), (3, 4), (2, 4), (1, 4)],
}


def build_letter_cells() -> tuple[list[list[tuple[int, int]]], set[tuple[int, int]]]:
    """Return ordered per-letter stroke sequences and the full target cell set."""
    letters: list[list[tuple[int, int]]] = []
    all_cells: set[tuple[int, int]] = set()
    col_offset = 3  # cols 3..49 across 0..52 -> symmetric 3-col margins
    row_offset = 1  # rows 1..5 across 0..6 -> symmetric 1-row top/bottom margin

    for idx, ch in enumerate(WORD):
        bitmap = FONT_5X5[ch]
        expected_set = {
            (c, r)
            for r, row_str in enumerate(bitmap)
            for c, val in enumerate(row_str)
            if val == "#"
        }
        strokes = STROKE_ORDER_5X5[ch]
        assert len(strokes) == len(set(strokes)), f"Duplicate stroke in {ch}"
        assert set(strokes) == expected_set, f"Stroke mismatch in {ch}"

        cells = [(col_offset + dc, row_offset + dr) for dc, dr in strokes]
        for pt in cells:
            assert 0 <= pt[0] < COLS and 0 <= pt[1] < ROWS, f"Out of bounds: {pt}"
            all_cells.add(pt)
        letters.append(cells)
        col_offset += 5 + (1 if idx < len(WORD) - 1 else 0)

    assert col_offset == 50, f"Expected end col_offset=50, got {col_offset}"
    return letters, all_cells


def bfs_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    forbidden: set[tuple[int, int]],
    preferred: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Find shortest 4-connected path from start to goal avoiding forbidden cells.

    Prefers stepping through `preferred` cells (e.g. already-lit strokes) on ties.
    """
    if start == goal:
        return [start]

    queue: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}

    while queue:
        cur = queue.popleft()
        cx, cy = cur
        neighbors = [(cx + 1, cy), (cx, cy + 1), (cx, cy - 1), (cx - 1, cy)]
        neighbors.sort(key=lambda n: (0 if n in preferred else 1))
        for nx, ny in neighbors:
            if not (0 <= nx < COLS and 0 <= ny < ROWS):
                continue
            nxt = (nx, ny)
            if nxt in parent or nxt in forbidden:
                continue
            parent[nxt] = cur
            if nxt == goal:
                rev: list[tuple[int, int]] = []
                node: tuple[int, int] | None = nxt
                while node is not None:
                    rev.append(node)
                    node = parent[node]
                rev.reverse()
                return rev
            queue.append(nxt)

    raise RuntimeError(f"No path found from {start} to {goal}")


def build_snake_path(
    letters: list[list[tuple[int, int]]], all_cells: set[tuple[int, int]]
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int]]:
    """Build a 4-connected path visiting every target cell in exact handwriting order."""
    cur = (0, 1)
    path: list[tuple[int, int]] = [cur]
    hit_step: dict[tuple[int, int], int] = {}

    expected_sequence = [pt for letter_cells in letters for pt in letter_cells]
    unvisited = set(expected_sequence)
    visited_lit: set[tuple[int, int]] = set()

    for goal in expected_sequence:
        forbidden = unvisited - {goal}
        seg = bfs_path(cur, goal, forbidden=forbidden, preferred=visited_lit)
        for pt in seg[1:]:
            path.append(pt)
            step_idx = len(path) - 1
            if pt == goal and pt not in hit_step:
                hit_step[pt] = step_idx
                unvisited.discard(pt)
                visited_lit.add(pt)
            cur = pt

    # Walk cleanly off the right edge so head + 4 tail segments exit clipPath
    exit_y = cur[1]
    for exit_x in range(cur[0] + 1, COLS + 5):
        nxt = (exit_x, exit_y)
        path.append(nxt)
        cur = nxt

    for i in range(len(path) - 1):
        dx = abs(path[i + 1][0] - path[i][0])
        dy = abs(path[i + 1][1] - path[i][1])
        assert dx + dy == 1, f"Non-adjacent step at {i}: {path[i]} -> {path[i+1]}"

    ordered_hits = sorted(hit_step.keys(), key=lambda p: hit_step[p])
    assert ordered_hits == expected_sequence, "Visit order does not match handwriting order!"
    assert set(hit_step.keys()) == all_cells, "Not all target cells were visited!"
    return path, hit_step


def cell_xy(col: int, row: int) -> tuple[float, float]:
    return float(PAD_X + col * PITCH), float(PAD_Y + row * PITCH)


def compress_segment_stops(
    positions: list[tuple[int, int]],
) -> list[tuple[int, tuple[int, int]]]:
    """Keep first, last, and corner-turn indices for exact linear translation."""
    n = len(positions)
    stops: list[tuple[int, tuple[int, int]]] = [(0, positions[0])]
    for i in range(1, n - 1):
        dx1 = positions[i][0] - positions[i - 1][0]
        dy1 = positions[i][1] - positions[i - 1][1]
        dx2 = positions[i + 1][0] - positions[i][0]
        dy2 = positions[i + 1][1] - positions[i][1]
        if (dx1, dy1) != (dx2, dy2):
            stops.append((i, positions[i]))
    stops.append((n - 1, positions[-1]))
    return stops


def pick_final_shade(col: int, row: int, shades: list[str]) -> str:
    """Deterministic readable green shade variation per cell."""
    val = (col * 7 + row * 13) % 5
    if val == 0:
        return shades[2]
    if val in (1, 2):
        return shades[1]
    return shades[0]


def render_svg(
    theme: str,
    all_cells: set[tuple[int, int]],
    path: list[tuple[int, int]],
    hit_step: dict[tuple[int, int], int],
) -> str:
    if theme == "light":
        empty_color = "#ebedf0"
        flash_color = "#9be9a8"
        shades = ["#40c463", "#30a14e", "#216e39"]
        snake_color = "#111111"
        bar_color = "#9be9a8"
    elif theme == "dark":
        empty_color = "#161b22"
        flash_color = "#56d364"
        shades = ["#26a641", "#39d353", "#006d32"]
        snake_color = "#e6edf3"
        bar_color = "#26a641"
    else:
        raise ValueError(theme)

    total_steps = len(path) - 1
    css_parts: list[str] = []

    # Cell animations for the THETRYBE target cells
    sorted_targets = sorted(all_cells, key=lambda p: (p[0], p[1]))
    cell_class_map: dict[tuple[int, int], str] = {}

    for idx, pt in enumerate(sorted_targets):
        step = hit_step[pt]
        t_hit = (step / total_steps) * ACTIVE_PCT
        t_flash = min(ACTIVE_PCT - 0.1, t_hit + 0.45)
        t_settle = min(ACTIVE_PCT + 1.2, t_hit + 2.0)
        final_col = pick_final_shade(pt[0], pt[1], shades)
        cls = f"c{idx}"
        kf = f"k{idx}"
        cell_class_map[pt] = cls

        if t_hit <= 0.05:
            kf_rule = (
                f"@keyframes {kf}{{"
                f"0%{{fill:{flash_color}}}"
                f"{t_settle:.2f}%{{fill:{final_col}}}"
                f"{HOLD_PCT:.2f}%{{fill:{final_col}}}"
                f"{RESET_PCT:.2f}%,100%{{fill:{empty_color}}}"
                f"}}"
            )
        else:
            kf_rule = (
                f"@keyframes {kf}{{"
                f"0%,{t_hit:.2f}%{{fill:{empty_color}}}"
                f"{t_flash:.2f}%{{fill:{flash_color}}}"
                f"{t_settle:.2f}%,{HOLD_PCT:.2f}%{{fill:{final_col}}}"
                f"{RESET_PCT:.2f}%,100%{{fill:{empty_color}}}"
                f"}}"
            )
        css_parts.append(kf_rule)
        css_parts.append(f".{cls}{{animation:{kf} {DURATION_SEC:.0f}s linear infinite}}")

    # Snake segments: 5 tapered rounded squares
    seg_sizes = [12.0, 10.4, 8.8, 7.2, 5.8]
    seg_radii = [3.5, 3.0, 2.5, 2.0, 1.8]
    extended = [(-4, 1), (-3, 1), (-2, 1), (-1, 1)] + path

    snake_rects: list[str] = []
    for k in range(5):
        size = seg_sizes[k]
        radius = seg_radii[k]
        offset = (CELL - size) / 2.0
        # Position sequence of length len(path)
        seg_positions = [extended[i + (4 - k)] for i in range(len(path))]
        stops = compress_segment_stops(seg_positions)

        stop_rules: list[str] = []
        for step_i, (cx, cy) in stops:
            pct = (step_i / total_steps) * ACTIVE_PCT
            px, py = cell_xy(cx, cy)
            tx = px + offset
            ty = py + offset
            if step_i == len(path) - 1:
                # Hold off-grid invisibly until loop reset so there is zero jump
                stop_rules.append(
                    f"{pct:.2f}%{{transform:translate({tx:.2f}px,{ty:.2f}px);opacity:1}}"
                )
                stop_rules.append(
                    f"{pct + 0.2:.2f}%,99.8%{{transform:translate({tx:.2f}px,{ty:.2f}px);opacity:0}}"
                )
            else:
                stop_rules.append(
                    f"{pct:.2f}%{{transform:translate({tx:.2f}px,{ty:.2f}px);opacity:1}}"
                )

        # Reset silently at 99.9% back to start position with opacity 0
        start_px, start_py = cell_xy(seg_positions[0][0], seg_positions[0][1])
        stop_rules.append(
            f"99.9%{{transform:translate({start_px + offset:.2f}px,{start_py + offset:.2f}px);opacity:0}}"
        )
        stop_rules.append(
            f"100%{{transform:translate({start_px + offset:.2f}px,{start_py + offset:.2f}px);opacity:1}}"
        )

        css_parts.append(f"@keyframes s{k}{{{''.join(stop_rules)}}}")
        css_parts.append(
            f".s{k}{{fill:{snake_color};animation:s{k} {DURATION_SEC:.0f}s linear infinite}}"
        )
        snake_rects.append(
            f'<rect class="s{k}" width="{size:.1f}" height="{size:.1f}" rx="{radius:.1f}" ry="{radius:.1f}"/>'
        )

    # Progress bar animation (wrapped in <g transform="translate(PAD_X, BAR_Y)"> so origin 0 0 needs no transform-box)
    css_parts.append(
        f"@keyframes bar{{"
        f"0%{{transform:scaleX(0);opacity:1}}"
        f"{ACTIVE_PCT:.2f}%,{HOLD_PCT:.2f}%{{transform:scaleX(1);opacity:1}}"
        f"{RESET_PCT:.2f}%{{transform:scaleX(1);opacity:0}}"
        f"99.5%,100%{{transform:scaleX(0);opacity:0}}"
        f"}}"
    )
    css_parts.append(
        f".pbar{{fill:{bar_color};transform-origin:0 0;animation:bar {DURATION_SEC:.0f}s linear infinite}}"
    )

    # Static + animated grid cells
    grid_rects: list[str] = []
    for r in range(ROWS):
        for c in range(COLS):
            x, y = cell_xy(c, r)
            cls = cell_class_map.get((c, r))
            if cls:
                grid_rects.append(
                    f'<rect class="{cls}" x="{x:.0f}" y="{y:.0f}" width="{CELL}" height="{CELL}" rx="2.5" ry="2.5" fill="{empty_color}"/>'
                )
            else:
                grid_rects.append(
                    f'<rect x="{x:.0f}" y="{y:.0f}" width="{CELL}" height="{CELL}" rx="2.5" ry="2.5" fill="{empty_color}"/>'
                )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VIEW_W} {VIEW_H}" width="100%" role="img" aria-label="THETRYBE contribution grid snake animation">\n'
        f"<defs>\n"
        f'  <clipPath id="grid-clip"><rect x="{PAD_X}" y="{PAD_Y}" width="{GRID_W}" height="{GRID_H}" rx="2"/></clipPath>\n'
        f"  <style>{''.join(css_parts)}</style>\n"
        f"</defs>\n"
        f"<g>\n  "
        + "\n  ".join(grid_rects)
        + "\n</g>\n"
        + '<g clip-path="url(#grid-clip)">\n  '
        + "\n  ".join(snake_rects)
        + "\n</g>\n"
        + f'<g transform="translate({PAD_X},{BAR_Y})"><rect class="pbar" x="0" y="0" width="{GRID_W}" height="{BAR_H}" rx="4" ry="4"/></g>\n'
        + "</svg>\n"
    )
    return svg


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    letters, all_cells = build_letter_cells()
    path, hit_step = build_snake_path(letters, all_cells)

    print(f"Word: {WORD} | Target cells: {len(all_cells)} | Path steps: {len(path) - 1}")
    print("Bitmap preview (53x7):")
    for r in range(ROWS):
        row_chars = ["#" if (c, r) in all_cells else "." for c in range(COLS)]
        print(f"r{r}: " + "".join(row_chars))

    for theme in ("light", "dark"):
        svg_text = render_svg(theme, all_cells, path, hit_step)
        assert "<script" not in svg_text.lower()
        ET.fromstring(svg_text)  # Validate well-formed XML
        out_path = assets_dir / f"thetrybe-snake-{theme}.svg"
        out_path.write_text(svg_text, encoding="utf-8")
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
