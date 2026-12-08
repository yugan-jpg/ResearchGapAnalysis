"""Page-local reading order for text blocks with PDF coordinates."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
import re
from typing import Literal


Box = tuple[float, float, float, float]
RegionKind = Literal["paragraph", "heading", "equation", "table", "marginalia"]


@dataclass(frozen=True)
class Region:
    text: str
    bbox: Box
    font_size: float
    bold: bool
    line_count: int
    kind: RegionKind = "paragraph"
    issues: tuple[str, ...] = ()

    @property
    def center_y(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2


def enclosing_box(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def horizontal_groups(items, tolerance):
    groups = []
    for item in sorted(items, key=lambda element: element.bbox[0]):
        if not groups or item.bbox[0] > groups[-1][0] + tolerance:
            groups.append((item.bbox[2], [item]))
        else:
            edge, members = groups[-1]
            members.append(item)
            groups[-1] = (max(edge, item.bbox[2]), members)
    return [members for _, members in groups]


def _top_left(region):
    return region.bbox[1], region.bbox[0]


def _vertical_extent(regions):
    return min(region.bbox[1] for region in regions), max(region.bbox[3] for region in regions)


def _shares_band(left, right):
    if not left or not right:
        return False
    left_top, left_bottom = _vertical_extent(left)
    right_top, right_bottom = _vertical_extent(right)
    return min(left_bottom, right_bottom) > max(left_top, right_top)


def classify_regions(regions: list[Region]) -> list[Region]:
    if not regions:
        return []
    sizes: Counter[float] = Counter()
    for region in regions:
        sizes[round(region.font_size, 1)] += len(region.text)
    body_size = sizes.most_common(1)[0][0]
    classified = []
    for region in regions:
        if region.line_count == 1 and len(region.text) <= 140:
            equation_start = re.match(r"^(?:[∑∫]|\S{1,12}\s*[=≈≤≥≠])", region.text)
            if equation_start and len(region.text.split()) <= 8:
                region = replace(region, kind="equation", issues=(*region.issues, "possible_equation"))
            elif (region.font_size >= body_size * 1.14
                  or (region.bold and not region.text.endswith((".", "?", "!")))):
                region = replace(region, kind="heading")
        classified.append(region)
    return _group_tables(classified)


def _group_tables(regions):
    """Recognize compact grids of individually placed text cells."""
    cells = sorted((r for r in regions if r.line_count == 1 and r.kind != "equation" and len(r.text) <= 45),
                   key=lambda r: r.center_y)
    rows: list[list[Region]] = []
    for cell in cells:
        if not rows or cell.center_y - rows[-1][0].center_y > 3:
            rows.append([cell])
        else:
            rows[-1].append(cell)
    grids: list[list[list[Region]]] = []
    for row in rows:
        row.sort(key=lambda r: r.bbox[0])
        if (len(row) < 3 or not all(second.bbox[0] - first.bbox[2] >= 12 for first, second in zip(row, row[1:]))):
            continue
        prior = grids[-1][-1] if grids else []
        if (len(row) == len(prior) and row[0].center_y - prior[0].center_y <= 34
                and all(abs(a.bbox[0] - b.bbox[0]) <= 7 for a, b in zip(row, prior))):
            grids[-1].append(row)
        else:
            grids.append([row])
    removed = set()
    tables = []
    for grid in grids:
        # Numbers in multiple aligned rows distinguish tables from columns of terse prose.
        if len(grid) < 2 or sum(any(re.match(r"^[<>≤≥+−-]?\s*\d", cell.text) for cell in row[1:]) for row in grid) < 2:
            continue
        members = [cell for row in grid for cell in row]
        removed.update(id(cell) for cell in members)
        issues = tuple(sorted({issue for cell in members for issue in cell.issues} | {"possible_table"}))
        tables.append(Region("\n".join("\t".join(cell.text for cell in row) for row in grid),
                             enclosing_box([cell.bbox for cell in members]), members[0].font_size,
                             False, len(grid), kind="table", issues=issues))
    return [region for region in regions if id(region) not in removed] + tables


def order_regions(regions: list[Region], width: float) -> tuple[list[Region], bool]:
    """Read columns within horizontal bands separated by spanning blocks or headings."""
    body = [r for r in regions if r.kind in {"paragraph", "equation"}]
    candidates = []
    for fraction in (0.35, 0.425, 0.5, 0.575, 0.65):
        cut = width * fraction
        left = [r for r in body if r.bbox[2] <= cut]
        right = [r for r in body if r.bbox[0] >= cut]
        if _shares_band(left, right):
            candidates.append((len(left) + len(right), min(len(left), len(right)), -abs(fraction - 0.5), cut))
    if not candidates:
        return sorted(regions, key=_top_left), False

    cut = max(candidates)[-1]
    barriers = sorted((r for r in regions if r.bbox[0] < cut < r.bbox[2] or r.kind in {"heading", "table"}),
                      key=lambda region: region.center_y)
    barrier_ids = {id(region) for region in barriers}
    band_edges = [region.center_y for region in barriers]
    bands: list[list[Region]] = [[] for _ in range(len(barriers) + 1)]
    for region in regions:
        if id(region) not in barrier_ids:
            bands[bisect_right(band_edges, region.center_y)].append(region)

    ambiguous = False
    ordered = []
    for index, band in enumerate(bands):
        groups = horizontal_groups(band, width * 0.012)
        # Separate columns only when their vertical ranges actually overlap.
        if any(_shares_band(a, b) for a, b in zip(groups, groups[1:])):
            ordered.extend(region for group in groups for region in sorted(group, key=_top_left))
        else:
            ordered.extend(sorted(band, key=_top_left))
        if index < len(barriers):
            barrier = barriers[index]
            if barrier.kind == "paragraph":
                ambiguous |= any(min(barrier.bbox[3], r.bbox[3]) - max(barrier.bbox[1], r.bbox[1]) > 4
                                 for r in (*band, *bands[index + 1]))
            ordered.append(barrier)
    return ordered, ambiguous
