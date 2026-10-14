"""Conway's Game of Life (B3/S23) on an unbounded grid, plus the task verifier.

A pattern is a frozenset of (row, col) live cells. Everything else is dead.
"""

from __future__ import annotations

from collections import Counter
from typing import FrozenSet, Iterable, Optional, Tuple

Cell = Tuple[int, int]
Pattern = FrozenSet[Cell]

LIVE_CHARS = set("#O*1Xx")
DEAD_CHARS = set(".0-_")

_NEIGHBOURS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def step(cells: Pattern) -> Pattern:
    counts = Counter((r + dr, c + dc) for r, c in cells for dr, dc in _NEIGHBOURS)
    return frozenset(
        cell for cell, n in counts.items() if n == 3 or (n == 2 and cell in cells)
    )


def run(cells: Pattern, steps: int) -> Pattern:
    for _ in range(steps):
        cells = step(cells)
    return cells


def normalize(cells: Iterable[Cell]) -> Pattern:
    """Translate so the bounding box starts at (0, 0). Two patterns are the same
    up to translation iff their normalized forms are equal."""
    cells = list(cells)
    if not cells:
        return frozenset()
    r0 = min(r for r, _ in cells)
    c0 = min(c for _, c in cells)
    return frozenset((r - r0, c - c0) for r, c in cells)


def bbox(cells: Pattern) -> Tuple[int, int]:
    """(height, width) of the bounding box; (0, 0) for the empty pattern."""
    if not cells:
        return (0, 0)
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    return (max(rows) - min(rows) + 1, max(cols) - min(cols) + 1)


def render(cells: Pattern, height: Optional[int] = None, width: Optional[int] = None) -> str:
    """Render as rows of '#' (live) and '.' (dead). Without an explicit size the
    pattern is cropped to its bounding box."""
    if height is None or width is None:
        cells = normalize(cells)
        height, width = bbox(cells)
    return "\n".join(
        "".join("#" if (r, c) in cells else "." for c in range(width))
        for r in range(height)
    )


def parse(text: str) -> Pattern:
    """Parse rows of live/dead characters. Spaces and blank lines are ignored;
    short rows are padded with dead cells. Raises ValueError on anything else."""
    cells = set()
    rows = [line.replace(" ", "").replace("\t", "") for line in text.strip().splitlines()]
    rows = [row for row in rows if row]
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch in LIVE_CHARS:
                cells.add((r, c))
            elif ch not in DEAD_CHARS:
                raise ValueError(f"unexpected character {ch!r} at row {r}, col {c}")
    return frozenset(cells)


def recurs_within(cells: Pattern, max_steps: int) -> bool:
    """True if the pattern reappears (up to translation) within 1..max_steps
    steps: still lifes, oscillators and spaceships with period <= max_steps.
    For such a target, running it forward yields a predecessor at any depth."""
    target = normalize(cells)
    for _ in range(max_steps):
        cells = step(cells)
        if normalize(cells) == target:
            return True
    return False


def best_overlap(a: Pattern, b: Pattern) -> float:
    """Max Jaccard similarity of a and b over all translations (1.0 iff equal
    up to translation). Used as a partial-credit diagnostic, not for pass/fail."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    offsets = Counter((rb - ra, cb - ca) for ra, ca in a for rb, cb in b)
    inter = max(offsets.values())
    return inter / (len(a) + len(b) - inter)


def verify(candidate: Pattern, target: Pattern, steps: int) -> Tuple[bool, float]:
    """Run `candidate` for exactly `steps` steps.

    Returns (solved, overlap): whether the whole grid then equals `target` up
    to translation, and best_overlap between the two.
    """
    final = normalize(run(candidate, steps))
    goal = normalize(target)
    return final == goal, best_overlap(final, goal)

