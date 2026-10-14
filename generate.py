"""Generate Game of Life inversion tasks.

Each task: fill an MxM grid at random, run N steps on the unbounded grid, and
ask for any pattern that becomes the result after exactly N steps. The random
initial grid is kept as a reference solution.

Targets are rejected when they are empty, or when they lie on a cycle (still
lifes, oscillators, gliders): for those, running the target itself forward
gives a valid answer without any inversion. Duplicate targets (up to
translation) are dropped.

    python3 generate.py --count 50 --out tasks/pilot_m5_n10.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random

from life import bbox, normalize, recurs_within, render, run

# Cycle check horizon. Periods above 10 are rare from small seeds (about 1 in
# 13k targets for M=5, N=10), but they make a task just as trivial.
CYCLE_CHECK_STEPS = 200


def generate(count: int, m: int, n: int, density: float, seed: int, max_attempts: int = 1_000_000):
    rng = random.Random(seed)
    seen = set()
    tasks = []
    for _ in range(max_attempts):
        if len(tasks) == count:
            break
        initial = frozenset(
            (r, c) for r in range(m) for c in range(m) if rng.random() < density
        )
        target = normalize(run(initial, n))
        if not target or target in seen or recurs_within(target, max(n, CYCLE_CHECK_STEPS)):
            continue
        seen.add(target)
        h, w = bbox(target)
        tasks.append({
            "id": f"m{m}n{n}s{seed}-{len(tasks):04d}",
            "m": m,
            "n": n,
            "target": render(target),
            "target_live": len(target),
            "target_bbox": [h, w],
            "reference": render(initial, m, m),
            "gen": {"seed": seed, "density": density},
        })
    if len(tasks) < count:
        raise RuntimeError(f"only found {len(tasks)} valid tasks in {max_attempts} attempts")
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("-m", type=int, default=5, help="side of the random initial grid")
    ap.add_argument("-n", type=int, default=10, help="steps to run; the answer must reach the target in exactly this many")
    ap.add_argument("--density", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = generate(args.count, args.m, args.n, args.density, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(f"wrote {len(tasks)} tasks to {args.out}")


if __name__ == "__main__":
    main()
