#!/usr/bin/env python3
"""Futoshiki Blitz: fastest inequality grid solver.

Reads a batch of Futoshiki puzzles and writes the solved grids.

Two modes:
  * File mode (the make.fun program/v1 grader): when /input holds one
    or more "<id>.in" files, each case is solved and written to
    "/output/<id>.out".
  * Pipe mode (the public sample check): otherwise the batch is read
    from standard input and the answers go to standard output.

Format: line 1 is T (1..32). Each puzzle starts with "N K"
(4 <= N <= 8), then N rows of N integers (0 empty, 1..N given),
then K lines "r1 c1 r2 c2" (0-indexed) meaning
grid[r1][c1] < grid[r2][c2]. Every row and column holds 1..N once
and each puzzle has a unique solution. Output is N lines of
space-separated integers per puzzle.

Speed: every cell carries a bitmask domain. Propagation runs to a
fixpoint before any branching: singleton elimination across rows and
columns, hidden singles in each row and column, and arc consistency
on every inequality (a < b caps a below the largest value b can
still take and floors b above the smallest value a can still take).
Branching picks the smallest remaining domain (MRV). The inequality
propagation is what separates this from a plain Latin-square search:
a chain a < b < c < d prunes all four domains before a single guess.
Standard library only, no network, deterministic output.
"""

import os
import sys


def solve_puzzle(n, givens, ineq):
    """Solve one puzzle; return the flat list of N*N values."""
    full = (1 << n) - 1
    # less[v] = mask of values below v; greater[v] = mask above v.
    # Values are stored as bits: value x is bit (x - 1).
    less = [0] * (n + 2)
    greater = [0] * (n + 2)
    for v in range(1, n + 1):
        less[v] = (1 << (v - 1)) - 1
        greater[v] = full ^ ((1 << v) - 1)
    dom = [full] * (n * n)
    for i, g in enumerate(givens):
        if g:
            dom[i] = 1 << (g - 1)
    rows = [[r * n + c for c in range(n)] for r in range(n)]
    cols = [[r * n + c for r in range(n)] for c in range(n)]
    units = rows + cols
    peers = []
    for r in range(n):
        for c in range(n):
            peers.append([r * n + cc for cc in range(n) if cc != c] +
                         [rr * n + c for rr in range(n) if rr != r])

    def propagate(dom):
        """Prune domains to a fixpoint; False if a domain empties."""
        changed = True
        while changed:
            changed = False
            # Singleton elimination: a fixed value leaves its peers.
            for i in range(n * n):
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    for p in peers[i]:
                        if dom[p] & d:
                            dom[p] &= ~d
                            if dom[p] == 0:
                                return False
                            changed = True
            # Hidden singles: a value with one home in a unit goes
            # there even if that cell still lists other values.
            for unit in units:
                for v in range(n):
                    bit = 1 << v
                    home = -1
                    count = 0
                    for i in unit:
                        if dom[i] & bit:
                            home = i
                            count += 1
                            if count > 1:
                                break
                    if count == 0:
                        return False
                    if count == 1 and dom[home] != bit:
                        dom[home] = bit
                        changed = True
            # Inequality arc consistency.
            for a, b in ineq:
                da = dom[a]
                db = dom[b]
                # Largest value b can take, smallest value a can take.
                hi_b = db.bit_length()
                lo_a = (da & -da).bit_length()
                na = da & less[hi_b]
                nb = db & greater[lo_a]
                if na != da:
                    if na == 0:
                        return False
                    dom[a] = na
                    changed = True
                if nb != db:
                    if nb == 0:
                        return False
                    dom[b] = nb
                    changed = True
        return True

    def search(dom):
        if not propagate(dom):
            return None
        # MRV: branch on the smallest domain with 2+ values.
        best = -1
        best_size = n + 1
        for i in range(n * n):
            size = dom[i].bit_count()
            if 1 < size < best_size:
                best = i
                best_size = size
                if size == 2:
                    break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            solved = search(child)
            if solved is not None:
                return solved
        return None

    solved = search(dom)
    return [d.bit_length() for d in solved]


def solve_batch(data):
    """Solve every puzzle in one input blob; return output lines."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineq.append((r1 * n + c1, r2 * n + c2))
        grid = solve_puzzle(n, givens, ineq)
        for r in range(n):
            out.append(" ".join(str(x) for x in grid[r * n:(r + 1) * n]))
    return out


def output_dir():
    """The grader's output folder, never created or deleted here."""
    from_env = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if from_env and os.path.isdir(from_env):
        return from_env
    if os.path.isdir("/output"):
        return "/output"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "output")


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    cases = []
    if os.path.isdir(input_dir):
        cases = sorted(f for f in os.listdir(input_dir)
                       if f.endswith(".in"))
    if cases:
        out_dir = output_dir()
        for name in cases:
            with open(os.path.join(input_dir, name), "rb") as fh:
                lines = solve_batch(fh.read())
            target = os.path.join(out_dir, name[:-3] + ".out")
            with open(target, "w") as fh:
                fh.write("\n".join(lines) + "\n")
    else:
        lines = solve_batch(sys.stdin.buffer.read())
        sys.stdout.write("\n".join(lines) + ("\n" if lines else ""))


if __name__ == "__main__":
    main()
