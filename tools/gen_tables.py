#!/usr/bin/env python3
"""Build table.txt: disjoint additive pattern databases for the 15-puzzle.

For every group of tiles in PARTITIONS this runs a 0-1 BFS over the
abstract space (positions of the group's tiles plus the blank). Sliding a
tile of the group costs 1; sliding any other tile only moves the blank and
costs 0. The distance of an abstract state is therefore the fewest moves
of the group's own tiles that bring them home. Collapsing each tile
configuration over all blank positions (taking the minimum) gives a value
that depends only on where the group's tiles stand, and the values of the
disjoint groups of one partition add up to an admissible heuristic.

What is stored per configuration is the residual over the group's
Manhattan distance, capped at 15 so it fits a nibble. Groups are indexed
by a plain base-16 index (one nibble per tile position). All packed
tables are concatenated, compressed with LZMA and written as base64
text, wrapped to at most sixteen long lines.

This is an offline step: each five-tile group explores millions of
abstract states and takes well under a minute. The solver only reads
the finished table.txt.
"""

import base64
import lzma
import os
import time
from collections import deque

# Partitions of the fifteen tiles into disjoint groups. The heuristic is
# the maximum, over partitions, of the sum of group values.
PARTITIONS = [
    [(1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)],
    [(1, 2, 3, 4, 8), (5, 6, 7, 11, 12), (9, 10, 13, 14, 15)],
    [(4, 8, 12, 15, 14), (3, 7, 11, 10, 6), (1, 2, 5, 9, 13)],
]

NEIGHBORS = []
for _p in range(16):
    _r, _c = divmod(_p, 4)
    _ns = []
    if _r > 0:
        _ns.append(_p - 4)
    if _r < 3:
        _ns.append(_p + 4)
    if _c > 0:
        _ns.append(_p - 1)
    if _c < 3:
        _ns.append(_p + 1)
    NEIGHBORS.append(tuple(_ns))


def abstract_distances(tiles):
    """0-1 BFS distances for (group tile positions, blank), base-16 coded."""
    k = len(tiles)
    dist = bytearray(b"\xff" * (1 << (4 * (k + 1))))
    home = [t - 1 for t in tiles]
    base = 0
    for i, h in enumerate(home):
        base |= h << (4 * i)
    queue = deque()
    for blank in range(16):
        if blank in home:
            continue
        code = base | (blank << (4 * k))
        dist[code] = 0
        queue.append(code)
    shifts = [4 * i for i in range(k)]
    blank_shift = 4 * k
    while queue:
        code = queue.popleft()
        d = dist[code]
        blank = (code >> blank_shift) & 15
        pos = tuple((code >> s) & 15 for s in shifts)
        for nb in NEIGHBORS[blank]:
            if nb in pos:
                i = pos.index(nb)
                nxt = code + ((blank - nb) << shifts[i]) + ((nb - blank) << blank_shift)
                if d + 1 < dist[nxt]:
                    dist[nxt] = d + 1
                    queue.append(nxt)
            else:
                nxt = code + ((nb - blank) << blank_shift)
                if d < dist[nxt]:
                    dist[nxt] = d
                    queue.appendleft(nxt)
    return dist


def collapsed_residuals(tiles):
    """Residual (PDB value minus group Manhattan) per tile configuration.

    Configurations come back in base-16 index order. Invalid ones (two
    tiles on one cell) keep residual zero and are never queried.
    """
    k = len(tiles)
    dist = abstract_distances(tiles)
    blank_shift = 4 * k
    # Minimum over the blank position, one slice of the distance array
    # per blank cell.
    collapsed = bytes(
        map(min, *[bytes(dist[b << blank_shift:(b + 1) << blank_shift])
                   for b in range(16)])
    )
    del dist
    manhattan = [
        [abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4) for p in range(16)]
        for t in tiles
    ]
    residuals = bytearray(1 << (4 * k))
    shifts = [4 * i for i in range(k)]
    for code in range(1 << (4 * k)):
        value = collapsed[code]
        if value == 255:
            continue
        pos = [(code >> s) & 15 for s in shifts]
        if len(set(pos)) < k:
            continue
        r = value - sum(manhattan[i][pos[i]] for i in range(k))
        residuals[code] = r if r < 15 else 15
    return residuals


def pack_nibbles(residuals):
    return bytes((a << 4) | b for a, b in zip(residuals[0::2], residuals[1::2]))


def main():
    started = time.time()
    packed_parts = []
    for partition in PARTITIONS:
        for tiles in partition:
            t0 = time.time()
            packed = pack_nibbles(collapsed_residuals(tiles))
            packed_parts.append(packed)
            print(tiles, len(packed), "packed bytes in",
                  round(time.time() - t0, 1), "s", flush=True)
    blob = b"".join(packed_parts)
    encoded = base64.b64encode(lzma.compress(blob, preset=9)).decode("ascii")
    width = (len(encoded) + 15) // 16
    lines = [encoded[i:i + width] for i in range(0, len(encoded), width)]
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "table.txt")
    with open(out_path, "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")
    print("table.txt:", len(encoded), "base64 chars in", len(lines),
          "lines;", round(time.time() - started, 1), "s total")


if __name__ == "__main__":
    main()
