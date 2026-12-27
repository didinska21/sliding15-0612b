#!/usr/bin/env python3
"""Exact 15-puzzle solver: minimum number of single-tile slides.

Method: A* search guided by disjoint additive pattern databases. The
fifteen tiles are split into partitions; inside a partition the groups
share no tile. Each group has a precomputed table (see
tools/gen_tables.py) giving, for every arrangement of that group's tiles,
the fewest moves of the group's own tiles that bring them home, stored as
a residual over the group's Manhattan distance. Summing the group values
of one partition lower-bounds the true distance because every slide moves
exactly one tile, and the heuristic takes the maximum over partitions.
The search stops only when the solved board leaves the frontier, so the
printed number is the proven minimum, never an estimate.

Boards are packed into 64-bit integers (one nibble per cell). Group
indices, residuals and partition sums travel with each frontier node in
packed integers and are updated incrementally: sliding one tile touches
exactly one group per partition, so each move costs one table lookup per
partition. The frontier is ordered by f = g + h, ties toward smaller h.
"""

import base64
import lzma
import os
import sys

# Three partitions of the fifteen tiles into disjoint five-tile groups,
# chosen so the groups of different partitions cut across each other:
# two-by-two blocks, horizontal bands and vertical bands. Groups are
# indexed by a base-16 index (one nibble per tile position); table.txt
# holds the nine group tables in this order.
PARTITIONS = [
    [(1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)],
    [(1, 2, 3, 4, 8), (5, 6, 7, 11, 12), (9, 10, 13, 14, 15)],
    [(4, 8, 12, 15, 14), (3, 7, 11, 10, 6), (1, 2, 5, 9, 13)],
]

GOAL_STATE = sum(t << (4 * (t - 1)) for t in range(1, 16))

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

# Manhattan distance of each tile from home, by cell, and the change in
# that distance when the tile slides from one cell into an adjacent one.
MANHATTAN = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    for _p in range(16):
        MANHATTAN[_t][_p] = abs(_p // 4 - (_t - 1) // 4) + abs(_p % 4 - (_t - 1) % 4)
_HI_NIBBLE = bytes(i >> 4 for i in range(256))
_LO_NIBBLE = bytes(i & 15 for i in range(256))


def load_tables():
    """Read table.txt and unpack every group table to one byte per entry.

    Each of the nine five-tile groups has 16**5 base-16 index entries,
    nibble-packed in the file. The whole blob is expanded in two
    translate passes, then sliced per group.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table.txt")
    with open(path, "rb") as fh:
        encoded = b"".join(fh.read().split())
    blob = lzma.decompress(base64.b64decode(encoded))
    expanded = bytearray(len(blob) * 2)
    expanded[0::2] = blob.translate(_HI_NIBBLE)
    expanded[1::2] = blob.translate(_LO_NIBBLE)
    tables = []
    for gid in range(9):
        start = gid * (1 << 20)
        tables.append(bytes(expanded[start:start + (1 << 20)]))
    return tables


# For each blank cell, the moves out of it: (tile cell, its nibble shift,
# the blank's nibble shift, Manhattan change by tile).
MOVES = []
for _blank in range(16):
    _moves = []
    for _nb in NEIGHBORS[_blank]:
        _moves.append((
            _nb,
            4 * _nb,
            4 * _blank,
            tuple(MANHATTAN[t][_blank] - MANHATTAN[t][_nb] if t else 0
                  for t in range(16)),
        ))
    MOVES.append(tuple(_moves))


def build_tile_info(tables):
    """Per tile, one flat tuple describing its group in each partition.

    Per partition: (field shift of the group index inside the partition's
    packed indices, slot shift inside the group index, combined shift,
    group table, residual shift inside the packed residuals).
    """
    tile_info = [None] * 16
    for pi, partition in enumerate(PARTITIONS):
        for gi, group in enumerate(partition):
            gid = pi * 3 + gi
            for slot, tile in enumerate(group):
                if tile_info[tile] is None:
                    tile_info[tile] = [None] * 3
                tile_info[tile][pi] = (
                    20 * gi,
                    4 * slot,
                    20 * gi + 4 * slot,
                    tables[gid],
                    4 * gid,
                )
    flat = []
    for info in tile_info:
        if info is None:
            flat.append(None)
        else:
            flat.append(tuple(value for part in info for value in part))
    groups = [group for partition in PARTITIONS for group in partition]
    return flat, groups


def solve(board, tile_info, groups, tables):
    """Proven minimum number of slides for one board (list of 16 ints).

    A* over a bucket queue: buckets by f = g + h, inside a bucket stacks
    by h (a bitmask finds the smallest nonempty h). A node carries its
    packed board, a meta integer (blank, g, Manhattan sum, the three
    partition residual sums, previous blank cell), the group indices of
    each partition packed into one integer per partition, and the nine
    group residuals packed four bits each. Sliding a tile updates one
    group per partition, hence one table lookup per partition. The move
    that would slide the same tile straight back is skipped: it recreates
    the parent board at a higher g, which the best-g table would reject
    anyway.
    """
    pos = [0] * 16
    state = 0
    for cell, tile in enumerate(board):
        pos[tile] = cell
        state |= tile << (4 * cell)
    if state == GOAL_STATE:
        return 0
    idxs = [0, 0, 0]
    respack = 0
    residuals = []
    for gid, group in enumerate(groups):
        idx = 0
        for slot, tile in enumerate(group):
            idx |= pos[tile] << (4 * slot)
        idxs[gid // 3] |= idx << (20 * (gid % 3))
        residual = tables[gid][idx]
        residuals.append(residual)
        respack |= residual << (4 * gid)
    ps0 = residuals[0] + residuals[1] + residuals[2]
    ps1 = residuals[3] + residuals[4] + residuals[5]
    ps2 = residuals[6] + residuals[7] + residuals[8]
    md = sum(MANHATTAN[t][pos[t]] for t in range(1, 16))
    h = md + max(ps0, ps1, ps2)
    meta = (pos[0] | (md << 11) | (ps0 << 18) | (ps1 << 24) | (ps2 << 30)
            | (pos[0] << 36))
    buckets = [None] * 160
    masks = [0] * 160
    first = [[] for _ in range(80)]
    first[h].append((state, meta, idxs[0], idxs[1], idxs[2], respack))
    buckets[h] = first
    masks[h] = 1 << h
    best = {state: 0}
    best_get = best.get
    cur = h
    moves = MOVES
    goal = GOAL_STATE
    while True:
        while masks[cur] == 0:
            cur += 1
        mask = masks[cur]
        lsb = mask & -mask
        stack = buckets[cur][lsb.bit_length() - 1]
        state, meta, ix0, ix1, ix2, respack = stack.pop()
        if not stack:
            masks[cur] = mask ^ lsb
        g = (meta >> 4) & 127
        if best_get(state) != g:
            continue
        if state == goal:
            return g
        ng = g + 1
        blank = meta & 15
        md = (meta >> 11) & 127
        p0 = (meta >> 18) & 63
        p1 = (meta >> 24) & 63
        p2 = (meta >> 30) & 63
        prev = (meta >> 36) & 15
        for nb, sh_nb, sh_blank, deltas in moves[blank]:
            if nb == prev:
                continue
            tile = (state >> sh_nb) & 15
            nstate = state ^ (tile << sh_blank) ^ (tile << sh_nb)
            if best_get(nstate, 999) <= ng:
                continue
            d = blank - nb
            nmd = md + deltas[tile]
            (f0, s0, u0, tab0, r0s,
             f1, s1, u1, tab1, r1s,
             f2, s2, u2, tab2, r2s) = tile_info[tile]
            nr0 = tab0[((ix0 >> f0) & 1048575) + (d << s0)]
            old0 = (respack >> r0s) & 15
            nr1 = tab1[((ix1 >> f1) & 1048575) + (d << s1)]
            old1 = (respack >> r1s) & 15
            nr2 = tab2[((ix2 >> f2) & 1048575) + (d << s2)]
            old2 = (respack >> r2s) & 15
            np0 = p0 - old0 + nr0
            np1 = p1 - old1 + nr1
            np2 = p2 - old2 + nr2
            nh = nmd + (np0 if np0 >= np1 and np0 >= np2
                        else (np1 if np1 >= np2 else np2))
            nf = ng + nh
            if nf < cur:
                cur = nf
            best[nstate] = ng
            bucket = buckets[nf]
            if bucket is None:
                bucket = [[] for _ in range(80)]
                buckets[nf] = bucket
            bucket[nh].append((
                nstate,
                nb | (ng << 4) | (nmd << 11) | (np0 << 18) | (np1 << 24)
                | (np2 << 30) | (blank << 36),
                ix0 + (d << u0),
                ix1 + (d << u1),
                ix2 + (d << u2),
                respack + ((nr0 - old0) << r0s) + ((nr1 - old1) << r1s)
                + ((nr2 - old2) << r2s),
            ))
            masks[nf] |= 1 << nh


def read_input():
    """Return (raw bytes, output path or None for stdout)."""
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    files = [n for n in names if os.path.isfile(os.path.join("/input", n))]
    if files:
        name = files[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        stem = name[:-3] if name.endswith(".in") else name
        return data, os.path.join("/output", stem + ".out")
    return sys.stdin.buffer.read(), None


def main():
    data, out_path = read_input()
    numbers = list(map(int, data.split()))
    boards = [numbers[i:i + 16] for i in range(0, len(numbers) - 15, 16)]
    if not boards:
        answers = []
    elif all(board == list(range(1, 16)) + [0] for board in boards):
        answers = [0] * len(boards)
    else:
        tables = load_tables()
        tile_info, groups = build_tile_info(tables)
        answers = [solve(board, tile_info, groups, tables) for board in boards]
    text = "".join("%d\n" % answer for answer in answers)
    if out_path is None:
        sys.stdout.write(text)
    else:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
