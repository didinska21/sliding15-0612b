# sliding15-0612b

Exact solver for the 4x4 sliding 15-puzzle: given one or more boards, it
prints the minimum number of single-tile slides needed to reach the solved
board, one answer per board, in input order.

[![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/c/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/didinska21/sliding15-0612b/rank.svg)](https://make.fun/c/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/didinska21/sliding15-0612b/reward.svg)](https://make.fun/c/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

## How it works

The solver is an exact A* search guided by disjoint additive pattern
databases (PDBs). The fifteen tiles are split into groups that share no
tile. For each group a table, built beforehand by a 0-1 BFS over the
abstract space of that group's tiles plus the blank, records the fewest
moves of that group's own tiles needed to bring them home; moves of other
tiles cost zero in that group's abstraction. Because every slide moves
exactly one tile, the group values of a partition add up to an admissible
lower bound on the true distance, and the search only stops when the
solved board is taken from the frontier, so every printed number is the
proven minimum.

Three partitions are used, each splitting the tiles into three five-tile
groups, arranged so the partitions cut across each other: two-by-two
blocks, horizontal bands and vertical bands. The heuristic is the
maximum of the three partition sums. On the public practice files this
keeps the search near a hundred thousand expanded boards per file of
10-13 boards, and a whole file solves in roughly a second of wall time
locally, table loading included.

Tables are stored as residuals over the group's Manhattan distance,
nibble-packed, compressed with LZMA and written as base64 text in
`table.txt` (16 long lines). At run time they are unpacked once into
byte tables. The search keeps each board as a packed 64-bit integer (one
nibble per cell), maintains group indices and residuals incrementally
(one table lookup per partition for the moved tile's group), and orders
the frontier in buckets by `f = g + h`, breaking ties toward smaller
`h`.

## Input and output

In the grading harness the program reads the single file in `/input` and
writes the answers to `/output/<id>.out`. For local use it falls back to
standard input and standard output:

```sh
python3 main.py < sample.txt
```

A file holds 1 to 14 boards back to back, each four lines of four
space-separated integers (`0` is the blank), and the answer file holds one
integer per line in the same order.

## Regenerating the tables

```sh
python3 tools/gen_tables.py
```

This rebuilds `table.txt` from scratch. It is a one-time offline step;
the solver itself only reads the finished table.

## License

MIT — see `LICENSE`.
