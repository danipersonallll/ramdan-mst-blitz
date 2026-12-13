"""Minimum Spanning Tree Blitz - fastest correct solver.

Reads /input/input.txt, writes /output/output.txt.
Input:  first line "n m", then m lines "u v w" (nodes 0-indexed).
Output: total weight of the minimum spanning forest, as one integer.

Approach: Kruskal, with every bulk step pushed into C-level loops.
  * Parsing: ``list(map(int, data.split()))`` tokenises and converts
    in C; strided slices split the flat int list into u/v/w columns
    in C. No per-edge Python loop is spent on parsing.
  * Sorting: instead of building and sorting (w, u, v) tuples,
    sort edge *indices* with ``idx.sort(key=ws.__getitem__)``.
    CPython's key-sort decorates each index with its weight once
    and compares plain ints in C; locally this measured ~2x faster
    end-to-end than tuple sort on 500k-edge graphs, and it also
    avoids allocating a tuple per edge.
  * Union-find with path halving + union by size, inlined in the
    Kruskal loop with local-variable binding, early exit once
    n-1 edges are taken (a spanning tree is complete; remaining
    edges cannot improve it). For a disconnected graph the loop
    simply exhausts the edges, yielding the minimum spanning
    forest weight.
  * Self-loops are skipped by the same-root check (u == v implies
    same root), parallel edges and negative weights are handled
    naturally by sorting, and n <= 1 / m == 0 yield 0.

Kruskal was chosen over Prim+heap: with unknown density, Prim
pushes O(m) heap entries through Python-level heapq calls, while
Kruskal's dominant costs (parse, column split, sort) all run in C;
only the union-find scan is Python-level, and it stops early.
"""

import os


def solve() -> None:
    with open("/input/input.txt", "rb") as f:
        data = f.read()

    total = 0

    if data:
        ints = list(map(int, data.split()))
        if len(ints) >= 2:
            n = ints[0]
            # m = ints[1] is not needed: columns come from strided
            # slices, so the actual token count is authoritative
            # (also tolerates stray trailing whitespace).
            if n > 1 and len(ints) > 2:
                us = ints[2::3]
                vs = ints[3::3]
                ws = ints[4::3]
                del ints, data

                idx = list(range(len(ws)))
                idx.sort(key=ws.__getitem__)

                parent = list(range(n))
                size = [1] * n
                need = n - 1  # edges in a spanning tree
                taken = 0

                for i in idx:
                    # find(us[i]) with path halving
                    ru = us[i]
                    while parent[ru] != ru:
                        parent[ru] = parent[parent[ru]]
                        ru = parent[ru]
                    # find(vs[i]) with path halving
                    rv = vs[i]
                    while parent[rv] != rv:
                        parent[rv] = parent[parent[rv]]
                        rv = parent[rv]

                    if ru != rv:
                        # union by size: attach smaller under larger
                        if size[ru] < size[rv]:
                            ru, rv = rv, ru
                        parent[rv] = ru
                        size[ru] += size[rv]
                        total += ws[i]
                        taken += 1
                        if taken == need:
                            break

    try:
        os.makedirs("/output", exist_ok=True)
    except OSError:
        pass
    with open("/output/output.txt", "w") as f:
        f.write(str(total))


if __name__ == "__main__":
    solve()
