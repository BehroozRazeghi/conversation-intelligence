# SPDX-License-Identifier: Apache-2.0
"""Minimum-cost assignment (Hungarian algorithm, O(n^3)); used to map hypothesis speakers to reference speakers."""
from __future__ import annotations


def assign(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Pairs (row, column) that minimise the total cost. Works for rectangular matrices."""
    n_rows, n_cols = len(cost), len(cost[0]) if cost else 0
    if not n_rows or not n_cols:
        return []
    if n_rows > n_cols:                                   # algorithm below needs rows <= columns
        flipped = assign([[cost[r][c] for r in range(n_rows)] for c in range(n_cols)])
        return sorted((r, c) for c, r in flipped)
    inf = float('inf')
    u, v = [0.0] * (n_rows + 1), [0.0] * (n_cols + 1)
    match, way = [0] * (n_cols + 1), [0] * (n_cols + 1)
    for i in range(1, n_rows + 1):
        match[0] = i
        j0, minv, used = 0, [inf] * (n_cols + 1), [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], inf, 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n_cols + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            match[j0] = match[way[j0]]
            j0 = way[j0]
    return sorted((match[j] - 1, j - 1) for j in range(1, n_cols + 1) if match[j])
