import heapq
import time
from collections import deque


def bfs_search(graph, start, goal):
    t0 = time.perf_counter()
    if start == goal:
        return {"alg": "BFS", "path": [start], "cost": 0.0, "expanded": 1, "ms": 0.0}
    queue = deque([(start, [start], 0.0)])
    visited = {start}
    expanded = 0
    while queue:
        curr, path, cost = queue.popleft()
        expanded += 1
        for nxt, w in graph.get(curr, {}).items():
            if nxt == goal:
                return {"alg": "BFS", "path": path + [nxt], "cost": cost + w, "expanded": expanded, "ms": (time.perf_counter() - t0) * 1000}
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt], cost + w))
    return {"alg": "BFS", "path": [], "cost": float("inf"), "expanded": expanded, "ms": (time.perf_counter() - t0) * 1000}


def ucs_search(graph, start, goal):
    t0 = time.perf_counter()
    pq = [(0.0, start, [start])]
    best = {start: 0.0}
    expanded = 0
    while pq:
        cost, curr, path = heapq.heappop(pq)
        if cost > best.get(curr, float("inf")):
            continue
        expanded += 1
        if curr == goal:
            return {"alg": "UCS", "path": path, "cost": cost, "expanded": expanded, "ms": (time.perf_counter() - t0) * 1000}
        for nxt, w in graph.get(curr, {}).items():
            nc = cost + w
            if nc < best.get(nxt, float("inf")):
                best[nxt] = nc
                heapq.heappush(pq, (nc, nxt, path + [nxt]))
    return {"alg": "UCS", "path": [], "cost": float("inf"), "expanded": expanded, "ms": (time.perf_counter() - t0) * 1000}


def astar_search(graph, start, goal, coords):
    t0 = time.perf_counter()
    def h(a, b):
        return ((coords[a][0] - coords[b][0]) ** 2 + (coords[a][1] - coords[b][1]) ** 2) ** 0.5

    pq = [(h(start, goal), 0.0, start, [start])]
    best = {start: 0.0}
    expanded = 0
    while pq:
        f, g, curr, path = heapq.heappop(pq)
        if g > best.get(curr, float("inf")):
            continue
        expanded += 1
        if curr == goal:
            return {"alg": "A*", "path": path, "cost": g, "expanded": expanded, "ms": (time.perf_counter() - t0) * 1000}
        for nxt, w in graph.get(curr, {}).items():
            ng = g + w
            if ng < best.get(nxt, float("inf")):
                best[nxt] = ng
                heapq.heappush(pq, (ng + h(nxt, goal), ng, nxt, path + [nxt]))
    return {"alg": "A*", "path": [], "cost": float("inf"), "expanded": expanded, "ms": (time.perf_counter() - t0) * 1000}


def get_bank_network():
    coords = {
        "Dega_Qender": (0.0, 0.0),
        "Dega_Ulpiana": (2.0, 1.0),
        "Dega_Dardania": (1.0, 4.0),
        "Zyra_Kredive": (4.0, 3.0),
        "Arkiva_Qendrore": (7.0, 5.0),
        "Dega_Fushe_Kosove": (5.0, 0.5),
    }
    edges = [
        ("Dega_Qender", "Dega_Ulpiana", 2.5),
        ("Dega_Qender", "Dega_Dardania", 4.5),
        ("Dega_Ulpiana", "Zyra_Kredive", 3.0),
        ("Dega_Ulpiana", "Dega_Fushe_Kosove", 3.2),
        ("Dega_Dardania", "Zyra_Kredive", 3.5),
        ("Zyra_Kredive", "Arkiva_Qendrore", 4.0),
        ("Dega_Fushe_Kosove", "Arkiva_Qendrore", 6.5),
    ]
    graph = {n: {} for n in coords}
    for u, v, w in edges:
        graph[u][v] = w
        graph[v][u] = w
    return graph, coords