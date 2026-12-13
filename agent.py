import heapq
import random


class ArchiveRobotAgent:
    """Agjent me sensorë me zhurmë dhe rishikim shtegu me A* për transportin e dosjeve."""

    def __init__(self, rows=6, cols=6, obstacles=None, noise_prob=0.05, seed=42):
        self.rows = rows
        self.cols = cols
        self.true_obstacles = set(obstacles or [(1, 2), (2, 2), (3, 4)])
        self.known_obstacles = set()
        self.noise_prob = noise_prob
        self.rng = random.Random(seed)

    def manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def sense(self, pos, radius=2):
        readings = {}
        for r in range(max(0, pos[0] - radius), min(self.rows, pos[0] + radius + 1)):
            for c in range(max(0, pos[1] - radius), min(self.cols, pos[1] + radius + 1)):
                if self.manhattan(pos, (r, c)) <= radius:
                    blocked = (r, c) in self.true_obstacles
                    if self.manhattan(pos, (r, c)) > 1 and self.rng.random() < self.noise_prob:
                        readings[(r, c)] = not blocked
                    else:
                        readings[(r, c)] = blocked
        return readings

    def astar(self, start, goal):
        pq = [(self.manhattan(start, goal), 0, start, [start])]
        best = {start: 0}
        while pq:
            f, g, curr, path = heapq.heappop(pq)
            if curr == goal:
                return path
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = (curr[0] + dr, curr[1] + dc)
                if 0 <= nxt[0] < self.rows and 0 <= nxt[1] < self.cols and nxt not in self.known_obstacles:
                    if g + 1 < best.get(nxt, 10**9):
                        best[nxt] = g + 1
                        heapq.heappush(pq, (g + 1 + self.manhattan(nxt, goal), g + 1, nxt, path + [nxt]))
        return []

    def simulate(self, start=(0, 0), goal=(5, 5), new_obstacle_at_step=(2, (2, 3))):
        pos = start
        self.known_obstacles.clear()
        steps, replans, trail = 0, 0, [pos]
        while pos != goal and steps < 50:
            if new_obstacle_at_step and steps == new_obstacle_at_step[0]:
                self.true_obstacles.add(new_obstacle_at_step[1])
            for cell, is_blk in self.sense(pos).items():
                if cell != goal:
                    (self.known_obstacles.add if is_blk else self.known_obstacles.discard)(cell)
            path = self.astar(pos, goal)
            if len(path) < 2:
                return {"sukses": False, "hapa": steps, "riplanifikime": replans, "gjurma": trail}
            if steps > 0:
                replans += 1
            if path[1] in self.true_obstacles:
                self.known_obstacles.add(path[1])
                continue
            pos = path[1]
            trail.append(pos)
            steps += 1
        return {"sukses": pos == goal, "hapa": steps, "riplanifikime": replans, "gjurma": trail}