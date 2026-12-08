"""Map generation for the full-run environment, mirroring MapGenerator.

Rules (from decompiled source):
  - 15 rows (y=0..14) x 7 columns + Boss at virtual y=15
  - Only adjacent rows connect, x moves -1/0/+1
  - Row 0 = MonsterRoom, Row 8 = TreasureRoom, Row 14 = RestRoom (fixed)
  - Remaining nodes assigned: shop 5%, rest 12%, event 22%, elite 8%, rest monsters
  - Rest/Elite not in rows <= 4; Rest not in row >= 13
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class RoomType(Enum):
    MONSTER = 0
    ELITE = 1
    REST = 2
    TREASURE = 3
    SHOP = 4
    EVENT = 5
    BOSS = 6


@dataclass
class MapNode:
    x: int
    y: int
    room_type: RoomType = RoomType.MONSTER
    reachable: bool = False
    taken: bool = False
    parents: List[int] = field(default_factory=list)  # indices of parent nodes
    children: List[int] = field(default_factory=list)  # indices of child nodes

    @property
    def is_boss(self) -> bool:
        return self.room_type == RoomType.BOSS


class Map:
    """A generated map: list of nodes + adjacency."""

    def __init__(self):
        self.nodes: List[MapNode] = []
        self.height = 15
        self.width = 7
        self._index: Dict[Tuple[int, int], int] = {}

    def idx(self, x: int, y: int) -> int:
        return self._index[(x, y)]

    def node(self, x: int, y: int) -> MapNode:
        return self.nodes[self.idx(x, y)]

    def add_node(self, x: int, y: int, room_type: RoomType = RoomType.MONSTER) -> MapNode:
        n = MapNode(x=x, y=y, room_type=room_type)
        self._index[(x, y)] = len(self.nodes)
        self.nodes.append(n)
        return n

    def connect(self, parent: MapNode, child: MapNode) -> None:
        if parent.x >= 0:
            parent.children.append(self.idx(child.x, child.y))
        child.parents.append(self.idx(parent.x, parent.y))

    def column_nodes(self, y: int) -> List[MapNode]:
        return [n for n in self.nodes if n.y == y and n.x >= 0]

    def get_room(self, x: int, y: int) -> MapNode:
        for n in self.nodes:
            if n.x == x and n.y == y:
                return n
        raise KeyError(f"no node at ({x},{y})")

    def start_nodes(self) -> List[MapNode]:
        return [n for n in self.nodes if n.y == 0 and n.x >= 0]

    def boss_node(self) -> MapNode:
        for n in self.nodes:
            if n.room_type == RoomType.BOSS:
                return n
        raise KeyError("no boss node")


def generate_map(seed: Optional[int] = None, elite_multiplier: float = 1.0) -> Map:
    """Generate a complete dungeon map with room types assigned."""
    rng = random.Random(seed)
    m = Map()

    # ---- create nodes (15 rows x 7 cols) ----
    for y in range(15):
        for x in range(7):
            m.add_node(x, y)
    # boss virtual node at y=15
    m.add_node(-1, 15, RoomType.BOSS)

    # ---- create paths: 6 paths from row 0 ----
    first_start = rng.randrange(7)
    starts = [first_start]
    for _ in range(6 - 1):
        s = rng.randrange(7)
        while s == first_start:
            s = rng.randrange(7)
        starts.append(s)
    # ensure we have up to 6 distinct-ish starts
    for s in starts:
        _create_path(m, s, rng)

    # filter redundant edges in row 0 (already handled by parents set)
    # ---- assign room types ----
    _assign_room_types(m, rng, elite_multiplier)

    # ---- compute reachability from row 0 ----
    _compute_reachable(m)
    return m


def _create_path(m: Map, start_x: int, rng: random.Random) -> None:
    """Create one path from (start_x, 0) up to the boss."""
    cur_x = start_x
    cur_y = 0
    for y in range(1, 15):
        # move x by -1/0/+1, clamped at edges
        lo = 0 if cur_x == 0 else cur_x - 1
        hi = 6 if cur_x == 6 else cur_x + 1
        new_x = rng.randint(lo, hi)
        parent = m.node(cur_x, cur_y)
        child = m.node(new_x, y)
        m.connect(parent, child)
        cur_x = new_x
        cur_y = y
    # final edge to boss
    parent = m.node(cur_x, cur_y)
    boss = m.boss_node()
    m.connect(parent, boss)


def _assign_room_types(m: Map, rng: random.Random, elite_multiplier: float = 1.0) -> None:
    """Assign room types per the dungeon's probabilities."""
    # count nodes that have edges and aren't the boss
    edge_nodes = [n for n in m.nodes if (n.children or n.parents) and n.y >= 0 and n.x >= 0]
    # fixed rows
    for y in range(15):
        for x in range(7):
            n = m.node(x, y)
            if y == 0:
                n.room_type = RoomType.MONSTER
            elif y == 8:
                n.room_type = RoomType.TREASURE
            elif y == 14:
                n.room_type = RoomType.REST
            else:
                n.room_type = RoomType.MONSTER  # default, redistributed below

    # Build room list for non-fixed rows
    # Count assignable nodes (y not in 0,8,14)
    assignable = [n for n in edge_nodes if n.y not in (0, 8, 14)]
    count = len(assignable)
    shop_count = round(count * 0.05)
    rest_count = round(count * 0.12)
    event_count = round(count * 0.22)
    elite_count = round(count * 0.08 * elite_multiplier)

    room_types = []
    room_types += [RoomType.SHOP] * shop_count
    room_types += [RoomType.REST] * rest_count
    room_types += [RoomType.EVENT] * event_count
    room_types += [RoomType.ELITE] * elite_count
    # fill the rest with MONSTER (adjust for overshoot)
    while len(room_types) < count:
        room_types.append(RoomType.MONSTER)
    room_types = room_types[:count]
    rng.shuffle(room_types)

    # assign to assignable nodes (respecting constraints)
    idx = 0
    for n in sorted(assignable, key=lambda n: (n.y, n.x)):
        if idx >= len(room_types):
            break
        t = room_types[idx]
        # constraints
        if t == RoomType.REST and n.y <= 4:
            t = RoomType.MONSTER
        elif t == RoomType.ELITE and n.y <= 4:
            t = RoomType.MONSTER
        n.room_type = t
        idx += 1


def _compute_reachable(m: Map) -> None:
    """Mark reachable nodes by BFS from row 0.

    Only row-0 nodes that actually start a path (have children) are seeds;
    isolated row-0 nodes (no path built from them) stay unreachable so the
    agent can never walk into a dead-end.
    """
    for n in m.nodes:
        n.reachable = False
    queue = [n for n in m.nodes if n.y == 0 and n.x >= 0 and n.children]
    for n in queue:
        n.reachable = True
    while queue:
        n = queue.pop(0)
        for ci in n.children:
            child = m.nodes[ci]
            if not child.reachable:
                child.reachable = True
                queue.append(child)


def path_from(m: Map, start_x: int) -> List[MapNode]:
    """Return the path nodes from a start node to the boss (for testing)."""
    path = []
    n = m.node(start_x, 0)
    seen = set()
    while n is not None and n.x >= 0 and id(n) not in seen:
        seen.add(id(n))
        path.append(n)
        if not n.children:
            break
        n = m.nodes[n.children[0]]
    # add boss
    if path:
        path.append(m.boss_node())
    return path
