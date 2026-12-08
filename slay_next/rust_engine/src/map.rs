// Procedural Dungeon Map Generator in pure Rust (Strictly aligned with Slay the Spire MapGenerator).

use rand::RngCore;
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomType {
    Monster,
    Elite,
    Rest,
    Shop,
    Event,
    Treasure,
    Boss,
}

#[derive(Debug, Clone)]
pub struct MapNode {
    pub idx: usize,
    pub x: usize,
    pub y: usize,
    pub room_type: RoomType,
    pub children: Vec<usize>,
    pub parents: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct DungeonMap {
    pub nodes: Vec<MapNode>,
    pub width: usize,
    pub height: usize,
    pub boss_node_idx: usize,
}

impl DungeonMap {
    /// `height` = number of combat rows before the boss node. Act 1 uses the
    /// classic 15; acts 2 and 3 use 16 because the real game's `floorNum` keeps
    /// advancing through the inter-act transition room, so the Act-2 boss lands
    /// on floor 33 and the Act-3 boss on floor 50 (audit §1.3, measured over
    /// 5,953 real obs dumps). `AbstractDungeon.MAP_HEIGHT` is 15 for every act —
    /// the extra floor is the transition room, which the sim does not model; it
    /// only bumps the row count so the boss FLOOR matches.
    pub fn generate(rng: &mut Xoshiro256PlusPlus, height: usize) -> Self {
        Self::generate_with_ascension(rng, height, 0)
    }

    pub fn generate_with_ascension(rng: &mut Xoshiro256PlusPlus, height: usize, ascension_level: u8) -> Self {
        let width = 7;
        let mut nodes = Vec::with_capacity(height * width + 1);

        // 1. Create flat grid of nodes
        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                nodes.push(MapNode {
                    idx,
                    x,
                    y,
                    room_type: RoomType::Monster,
                    children: Vec::with_capacity(3),
                    parents: Vec::with_capacity(3),
                });
            }
        }

        // Boss node sits on the virtual row just past the last combat row.
        let boss_idx = nodes.len();
        nodes.push(MapNode {
            idx: boss_idx,
            x: 3,
            y: height,
            room_type: RoomType::Boss,
            children: Vec::new(),
            parents: Vec::with_capacity(7),
        });

        // 2. Generate 6 random non-overlapping / merging paths from row 0 to the last row
        let num_paths = 6;
        for _ in 0..num_paths {
            let mut curr_x = (rng.next_u32() as usize) % width;
            for y in 0..(height - 1) {
                let curr_idx = y * width + curr_x;
                // Choose next x (-1, 0, +1)
                let mut candidates = vec![curr_x];
                if curr_x > 0 {
                    candidates.push(curr_x - 1);
                }
                if curr_x + 1 < width {
                    candidates.push(curr_x + 1);
                }
                let next_x = candidates[(rng.next_u32() as usize) % candidates.len()];
                let next_idx = (y + 1) * width + next_x;

                if !nodes[curr_idx].children.contains(&next_idx) {
                    nodes[curr_idx].children.push(next_idx);
                }
                if !nodes[next_idx].parents.contains(&curr_idx) {
                    nodes[next_idx].parents.push(curr_idx);
                }
                curr_x = next_x;
            }
            // Connect the last combat row to the Boss node
            let final_row_idx = (height - 1) * width + curr_x;
            if !nodes[final_row_idx].children.contains(&boss_idx) {
                nodes[final_row_idx].children.push(boss_idx);
            }
            if !nodes[boss_idx].parents.contains(&final_row_idx) {
                nodes[boss_idx].parents.push(final_row_idx);
            }
        }

        // 3. Assign Room Types using the canonical RoomTypeAssigner (decompiled AbstractDungeon.java:505-512 & RoomTypeAssigner.java)
        // Row 0 is 100% Monster (RoomTypeAssigner.assignRowAsRoomType(map.get(0), MonsterRoom.class))
        // Row 8 is 100% Treasure (RoomTypeAssigner.assignRowAsRoomType(map.get(8), TreasureRoom.class))
        // Row height-1 is 100% Rest (RoomTypeAssigner.assignRowAsRoomType(map.get(map.size() - 1), RestRoom.class))
        // Track explicitly assigned nodes separately so pre-populated Monster
        // placeholders on unassigned rows never fail ruleSiblingMatches.
        let mut assigned = vec![false; nodes.len()];
        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                if y == 0 {
                    nodes[idx].room_type = RoomType::Monster;
                    assigned[idx] = true;
                } else if y == 8 {
                    nodes[idx].room_type = RoomType::Treasure;
                    assigned[idx] = true;
                } else if y == height - 1 {
                    nodes[idx].room_type = RoomType::Rest;
                    assigned[idx] = true;
                }
            }
        }
        assigned[boss_idx] = true;

        // Middle rows: quota-based assignment over connected nodes (RoomTypeAssigner.distributeRoomsAcrossMap).
        let eligible: Vec<usize> = (1..height - 1)
            .flat_map(|y| (0..width).map(move |x| y * width + x))
            .filter(|&idx| idx / width != 8 && !nodes[idx].parents.is_empty() && !nodes[idx].children.is_empty())
            .collect();

        let n = eligible.len();
        let round_quota = |c: f32| -> usize { (n as f32 * c).round() as usize };
        let shop_q = round_quota(0.05);
        let rest_q = round_quota(0.12);
        let event_q = round_quota(0.22);
        let elite_q = if ascension_level >= 1 {
            (n as f32 * 0.08 * 1.6).round() as usize
        } else {
            round_quota(0.08)
        };

        // Build room pool matching AbstractDungeon.generateRoomTypes
        let mut room_pool: Vec<RoomType> = Vec::with_capacity(n);
        for _ in 0..shop_q { room_pool.push(RoomType::Shop); }
        for _ in 0..rest_q { room_pool.push(RoomType::Rest); }
        for _ in 0..elite_q { room_pool.push(RoomType::Elite); }
        for _ in 0..event_q { room_pool.push(RoomType::Event); }
        while room_pool.len() < n { room_pool.push(RoomType::Monster); }

        // Collections.shuffle(roomList, rng.random)
        for i in (1..room_pool.len()).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            room_pool.swap(i, j);
        }

        // RoomTypeAssigner rules (decompiled RoomTypeAssigner.java:80-120):
        // 1. ruleAssignableToRow:
        //    Rest and Elite CANNOT be assigned to y <= 4 (rows 0, 1, 2, 3, 4, floors 1-5).
        //    Rest CANNOT be assigned to y >= height - 2 (row 13 / floor 14).
        // 2. ruleParentMatches:
        //    Rest, Treasure, Shop, Elite cannot match any parent's room type.
        // 3. ruleSiblingMatches:
        //    Siblings (children of same parent) cannot have the same assigned room type.
        for y in 1..height - 1 {
            if y == 8 { continue; }
            for x in 0..width {
                let idx = y * width + x;
                if nodes[idx].parents.is_empty() || nodes[idx].children.is_empty() {
                    continue;
                }

                // Find next room in room_pool according to rules
                let mut chosen_pos = None;
                for (p, &room) in room_pool.iter().enumerate() {
                    // ruleAssignableToRow (n.y <= 4: no Rest, no Elite; n.y >= height-2: no Rest)
                    if y <= 4 && (room == RoomType::Rest || room == RoomType::Elite) {
                        continue;
                    }
                    if y >= height - 2 && room == RoomType::Rest {
                        continue;
                    }

                    // ruleParentMatches (Rest, Treasure, Shop, Elite cannot equal parent room)
                    if room == RoomType::Rest || room == RoomType::Elite || room == RoomType::Shop || room == RoomType::Treasure {
                        if nodes[idx].parents.iter().any(|&pid| assigned[pid] && nodes[pid].room_type == room) {
                            continue;
                        }
                    }

                    // ruleSiblingMatches (siblings sharing parent cannot have duplicate assigned room)
                    let mut sibling_conflict = false;
                    for &pid in &nodes[idx].parents {
                        for &cid in &nodes[pid].children {
                            if cid != idx && assigned[cid] && nodes[cid].room_type == room {
                                sibling_conflict = true;
                                break;
                            }
                        }
                        if sibling_conflict { break; }
                    }
                    if sibling_conflict {
                        continue;
                    }

                    chosen_pos = Some(p);
                    break;
                }

                if let Some(pos) = chosen_pos {
                    nodes[idx].room_type = room_pool.remove(pos);
                } else {
                    // Fallback to MonsterRoom (lastMinuteNodeChecker in RoomTypeAssigner.java:108)
                    nodes[idx].room_type = RoomType::Monster;
                }
                assigned[idx] = true;
            }
        }

        Self {
            nodes,
            width,
            height,
            boss_node_idx: boss_idx,
        }
    }

    pub fn get_start_nodes(&self) -> Vec<usize> {
        self.nodes[0..self.width]
            .iter()
            .filter(|n| !n.children.is_empty())
            .map(|n| n.idx)
            .collect()
    }

    pub fn get_next_nodes(&self, current_idx: usize) -> Vec<usize> {
        if current_idx < self.nodes.len() {
            self.nodes[current_idx].children.clone()
        } else {
            Vec::new()
        }
    }

    pub fn compute_reachability(&self, start_idx: usize) -> ReachabilityStats {
        if start_idx >= self.nodes.len() {
            return ReachabilityStats::default();
        }
        let mut visited = vec![false; self.nodes.len()];
        let mut queue = std::collections::VecDeque::new();
        visited[start_idx] = true;
        queue.push_back(start_idx);

        let mut stats = ReachabilityStats::default();

        while let Some(curr) = queue.pop_front() {
            let node = &self.nodes[curr];
            match node.room_type {
                RoomType::Elite => stats.elites += 1,
                RoomType::Rest => stats.rests += 1,
                RoomType::Shop => stats.shops += 1,
                RoomType::Monster => stats.monsters += 1,
                RoomType::Event => stats.events += 1,
                _ => {}
            }
            for &child in &node.children {
                if child < self.nodes.len() && !visited[child] {
                    visited[child] = true;
                    queue.push_back(child);
                }
            }
        }

        let mut paths = vec![0usize; self.nodes.len()];
        paths[start_idx] = 1;
        let start_y = self.nodes[start_idx].y;
        for y in start_y..=self.height {
            for x in 0..self.width {
                let idx = y * self.width + x;
                if idx < self.nodes.len() && paths[idx] > 0 {
                    let p = paths[idx];
                    for &c in &self.nodes[idx].children {
                        if c < self.nodes.len() {
                            paths[c] = paths[c].saturating_add(p);
                        }
                    }
                }
            }
        }
        stats.path_count = paths[self.boss_node_idx];
        stats
    }

    /// Resolution 3: Pure DAG topological reachability features (Zero-bias graph facts):
    /// [0]: min_elites_ahead / 5.0
    /// [1]: max_elites_ahead / 5.0
    /// [2]: floors_to_next_shop / 15.0
    /// [3]: floors_to_next_rest / 15.0
    /// [4]: reachable_shops / 4.0
    /// [5]: reachable_rests / 4.0
    pub fn compute_dag_features(&self, start_idx: usize) -> [f32; 6] {
        if start_idx >= self.nodes.len() {
            return [0.0; 6];
        }

        let n = self.nodes.len();
        let mut visited = vec![false; n];
        let mut queue = std::collections::VecDeque::new();
        visited[start_idx] = true;
        queue.push_back(start_idx);

        let start_y = self.nodes[start_idx].y;
        let mut reachable_shops = 0usize;
        let mut reachable_rests = 0usize;
        let mut min_shop_dist = 15usize;
        let mut min_rest_dist = 15usize;

        while let Some(curr) = queue.pop_front() {
            let node = &self.nodes[curr];
            if curr != self.boss_node_idx {
                let dist = node.y.saturating_sub(start_y);
                if node.room_type == RoomType::Shop {
                    reachable_shops += 1;
                    if dist < min_shop_dist {
                        min_shop_dist = dist;
                    }
                } else if node.room_type == RoomType::Rest {
                    reachable_rests += 1;
                    if dist < min_rest_dist {
                        min_rest_dist = dist;
                    }
                }
            }
            for &child in &node.children {
                if child < n && !visited[child] {
                    visited[child] = true;
                    queue.push_back(child);
                }
            }
        }

        // Backward DP for min/max elites ahead
        let mut min_elites = vec![100usize; n];
        let mut max_elites = vec![0usize; n];

        // Boss node has 0 elites
        min_elites[self.boss_node_idx] = 0;
        max_elites[self.boss_node_idx] = 0;

        for y in (start_y..=self.height.saturating_sub(1)).rev() {
            for x in 0..self.width {
                let idx = y * self.width + x;
                if idx < n && visited[idx] {
                    let is_elite = if self.nodes[idx].room_type == RoomType::Elite { 1 } else { 0 };
                    let valid_children: Vec<usize> = self.nodes[idx].children.iter()
                        .copied()
                        .filter(|&c| c < n && visited[c])
                        .collect();

                    if valid_children.is_empty() || valid_children.contains(&self.boss_node_idx) {
                        min_elites[idx] = is_elite;
                        max_elites[idx] = is_elite;
                    } else {
                        let c_min = valid_children.iter().map(|&c| min_elites[c]).min().unwrap_or(0);
                        let c_max = valid_children.iter().map(|&c| max_elites[c]).max().unwrap_or(0);
                        min_elites[idx] = is_elite + c_min;
                        max_elites[idx] = is_elite + c_max;
                    }
                }
            }
        }

        let min_e = if min_elites[start_idx] < 100 { min_elites[start_idx] } else { 0 };
        let max_e = max_elites[start_idx];

        [
            (min_e as f32 / 5.0).min(1.0),
            (max_e as f32 / 5.0).min(1.0),
            (min_shop_dist as f32 / 15.0).min(1.0),
            (min_rest_dist as f32 / 15.0).min(1.0),
            (reachable_shops as f32 / 4.0).min(1.0),
            (reachable_rests as f32 / 4.0).min(1.0),
        ]
    }

    pub fn get_best_value_guided_path(
        &self,
        current_idx: Option<usize>,
        player_hp: i32,
        max_hp: i32,
        _deck_attacks: usize,
        _deck_aoe: usize,
        _deck_upgrades: usize,
        gold: i32,
    ) -> usize {
        let candidates = if let Some(curr) = current_idx {
            self.get_next_nodes(curr)
        } else {
            self.get_start_nodes()
        };

        if candidates.is_empty() {
            return 0;
        }
        if candidates.len() == 1 {
            return candidates[0];
        }

        let hp_ratio = player_hp as f32 / max_hp.max(1) as f32;
        let mut best_node = candidates[0];
        let mut best_score = -1e9f32;

        for &c in &candidates {
            let stats = self.compute_reachability(c);
            let mut score = 0.0f32;

            match self.nodes[c].room_type {
                RoomType::Rest => {
                    if hp_ratio < 0.5 { score += 20.0; } else { score += 8.0; }
                }
                RoomType::Shop => {
                    if gold >= 250 { score += 18.0; } else if gold >= 150 { score += 10.0; } else { score += 2.0; }
                }
                RoomType::Elite => {
                    if hp_ratio > 0.75 { score += 16.0; } else if hp_ratio < 0.45 { score -= 25.0; } else { score += 5.0; }
                }
                RoomType::Event => { score += 7.0; }
                RoomType::Monster => { score += 6.0; }
                RoomType::Treasure => { score += 15.0; }
                RoomType::Boss => { score += 10.0; }
            }

            if hp_ratio < 0.5 {
                score += stats.rests as f32 * 6.0;
            } else {
                score += stats.rests as f32 * 2.5;
            }

            if gold >= 200 {
                score += stats.shops as f32 * 4.0;
            }

            if hp_ratio > 0.7 {
                score += stats.elites as f32 * 3.5;
            } else if hp_ratio < 0.45 {
                score -= stats.elites as f32 * 4.0;
            }

            score += (stats.path_count.min(10) as f32) * 1.5;

            if score > best_score {
                best_score = score;
                best_node = c;
            }
        }

        best_node
    }

    /// Room kind bucket for reverse-DP route summary:
    /// 0=Monster, 1=Elite, 2=Event, 3=Shop, 4=Rest, -1=Treasure/Boss.
    #[inline]
    pub fn route_kind(rt: RoomType) -> i32 {
        match rt {
            RoomType::Monster => 0,
            RoomType::Elite => 1,
            RoomType::Event => 2,
            RoomType::Shop => 3,
            RoomType::Rest => 4,
            RoomType::Treasure | RoomType::Boss => -1,
        }
    }

    /// Bottom-up topological DP from `boss_node_idx` down to row 0 (no route enumeration).
    /// Mirrors AlphaDefect's Map.cs::RouteFrom across all nodes in O(V + E).
    pub fn compute_route_summary_all(&self) -> Vec<RouteSummary> {
        let n = self.nodes.len();
        let mut memo = vec![RouteSummary::default(); n];
        compute_route_summary_raw(
            &self.nodes,
            self.height,
            self.boss_node_idx,
            &mut memo,
        );
        memo
    }

    /// Wave 3B (Audit M2): Exact O(V + E) bottom-up 3-key reachability DP over the current Act map.
    /// Returns `(can_reach_flame_elite, max_rests_on_path, can_reach_treasure)` for every node `0..nodes.len()`.
    pub fn compute_key_reachability(&self, flame_elite_idx: Option<usize>) -> Vec<(bool, u8, bool)> {
        let n = self.nodes.len();
        let mut out = vec![(false, 0u8, false); n];
        if n == 0 {
            return out;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| self.nodes[b].y.cmp(&self.nodes[a].y).then_with(|| b.cmp(&a)));
        for &idx in &order {
            let node = &self.nodes[idx];
            let mut can_flame = flame_elite_idx == Some(idx);
            let own_rest: u8 = if node.room_type == RoomType::Rest { 1 } else { 0 };
            let mut child_max_rests: u8 = 0;
            let mut can_treas = node.room_type == RoomType::Treasure;
            for &cid in &node.children {
                if cid < n {
                    let (cf, cr, ct) = out[cid];
                    can_flame |= cf;
                    child_max_rests = child_max_rests.max(cr);
                    can_treas |= ct;
                }
            }
            out[idx] = (can_flame, own_rest.saturating_add(child_max_rests), can_treas);
        }
        out
    }

    /// Encodes the normalized 20-float route summary vector for `node_idx` given whether a Rest
    /// site was visited since the previous Elite room (`fire_since_elite`).
    pub fn route_features_for_node(&self, node_idx: usize, fire_since_elite: bool) -> [f32; 20] {
        let summaries = self.compute_route_summary_all();
        route_summary_to_features(
            self.nodes.get(node_idx),
            summaries.get(node_idx),
            self.height,
            fire_since_elite,
        )
    }
}

/// Shared raw DP kernel usable by both `DungeonMap` and standalone `route_dp_from_edges` parity tests.
pub fn compute_route_summary_raw(
    nodes: &[MapNode],
    height: usize,
    boss_node_idx: usize,
    memo: &mut [RouteSummary],
) {
    let n = nodes.len();
    if n == 0 || memo.len() != n {
        return;
    }

    // Order nodes bottom-up by descending y so all children are computed before parents.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| nodes[b].y.cmp(&nodes[a].y).then_with(|| b.cmp(&a)));

    for &idx in &order {
        let node = &nodes[idx];
        let mut r = RouteSummary::default();
        if idx == boss_node_idx || node.room_type == RoomType::Boss || node.children.is_empty() {
            // Terminal or boss node: 1 empty completion, 0 rooms ahead.
            r.paths = 1.0;
            if idx != boss_node_idx && node.room_type != RoomType::Boss {
                // Dead-end (should not occur on valid maps, but preserve distance counters cleanly)
                let own = DungeonMap::route_kind(node.room_type);
                if own >= 0 {
                    let k = own as usize;
                    r.min_cnt[k] = 1;
                    r.max_cnt[k] = 1;
                    if k == 4 {
                        r.to_rest = 1;
                    }
                    if k == 3 {
                        r.to_shop = 1;
                    }
                }
            }
            memo[idx] = r;
            continue;
        }

        let valid_children: Vec<usize> = node
            .children
            .iter()
            .copied()
            .filter(|&c| c < n)
            .collect();
        if valid_children.is_empty() {
            r.paths = 1.0;
            memo[idx] = r;
            continue;
        }

        let mut tab = [-1i32; 4];
        let mut first = true;
        for &cid in &valid_children {
            let c = &memo[cid];
            r.paths += c.paths;
            for k in 0..5 {
                if first {
                    r.min_cnt[k] = c.min_cnt[k];
                    r.max_cnt[k] = c.max_cnt[k];
                } else {
                    r.min_cnt[k] = r.min_cnt[k].min(c.min_cnt[k]);
                    r.max_cnt[k] = r.max_cnt[k].max(c.max_cnt[k]);
                }
            }
            for e in 0..4 {
                tab[e] = tab[e].max(c.rest_by_elite[e]);
            }
            first = false;
        }

        let own = DungeonMap::route_kind(node.room_type);
        let is_elite = own == 1;
        let is_rest = own == 4;

        for f in 0..2 {
            let fin = if is_rest {
                1usize
            } else if is_elite {
                0usize
            } else {
                f
            };
            let mut cov = -1i32;
            let mut all = -1i32;
            for &cid in &valid_children {
                let c = &memo[cid];
                cov = cov.max(c.covered[fin]);
                all = all.max(c.all_covered[fin]);
            }
            r.covered[f] = if cov < 0 { 0 } else { cov } + if is_elite && f == 1 { 1 } else { 0 };
            r.all_covered[f] = if (is_elite && f == 0) || all < 0 {
                -1
            } else {
                all + if is_elite { 1 } else { 0 }
            };
        }

        if own >= 0 {
            let k = own as usize;
            r.min_cnt[k] += 1;
            r.max_cnt[k] += 1;
        }

        let nearest = |pick: fn(&RouteSummary) -> i32| -> i32 {
            let mut best = -1i32;
            for &cid in &valid_children {
                let v = pick(&memo[cid]);
                if v >= 0 && (best < 0 || v < best) {
                    best = v;
                }
            }
            if best < 0 { -1 } else { best + 1 }
        };
        r.to_rest = if is_rest { 1 } else { nearest(|c| c.to_rest) };
        r.to_shop = if own == 3 { 1 } else { nearest(|c| c.to_shop) };

        if is_rest {
            r.elites_to_rest = 0;
            r.fights_to_rest = 0;
        } else {
            let min_el = valid_children
                .iter()
                .map(|&cid| memo[cid].elites_to_rest)
                .min()
                .unwrap_or(0);
            let min_fg = valid_children
                .iter()
                .map(|&cid| memo[cid].fights_to_rest)
                .min()
                .unwrap_or(0);
            r.elites_to_rest = min_el + if is_elite { 1 } else { 0 };
            r.fights_to_rest = min_fg + if own == 0 || own == 1 { 1 } else { 0 };
        }

        r.rest_by_elite = [-1; 4];
        for e in 0..4 {
            if tab[e] < 0 {
                continue;
            }
            let ne = if is_elite { (e + 1).min(3) } else { e };
            let nr = tab[e] + if is_rest { 1 } else { 0 };
            r.rest_by_elite[ne] = r.rest_by_elite[ne].max(nr);
        }

        // Preserve height reference in debug assertions
        let _ = height;
        memo[idx] = r;
    }
}

/// Converts a `RouteSummary` into the 20 normalized floats matching AlphaDefect / Epoch 8 layout:
///   [0] dist_to_boss / 15.0
///   [1] log2(paths + 1) / 10.0
///   [2..7] max[Monster, Elite, Event, Shop, Rest] / 10.0
///   [7..10] min[Monster, Elite, Rest] / 10.0
///   [10] covered_elites[fire] / 5.0
///   [11] if all_covered[fire] < 0 { -0.2 } else { all_covered[fire] / 5.0 }
///   [12..16] rest_by_elite[0..4] (-0.2 if <0 else val / 5.0)
///   [16] to_rest (-0.1 if <0 else val / 15.0)
///   [17] to_shop (-0.1 if <0 else val / 15.0)
///   [18] elites_to_rest / 5.0
///   [19] fights_to_rest / 10.0
pub fn route_summary_to_features(
    node: Option<&MapNode>,
    summary: Option<&RouteSummary>,
    height: usize,
    fire_since_elite: bool,
) -> [f32; 20] {
    let mut out = [0.0f32; 20];
    let (Some(n), Some(r)) = (node, summary) else {
        return out;
    };
    let fire = if fire_since_elite { 1 } else { 0 };
    out[0] = (height.saturating_sub(n.y) as f32) / 15.0;
    out[1] = (r.paths.max(0.0) + 1.0).log2() / 10.0;
    for k in 0..5 {
        out[2 + k] = (r.max_cnt[k] as f32) / 10.0;
    }
    out[7] = (r.min_cnt[0] as f32) / 10.0;
    out[8] = (r.min_cnt[1] as f32) / 10.0;
    out[9] = (r.min_cnt[4] as f32) / 10.0;
    out[10] = (r.covered[fire].max(0) as f32) / 5.0;
    out[11] = if r.all_covered[fire] < 0 {
        -0.2
    } else {
        (r.all_covered[fire] as f32) / 5.0
    };
    for e in 0..4 {
        out[12 + e] = if r.rest_by_elite[e] < 0 {
            -0.2
        } else {
            (r.rest_by_elite[e] as f32) / 5.0
        };
    }
    out[16] = if r.to_rest < 0 {
        -0.1
    } else {
        (r.to_rest as f32) / 15.0
    };
    out[17] = if r.to_shop < 0 {
        -0.1
    } else {
        (r.to_shop as f32) / 15.0
    };
    out[18] = (r.elites_to_rest as f32) / 5.0;
    out[19] = (r.fights_to_rest as f32) / 10.0;
    out
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReachabilityStats {
    pub elites: usize,
    pub rests: usize,
    pub shops: usize,
    pub monsters: usize,
    pub events: usize,
    pub path_count: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct RouteSummary {
    pub paths: f32,
    pub min_cnt: [i32; 5],
    pub max_cnt: [i32; 5],
    pub rest_by_elite: [i32; 4],
    pub covered: [i32; 2],
    pub all_covered: [i32; 2],
    pub to_rest: i32,
    pub to_shop: i32,
    pub elites_to_rest: i32,
    pub fights_to_rest: i32,
}

impl Default for RouteSummary {
    fn default() -> Self {
        Self {
            paths: 0.0,
            min_cnt: [0; 5],
            max_cnt: [0; 5],
            rest_by_elite: [0, -1, -1, -1],
            covered: [0; 2],
            all_covered: [0; 2],
            to_rest: -1,
            to_shop: -1,
            elites_to_rest: 0,
            fights_to_rest: 0,
        }
    }
}

#[cfg(test)]
mod route_dp_tests {
    use super::*;
    use rand_xoshiro::rand_core::SeedableRng;

    #[test]
    fn route_dp_matches_bruteforce_on_small_dag() {
        // Construct a tiny 3-row DAG + Boss (node 6):
        // row 0: n0(Monster) -> n2(Elite), n3(Rest)
        // row 1: n2(Elite) -> n4(Shop), n5(Rest)
        //        n3(Rest)  -> n4(Shop), n5(Rest)
        // row 2: n4(Shop)  -> n6(Boss)
        //        n5(Rest)  -> n6(Boss)
        let mut nodes = vec![
            MapNode { idx: 0, x: 0, y: 0, room_type: RoomType::Monster, children: vec![2, 3], parents: vec![] },
            MapNode { idx: 1, x: 1, y: 0, room_type: RoomType::Event, children: vec![2], parents: vec![] },
            MapNode { idx: 2, x: 0, y: 1, room_type: RoomType::Elite, children: vec![4, 5], parents: vec![0, 1] },
            MapNode { idx: 3, x: 1, y: 1, room_type: RoomType::Rest, children: vec![4, 5], parents: vec![0] },
            MapNode { idx: 4, x: 0, y: 2, room_type: RoomType::Shop, children: vec![6], parents: vec![2, 3] },
            MapNode { idx: 5, x: 1, y: 2, room_type: RoomType::Rest, children: vec![6], parents: vec![2, 3] },
            MapNode { idx: 6, x: 1, y: 3, room_type: RoomType::Boss, children: vec![], parents: vec![4, 5] },
        ];
        let _ = &mut nodes;
        let map = DungeonMap { nodes, width: 2, height: 3, boss_node_idx: 6 };
        let res = map.compute_route_summary_all();
        let r0 = &res[0];
        // From n0: 4 paths (0->2->4->6, 0->2->5->6, 0->3->4->6, 0->3->5->6)
        assert!((r0.paths - 4.0).abs() < 1e-5);
        assert_eq!(r0.min_cnt[1], 0); // elites min=0 (via n3)
        assert_eq!(r0.max_cnt[1], 1); // elites max=1 (via n2)
        assert_eq!(r0.min_cnt[4], 0); // rests min=0 (via n2->n4)
        assert_eq!(r0.max_cnt[4], 2); // rests max=2 (via n3->n5)
        // rest_by_elite: 0 elites -> 2 rests (0->3->5); 1 elite -> 1 rest (0->2->5); 2/3 -> -1
        assert_eq!(r0.rest_by_elite, [2, 1, -1, -1]);
        assert_eq!(r0.to_rest, 2); // 0 -> 3 (dist 2 steps incl start) or 0 -> 2 -> 5
        assert_eq!(r0.to_shop, 3); // 0 -> 2/3 -> 4
        assert_eq!(r0.elites_to_rest, 0); // 0 -> 3 hits Rest with 0 elites
        assert_eq!(r0.fights_to_rest, 1); // 0 (Monster) before reaching 3 (Rest)
        // covered elites from n0: if fire=0, n2 is uncovered (0 covered); if fire=1, n2 is covered (1 covered)
        assert_eq!(r0.covered[0], 0);
        assert_eq!(r0.covered[1], 1);
        assert_eq!(r0.all_covered[0], 0); // path 0->3->5 avoids uncovered elites -> all_covered 0 elites
        assert_eq!(r0.all_covered[1], 1); // path 0->2->5 has 1 elite covered
    }

    #[test]
    fn route_dp_matches_generated_map_enumerator() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
        // Generate an 8-row map so enumerating all simple paths is fast and exact
        let map = DungeonMap::generate(&mut rng, 8);
        let summaries = map.compute_route_summary_all();
        for &start in &map.get_start_nodes() {
            let r = &summaries[start];
            let mut paths: Vec<Vec<usize>> = Vec::new();
            let mut stack = vec![vec![start]];
            while let Some(p) = stack.pop() {
                let last = *p.last().unwrap();
                if last == map.boss_node_idx || map.nodes[last].children.is_empty() {
                    paths.push(p);
                    continue;
                }
                for &c in &map.nodes[last].children {
                    let mut np = p.clone();
                    np.push(c);
                    stack.push(np);
                }
            }
            assert!((r.paths - paths.len() as f32).abs() < 1e-3);
            let max_elites = paths
                .iter()
                .map(|p| p.iter().filter(|&&id| map.nodes[id].room_type == RoomType::Elite).count() as i32)
                .max()
                .unwrap_or(0);
            let min_elites = paths
                .iter()
                .map(|p| p.iter().filter(|&&id| map.nodes[id].room_type == RoomType::Elite).count() as i32)
                .min()
                .unwrap_or(0);
            assert_eq!(r.max_cnt[1], max_elites);
            assert_eq!(r.min_cnt[1], min_elites);
            let max_rests_0e = paths
                .iter()
                .filter(|p| p.iter().filter(|&&id| map.nodes[id].room_type == RoomType::Elite).count() == 0)
                .map(|p| p.iter().filter(|&&id| map.nodes[id].room_type == RoomType::Rest).count() as i32)
                .max()
                .unwrap_or(-1);
            assert_eq!(r.rest_by_elite[0], max_rests_0e);
        }
    }
}
