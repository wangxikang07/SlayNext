use crate::card::{CardId, CardType};
use crate::game::{Game, ACTION_END_TURN};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanOutcome {
    pub delta_hp: i32,
    pub effective_block: i32,
    pub delta_damage: i32,
    pub kills: usize,
    pub potions_used: i32,
}

#[derive(Debug, Clone)]
pub struct CandidatePlan {
    pub actions: Vec<usize>,
    pub first_action: usize,
    pub has_power: bool,
    pub outcome: PlanOutcome,
    pub terminal: bool,
    pub leaf_game: Game,
}

impl CandidatePlan {
    #[inline]
    pub fn turn_ended(&self) -> bool {
        self.terminal || self.actions.last().copied() == Some(ACTION_END_TURN)
    }
}

pub struct TurnSequencePlanner;

impl TurnSequencePlanner {
    /// Computes the observable incoming threat that needs to be blocked at the end of the turn.
    /// Respects Runic Dome intent hiding via `compute_observable_incoming_threat`.
    pub fn compute_incoming_threat(game: &Game) -> i32 {
        crate::mcts::compute_observable_incoming_threat(game)
    }

    /// Evaluates the physical outcome vector of a completed leaf game state relative to root.
    pub fn evaluate_outcome(root: &Game, leaf: &Game, start_pots: i32) -> PlanOutcome {
        let delta_hp = leaf.player.current_hp - root.player.current_hp;
        let start_mon_hp: i32 = root.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let leaf_mon_hp: i32 = leaf.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let delta_damage = (start_mon_hp - leaf_mon_hp).max(0);

        let start_mon_count = root.monsters.iter().filter(|m| m.alive).count();
        let leaf_mon_count = leaf.monsters.iter().filter(|m| m.alive).count();
        let kills = start_mon_count.saturating_sub(leaf_mon_count);

        let end_pots = leaf.player.potions.iter().filter(|p| p.is_some()).count() as i32;
        let potions_used = (start_pots - end_pots).max(0);

        // Effective block: if Barricade or Calipers, all block retains.
        // Otherwise, block that exceeds incoming attack threat evaporates at turn end.
        let has_retain_block = leaf.player.barricade
            || leaf.player.has_relic("Barricade")
            || leaf.player.has_relic("Calipers");
        let effective_block = if has_retain_block {
            leaf.player.block
        } else {
            let incoming = Self::compute_incoming_threat(leaf);
            leaf.player.block.min(incoming)
        };

        PlanOutcome {
            delta_hp,
            effective_block,
            delta_damage,
            kills,
            potions_used,
        }
    }

    /// Generates candidate action sequences using Beam Search bounded by Break-on-Draw (BoD).
    pub fn plan(root: &Game, beam_width: usize, max_depth: usize) -> Vec<CandidatePlan> {
        let valid_root = root.valid_actions();
        if valid_root.is_empty() {
            return vec![];
        }

        let start_pots = root.player.potions.iter().filter(|p| p.is_some()).count() as i32;
        let mut completed: Vec<CandidatePlan> = Vec::new();

        // Queue entry: (current_game, action_seq, has_power)
        let mut frontier: Vec<(Game, Vec<usize>, bool)> = vec![(root.clone(), Vec::new(), false)];

        for depth in 0..max_depth {
            if frontier.is_empty() {
                break;
            }
            let mut next_frontier: Vec<(Game, Vec<usize>, bool)> = Vec::new();

            for (curr_game, seq, has_pow) in frontier {
                let valid_acts = curr_game.valid_actions();
                if valid_acts.is_empty() {
                    let first_act = seq.first().copied().unwrap_or(ACTION_END_TURN);
                    let outcome = Self::evaluate_outcome(root, &curr_game, start_pots);
                    completed.push(CandidatePlan {
                        first_action: first_act,
                        actions: seq,
                        has_power: has_pow,
                        outcome,
                        terminal: curr_game.is_terminal(),
                        leaf_game: curr_game,
                    });
                    continue;
                }

                // If only Action 75 is available, complete this sequence
                if valid_acts == [ACTION_END_TURN] {
                    let mut leaf = curr_game.clone();
                    leaf.step_with_bod(ACTION_END_TURN);
                    let mut full_seq = seq.clone();
                    full_seq.push(ACTION_END_TURN);
                    let first_act = full_seq[0];
                    let outcome = Self::evaluate_outcome(root, &leaf, start_pots);
                    completed.push(CandidatePlan {
                        first_action: first_act,
                        actions: full_seq,
                        has_power: has_pow,
                        outcome,
                        terminal: leaf.is_terminal(),
                        leaf_game: leaf,
                    });
                    continue;
                }

                for &a in &valid_acts {
                    if a == ACTION_END_TURN {
                        // Ending the turn completes this turn plan without stepping into turn+1.
                        let mut leaf = curr_game.clone();
                        leaf.step_with_bod(ACTION_END_TURN);
                        let mut full_seq = seq.clone();
                        full_seq.push(ACTION_END_TURN);
                        let first_act = full_seq[0];
                        let outcome = Self::evaluate_outcome(root, &leaf, start_pots);
                        completed.push(CandidatePlan {
                            first_action: first_act,
                            actions: full_seq,
                            has_power: has_pow,
                            outcome,
                            terminal: leaf.is_terminal(),
                            leaf_game: leaf,
                        });
                        continue;
                    }

                    // Check if action plays a Power card or strategic scaling skill
                    let is_power = if a < 50 {
                        let hand_idx = if a < 40 { a / 4 } else { a - 40 };
                        if hand_idx < curr_game.player.hand.len() {
                            let card_id = curr_game.player.hand[hand_idx].id;
                            let is_redundant = match card_id {
                                CardId::Barricade => curr_game.player.barricade,
                                CardId::Corruption => curr_game.player.corruption,
                                _ => false,
                            };
                            let is_scaling = match card_id {
                                CardId::SpotWeakness => {
                                    if curr_game.hides_enemy_intents() {
                                        false
                                    } else {
                                        let rel_t = if a < 40 { a % 4 } else { 0 };
                                        curr_game
                                            .monsters
                                            .iter()
                                            .filter(|m| m.alive)
                                            .nth(rel_t)
                                            .map(|m| matches!(
                                                m.intent,
                                                crate::monster::Intent::Attack
                                                    | crate::monster::Intent::AttackDefend
                                                    | crate::monster::Intent::AttackBuff
                                                    | crate::monster::Intent::AttackDebuff
                                            ))
                                            .unwrap_or(false)
                                    }
                                }
                                CardId::LimitBreak => curr_game.player.strength > 0,
                                CardId::Disarm => true,
                                _ => false,
                            };
                            (card_id.card_type() == CardType::Power && !is_redundant) || is_scaling
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    let now_has_pow = has_pow || is_power;

                    let mut next_game = curr_game.clone();
                    let step_trans = next_game.step_with_bod(a);
                    let mut next_seq = seq.clone();
                    next_seq.push(a);

                    if step_trans.is_boundary || next_game.is_terminal() || depth + 1 == max_depth {
                        let first_act = next_seq[0];
                        let outcome = Self::evaluate_outcome(root, &next_game, start_pots);
                        completed.push(CandidatePlan {
                            first_action: first_act,
                            actions: next_seq,
                            has_power: now_has_pow,
                            outcome,
                            terminal: next_game.is_terminal(),
                            leaf_game: next_game,
                        });
                    } else {
                        next_frontier.push((next_game, next_seq, now_has_pow));
                    }
                }
            }

            // Beam pruning: rank by strategic powers, kills, potion conservation, effective block, and monster damage
            if next_frontier.len() > beam_width {
                let incoming_root = Self::compute_incoming_threat(root);
                next_frontier.sort_by(|(g1, _, pow1), (g2, _, pow2)| {
                    let k1 = g1.monsters.iter().filter(|m| !m.alive).count();
                    let k2 = g2.monsters.iter().filter(|m| !m.alive).count();
                    let p1_left = g1.player.potions.iter().filter(|p| p.is_some()).count() as i32;
                    let p2_left = g2.player.potions.iter().filter(|p| p.is_some()).count() as i32;
                    let b1 = if g1.player.barricade || g1.player.has_relic("Calipers") {
                        g1.player.block
                    } else {
                        g1.player.block.min(incoming_root)
                    };
                    let b2 = if g2.player.barricade || g2.player.has_relic("Calipers") {
                        g2.player.block
                    } else {
                        g2.player.block.min(incoming_root)
                    };
                    let hp_rem1: i32 = g1.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
                    let hp_rem2: i32 = g2.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
                    (pow2, k2, p2_left, b2, -hp_rem2).cmp(&(pow1, k1, p1_left, b1, -hp_rem1))
                });
                next_frontier.truncate(beam_width);
            }
            frontier = next_frontier;
        }

        // Add any remaining frontier nodes as completed
        for (g, seq, has_pow) in frontier {
            if !seq.is_empty() {
                let first_act = seq[0];
                let outcome = Self::evaluate_outcome(root, &g, start_pots);
                completed.push(CandidatePlan {
                    first_action: first_act,
                    actions: seq,
                    has_power: has_pow,
                    outcome,
                    terminal: g.is_terminal(),
                    leaf_game: g,
                });
            }
        }

        // If no plans were formed (e.g. only action 75 valid), add action 75
        if completed.is_empty() && valid_root.contains(&ACTION_END_TURN) {
            let mut leaf = root.clone();
            leaf.step_with_bod(ACTION_END_TURN);
            let outcome = Self::evaluate_outcome(root, &leaf, start_pots);
            completed.push(CandidatePlan {
                first_action: ACTION_END_TURN,
                actions: vec![ACTION_END_TURN],
                has_power: false,
                outcome,
                terminal: leaf.is_terminal(),
                leaf_game: leaf,
            });
        }

        completed
    }

    /// Strategic-Immunity Pareto Dominance Filter:
    /// - Plans with `has_power == true` are granted Strategic Immunity and enter the frontier unconditionally.
    /// - Non-immune plans are filtered by strict Pareto dominance: Plan B dominates Plan A iff:
    ///   B is >= A on all 5 physical dimensions (delta_hp, effective_block, delta_damage, kills, -potions_used),
    ///   and strictly > on at least one dimension.
    pub fn pareto_filter(candidates: &[CandidatePlan]) -> Vec<CandidatePlan> {
        let mut frontier: Vec<CandidatePlan> = Vec::new();
        let mut non_immune: Vec<&CandidatePlan> = Vec::new();

        for c in candidates {
            if c.has_power {
                frontier.push(c.clone());
            } else {
                non_immune.push(c);
            }
        }

        for (i, &c1) in non_immune.iter().enumerate() {
            let mut dominated = false;
            let o1 = &c1.outcome;

            for (j, &c2) in non_immune.iter().enumerate() {
                if i == j || c2.turn_ended() != c1.turn_ended() {
                    continue;
                }
                let o2 = &c2.outcome;

                let ge_all = o2.delta_hp >= o1.delta_hp
                    && o2.effective_block >= o1.effective_block
                    && o2.delta_damage >= o1.delta_damage
                    && o2.kills >= o1.kills
                    && (-o2.potions_used) >= (-o1.potions_used);

                let gt_any = o2.delta_hp > o1.delta_hp
                    || o2.effective_block > o1.effective_block
                    || o2.delta_damage > o1.delta_damage
                    || o2.kills > o1.kills
                    || (-o2.potions_used) > (-o1.potions_used);

                if ge_all && gt_any {
                    dominated = true;
                    break;
                }
            }

            if !dominated {
                frontier.push(c1.clone());
            }
        }

        frontier
    }

    /// Convenient one-stop pipeline: beam search planning followed by Strategic-Immunity Pareto filtering.
    pub fn plan_pareto(root: &Game, beam_width: usize, max_depth: usize) -> Vec<CandidatePlan> {
        let candidates = Self::plan(root, beam_width, max_depth);
        Self::pareto_filter(&candidates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::Card;

    #[test]
    fn pareto_filter_does_not_let_bod_cutoff_dominate_full_turn() {
        let g = Game::new(
            vec![Card::new(CardId::Defend_R, false)],
            vec!["JawWorm".to_string()],
            1.0,
            7,
            vec![],
        );
        // Settled full-turn defensive play (ended turn, lost 4 HP through block)
        let full_turn = CandidatePlan {
            actions: vec![0, ACTION_END_TURN],
            first_action: 0,
            has_power: false,
            outcome: PlanOutcome {
                delta_hp: -4,
                effective_block: 5,
                delta_damage: 0,
                kills: 0,
                potions_used: 0,
            },
            terminal: false,
            leaf_game: g.clone(),
        };
        // Mid-turn Break-on-Draw leaf (monsters haven't acted yet -> delta_hp=0)
        let mid_bod = CandidatePlan {
            actions: vec![1],
            first_action: 1,
            has_power: false,
            outcome: PlanOutcome {
                delta_hp: 0,
                effective_block: 5,
                delta_damage: 9,
                kills: 0,
                potions_used: 0,
            },
            terminal: false,
            leaf_game: g,
        };
        let frontier = TurnSequencePlanner::pareto_filter(&[full_turn, mid_bod]);
        assert_eq!(frontier.len(), 2, "mid-turn BoD leaf must not prune settled full-turn plan");
        assert!(frontier.iter().any(|p| p.turn_ended()));
        assert!(frontier.iter().any(|p| !p.turn_ended()));
    }
}
