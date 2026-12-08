// Campfire / Rest Site system in pure Rust.

use crate::card::{Card, CardId, CardType};
use crate::player::Player;
use rand::RngCore;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CampfireChoice {
    Rest = 0,
    Smith = 1,
    Recall = 2,
    Lift = 3,
    Toke = 4,
    Dig = 5,
}

pub struct Campfire;

impl Campfire {
    pub fn can_rest(player: &Player) -> bool {
        if player.has_relic("CoffeeDripper") || player.has_relic("Coffee Dripper") {
            return false;
        }
        if player.current_hp >= player.max_hp && !player.has_relic("DreamCatcher") && !player.has_relic("Dream Catcher") {
            return false;
        }
        true
    }

    pub fn can_recall(player: &Player) -> bool {
        !player.has_ruby_key
    }

    pub fn execute_recall(player: &mut Player) -> bool {
        if Self::can_recall(player) {
            player.has_ruby_key = true;
            true
        } else {
            false
        }
    }

    pub fn can_smith(player: &Player, deck: &[Card]) -> bool {
        if player.has_relic("FusionHammer") || player.has_relic("Fusion Hammer") {
            return false;
        }
        deck.iter().any(|c| c.can_upgrade())
    }

    pub fn execute_rest(player: &mut Player) {
        let mut heal_amt = (player.max_hp as f32 * 0.30) as i32;
        if player.has_relic("RegalPillow") || player.has_relic("Regal Pillow") {
            heal_amt += 15;
        }
        player.heal(heal_amt);
    }

    pub fn execute_smith(deck: &mut [Card], card_idx: usize) -> bool {
        if card_idx < deck.len() && deck[card_idx].can_upgrade() {
            deck[card_idx].upgrade();
            true
        } else {
            false
        }
    }

    pub fn can_lift(player: &Player) -> bool {
        (player.has_relic("Girya") || player.has_relic("girya")) && player.girya_counter < 3
    }

    pub fn execute_lift(player: &mut Player) -> bool {
        if Self::can_lift(player) {
            player.girya_counter += 1;
            true
        } else {
            false
        }
    }

    pub fn is_purgeable(id: CardId) -> bool {
        !matches!(id, CardId::AscendersBane | CardId::CurseOfTheBell | CardId::Necronomicurse)
    }

    pub fn can_toke(player: &Player, deck: &[Card]) -> bool {
        (player.has_relic("PeacePipe") || player.has_relic("Peace Pipe") || player.has_relic("peacepipe"))
            && deck.iter().any(|c| Self::is_purgeable(c.id))
    }

    pub fn best_toke_pos(deck: &[Card]) -> Option<usize> {
        // Priority 1: Harmful curses (excluding ethereal Clumsy & unpurgeables)
        if let Some(pos) = deck.iter().position(|c| {
            c.id.card_type() == CardType::Curse
                && c.id != CardId::Clumsy
                && Self::is_purgeable(c.id)
        }) {
            return Some(pos);
        }
        // Priority 2: Unupgraded Strike
        if let Some(pos) = deck.iter().position(|c| !c.upgraded && c.id == CardId::Strike_R) {
            return Some(pos);
        }
        // Priority 3: Unupgraded Defend
        if let Some(pos) = deck.iter().position(|c| !c.upgraded && c.id == CardId::Defend_R) {
            return Some(pos);
        }
        // Priority 4: Upgraded Strike
        if let Some(pos) = deck.iter().position(|c| c.upgraded && c.id == CardId::Strike_R) {
            return Some(pos);
        }
        // Priority 5: Upgraded Defend
        if let Some(pos) = deck.iter().position(|c| c.upgraded && c.id == CardId::Defend_R) {
            return Some(pos);
        }
        // Fallback: First purgeable card
        deck.iter().position(|c| Self::is_purgeable(c.id))
    }

    pub fn execute_toke(deck: &mut Vec<Card>, card_idx: usize) -> bool {
        if card_idx < deck.len() && Self::is_purgeable(deck[card_idx].id) {
            deck.remove(card_idx);
            true
        } else {
            false
        }
    }

    pub fn can_dig(player: &Player) -> bool {
        player.has_relic("Shovel") || player.has_relic("shovel")
    }

    pub fn execute_dig(player: &mut Player, relic_pool: &[&str], rng: &mut impl RngCore) -> Option<String> {
        if !Self::can_dig(player) {
            return None;
        }
        let unowned: Vec<&str> = relic_pool.iter().copied().filter(|r| !player.has_relic(r)).collect();
        let pick = if !unowned.is_empty() {
            unowned[(rng.next_u32() as usize) % unowned.len()]
        } else if !relic_pool.is_empty() {
            relic_pool[(rng.next_u32() as usize) % relic_pool.len()]
        } else {
            return None;
        };
        player.relics.push(pick.to_string());
        Some(pick.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, CardId};
    use rand::SeedableRng;

    #[test]
    fn test_can_smith_excludes_curses_and_statuses() {
        let p = Player::new(80, vec![]);
        let mut deck = vec![
            Card::new(CardId::Strike_R, true),
            Card::new(CardId::Wound, false),
            Card::new(CardId::AscendersBane, false),
        ];
        assert!(!Campfire::can_smith(&p, &deck));
        assert!(!Campfire::execute_smith(&mut deck, 1));

        let mut deck2 = vec![
            Card::new(CardId::Strike_R, true),
            Card::new(CardId::Bash, false),
        ];
        assert!(Campfire::can_smith(&p, &deck2));
        assert!(Campfire::execute_smith(&mut deck2, 1));
        assert!(deck2[1].upgraded);
        assert!(!Campfire::can_smith(&p, &deck2));
    }

    #[test]
    fn test_girya_lift_lifecycle() {
        let mut p = Player::new(80, vec![]);
        assert!(!Campfire::can_lift(&p));
        assert!(!Campfire::execute_lift(&mut p));

        p.relics.push("Girya".to_string());
        assert_eq!(p.girya_counter, 0);

        // 1st lift
        assert!(Campfire::can_lift(&p));
        assert!(Campfire::execute_lift(&mut p));
        assert_eq!(p.girya_counter, 1);

        // 2nd lift
        assert!(Campfire::can_lift(&p));
        assert!(Campfire::execute_lift(&mut p));
        assert_eq!(p.girya_counter, 2);

        // 3rd lift
        assert!(Campfire::can_lift(&p));
        assert!(Campfire::execute_lift(&mut p));
        assert_eq!(p.girya_counter, 3);

        // 4th lift capped
        assert!(!Campfire::can_lift(&p));
        assert!(!Campfire::execute_lift(&mut p));
        assert_eq!(p.girya_counter, 3);
    }

    #[test]
    fn test_peace_pipe_toke_lifecycle() {
        let mut p = Player::new(80, vec![]);
        let mut deck = vec![
            Card::new(CardId::AscendersBane, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        assert!(!Campfire::can_toke(&p, &deck));

        p.relics.push("PeacePipe".to_string());
        assert!(Campfire::can_toke(&p, &deck));

        // best toke should pick unupgraded Strike (index 1) over unupgraded Defend (index 2)
        let best = Campfire::best_toke_pos(&deck);
        assert_eq!(best, Some(1));

        assert!(Campfire::execute_toke(&mut deck, 1));
        assert_eq!(deck.len(), 2);
        assert_eq!(deck[0].id, CardId::AscendersBane);
        assert_eq!(deck[1].id, CardId::Defend_R);

        // next toke should pick Defend_R
        let best2 = Campfire::best_toke_pos(&deck);
        assert_eq!(best2, Some(1));
        assert!(Campfire::execute_toke(&mut deck, 1));
        assert_eq!(deck.len(), 1);
        assert_eq!(deck[0].id, CardId::AscendersBane);

        // unpurgeable AscendersBane cannot be toke'd
        assert!(!Campfire::can_toke(&p, &deck));
        assert_eq!(Campfire::best_toke_pos(&deck), None);
        assert!(!Campfire::execute_toke(&mut deck, 0));
    }

    #[test]
    fn test_shovel_dig_lifecycle() {
        let mut p = Player::new(80, vec![]);
        let pool = ["Vajra", "Anchor", "Torii"];
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(42);

        assert!(!Campfire::can_dig(&p));
        assert_eq!(Campfire::execute_dig(&mut p, &pool, &mut rng), None);

        p.relics.push("Shovel".to_string());
        assert!(Campfire::can_dig(&p));

        let dug = Campfire::execute_dig(&mut p, &pool, &mut rng);
        assert!(dug.is_some());
        let dug_name = dug.unwrap();
        assert!(pool.contains(&dug_name.as_str()));
        assert!(p.relics.contains(&dug_name));
        assert_eq!(p.relics.len(), 2); // Shovel + dug
    }

    #[test]
    fn test_can_rest_full_hp_requires_dream_catcher() {
        let mut p = Player::new(80, vec![]);
        // Full health without Dream Catcher: cannot rest
        assert!(!Campfire::can_rest(&p));

        // Slightly damaged: can rest
        p.current_hp = 79;
        assert!(Campfire::can_rest(&p));

        // Full health with Dream Catcher: can rest (adds card reward)
        p.current_hp = 80;
        p.relics.push("DreamCatcher".to_string());
        assert!(Campfire::can_rest(&p));

        // Coffee Dripper: cannot rest even with Dream Catcher
        p.relics.push("CoffeeDripper".to_string());
        assert!(!Campfire::can_rest(&p));
    }
}

