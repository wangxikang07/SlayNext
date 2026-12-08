package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.CardGroup;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import com.megacrit.cardcrawl.ui.buttons.LargeDialogOptionButton;

import java.util.ArrayList;
import java.util.List;

/**
 * fidelity10 event alignment (the LAST unaligned macro decision).
 *
 * The training side chooses event options via value-head argmax over
 * hypothetical post-outcome observations (Rust events.rs resolve_choice on a
 * cloned run state). The real game previously just clicked the first enabled
 * button. This class mirrors events.rs resolve_choice so Java can score each
 * enabled button with the SAME value-head mechanism:
 *
 *   button -> simulated outcome (hp/maxHp/gold/deck/relics)
 *           -> StateEncoder.encodeHypotheticalEventOutcome
 *           -> model.predictValue -> argmax
 *
 * HONESTY NOTES (kept in sync with events.rs):
 * - Random outcomes are approximated by their MOST LIKELY branch:
 *   ScrapOoze 25% relic -> no relic; WomanInBlue/TheLab/KnowingSkull random
 *   potions -> no potions (identity unknowable); TheLibrary/SensoryStone
 *   random cards -> no card. The deterministic parts (hp/gold costs) ARE
 *   modeled, which is where the value head's discrimination mostly lives.
 * - Real-game button ORDER may differ from the sim's option indices for a few
 *   events; the controller maps buttons to sim choices via the hint strings
 *   defined here (matched against the button text), so reordering is safe.
 * - Unknown events / unmapped buttons fall back to "no change", and the
 *   controller falls back to the legacy first-enabled choice when the model
 *   or mapping is unavailable.
 *
 * KEEP IN SYNC with slay_next/rust_engine/src/events.rs resolve_choice.
 */
public class EventOutcomeModel {

    /** Simulated outcome of one event choice. Mirrors the mutated clone state
     *  that Rust get_hypothetical_event_obs encodes. */
    public static class Outcome {
        public int hp;
        public int maxHp;
        public int gold;
        public List<AbstractCard> deck;      // explicit post-outcome deck
        public List<AbstractRelic> relics;   // explicit post-outcome relic list

        Outcome(AbstractPlayer p) {
            hp = p.currentHealth;
            maxHp = p.maxHealth;
            gold = p.gold;
            deck = copyDeck(p.masterDeck);
            relics = p.relics != null ? new ArrayList<>(p.relics) : new ArrayList<>();
        }
    }

    /** One sim choice: index in the Rust option list + text hints used to
     *  match the real game's button to this choice. */
    private static class ChoiceDef {
        final int simChoice;
        final String[] hints;
        ChoiceDef(int simChoice, String... hints) {
            this.simChoice = simChoice;
            this.hints = hints;
        }
    }

    // =========================================================================
    // Public API
    // =========================================================================

    /** Map a real-game event + option-index to a sim choice (-1 = no-op/leave).
     *  Returns null when the event class is unknown to the model. */
    public static Integer mapOptionToSimChoice(com.megacrit.cardcrawl.events.AbstractEvent event,
                                               int optionIndex, String optionText) {
        if (event == null) return null;
        String cls = event.getClass().getSimpleName().toLowerCase();
        ChoiceDef[] defs = choiceDefs(cls);
        if (defs == null) return null; // unknown event -> caller falls back
        return mapOptionToSimChoice(cls, optionIndex, optionText);
    }

    /** Map an event key + option-index to a sim choice (-1 = no-op/leave). */
    public static int mapOptionToSimChoice(String eventClassLower, int optionIndex, String optionText) {
        ChoiceDef[] defs = choiceDefs(eventClassLower);
        if (defs == null) return optionIndex;

        String text = optionText == null ? "" : norm(optionText);
        // Text-based match first (robust against real-game ordering drift).
        for (ChoiceDef d : defs) {
            for (String h : d.hints) {
                if (!h.isEmpty() && text.contains(h)) return d.simChoice;
            }
        }
        // Positional fallback within the modeled option count.
        if (optionIndex < defs.length) return defs[optionIndex].simChoice;
        return -1; // extra trailing buttons (Leave/Proceed) -> no-op
    }

    /** Apply the sim choice to a copy of the player's state. Mirrors
     *  events.rs resolve_choice, choice-index semantics included. */
    public static Outcome apply(AbstractPlayer p, String eventClassLower, int simChoice) {
        Outcome o = new Outcome(p);
        if (simChoice < 0) return o; // leave / no-op
        int asc = getAscensionLevel();
        boolean a15 = asc >= 15;

        switch (matchEvent(eventClassLower)) {
            // === Act 1 ===
            case "scrapooze":
                o.hp = Math.max(1, o.hp - (a15 ? 5 : 3));
                break; // 25% relic omitted (most-likely branch = no relic)
            case "goldenwing":
                if (simChoice == 0) { o.hp = Math.max(1, o.hp - 7); removeFirstStrike(o.deck); }
                else if (simChoice == 1) o.gold += 65;
                break;
            case "worldofgoop":
                if (simChoice == 0) { o.gold += 75; o.hp = Math.max(1, o.hp - 11); }
                break;
            case "livingwall":
                if (simChoice == 0) removeFirstStrikeOrDefend(o.deck);
                else if (simChoice == 1) upgradeFirst(o.deck);
                break; // choice 2 (transform) not modeled in sim
            case "bigfish":
                if (simChoice == 0) o.hp = Math.min(o.maxHp, o.hp + o.maxHp / 3);
                else if (simChoice == 1) { o.maxHp += 5; o.hp += 5; }
                else { addRelic(o, "Anchor"); addCard(o.deck, "Regret"); }
                break;
            case "shininglight":
                if (simChoice == 0) {
                    int dmg = Math.round(o.maxHp * (a15 ? 0.30f : 0.20f));
                    o.hp = Math.max(1, o.hp - dmg);
                    upgradeN(o.deck, 2);
                }
                break;
            case "thecleric": {
                int purgeCost = a15 ? 75 : 50;
                if (simChoice == 0 && o.gold >= 35) {
                    o.gold -= 35;
                    o.hp = Math.min(o.maxHp, o.hp + (int) (o.maxHp * 0.25f));
                } else if (simChoice == 1 && o.gold >= purgeCost) {
                    o.gold -= purgeCost;
                    removeFirstStrike(o.deck);
                }
                break;
            }
            case "mushrooms":
                if (simChoice == 0) {
                    addRelic(o, "Odd Mushroom");
                    o.hp = Math.max(1, o.hp - 8);
                } else if (simChoice == 1) {
                    o.hp = Math.min(o.maxHp, o.hp + (int) (o.maxHp * 0.25f));
                    addCard(o.deck, "Parasite");
                }
                break;
            case "deadadventurer":
                if (simChoice == 0) { o.gold += 30; addRelic(o, "Vajra"); }
                break;
            case "womaninblue":
                if (simChoice == 0 && o.gold >= 20) o.gold -= 20;
                else if (simChoice == 1 && o.gold >= 30) o.gold -= 30;
                break; // random potions omitted (identity unknowable)
            case "goldenidol":
                if (simChoice == 0) {
                    o.hp = Math.max(1, o.hp - (int) (o.maxHp * (a15 ? 0.35f : 0.25f)));
                    addRelic(o, "Golden Idol");
                }
                break;
            case "facetrader":
                if (simChoice == 0) {
                    int dmg = Math.max(1, o.maxHp / 10);
                    o.hp = Math.max(1, o.hp - dmg);
                    o.gold += (a15 ? 50 : 75);
                } else if (simChoice == 1) {
                    addRelic(o, "Cultist Head");
                }
                break;
            case "ssserpent":
                if (simChoice == 0) { o.gold += (a15 ? 150 : 175); addCard(o.deck, "Doubt"); }
                break;
            case "accursedblacksmith":
                if (simChoice == 0) { upgradeFirst(o.deck); }
                else if (simChoice == 1) { addRelic(o, "Warped Tongs"); addCard(o.deck, "Pain"); }
                break;
            case "bonfirespirits":
                if (simChoice == 0) removeFirstStrike(o.deck);
                else if (simChoice == 1) removeFirstDefend(o.deck);
                break;
            case "duplicator": {
                AbstractCard dup = findPriorityCard(o.deck,
                        new String[]{"Demon Form", "Immolate", "Whirlwind", "Offering", "Impervious"});
                if (dup == null && !o.deck.isEmpty()) dup = o.deck.get(0);
                if (dup != null) o.deck.add(copyCard(dup));
                break;
            }
            case "purifier":
                removeFirstStrike(o.deck);
                break;
            case "upgradeshrine":
                upgradeFirst(o.deck);
                break;
            case "wheelofchange":
                o.gold += 25; // EV approximation, matches events.rs
                break;
            case "thelab":
                break; // 3/2 random potions omitted

            // === Act 2 ===
            case "councilofghosts":
                if (simChoice == 0) {
                    o.maxHp = Math.max(1, o.maxHp / 2);
                    o.hp = Math.min(o.hp, o.maxHp);
                    int nApp = a15 ? 3 : 5;
                    for (int i = 0; i < nApp; i++) addCard(o.deck, "Apparition");
                }
                break;
            case "vampires":
                if (simChoice == 0) {
                    o.maxHp = Math.max(1, (int) (o.maxHp * 0.70f));
                    o.hp = Math.min(o.hp, o.maxHp);
                    o.deck.removeIf(EventOutcomeModel::isStrike);
                    for (int i = 0; i < 5; i++) addCard(o.deck, "Bite");
                }
                break;
            case "drugdealer":
                if (simChoice == 0) addCard(o.deck, "J.A.X.");
                else if (simChoice == 1) {
                    removeFirstStrikeOrDefend(o.deck);
                    addCard(o.deck, "Iron Wave");
                    removeFirstStrikeOrDefend(o.deck);
                    addCard(o.deck, "Carnage");
                }
                else if (simChoice == 2) addRelic(o, "Mutagenic Strength");
                break;
            case "addict":
                if (simChoice == 0 && o.gold >= 85) { o.gold -= 85; addRelic(o, "Anchor"); }
                break;
            case "nest":
                if (simChoice == 0) o.gold += (a15 ? 50 : 99);
                else if (simChoice == 1) { o.hp -= 6; addCard(o.deck, "Ritual Dagger"); }
                break;
            case "thelibrary":
                if (simChoice == 0) addCard(o.deck, "Carnage"); // representative of 20-card pool draft pick
                else if (simChoice == 1) o.hp = Math.min(o.maxHp, o.hp + Math.round(o.maxHp * (a15 ? 0.20f : 0.33f)));
                break;
            case "themausoleum":
                if (simChoice == 0) { addRelic(o, "Anchor"); addCard(o.deck, "Writhe"); }
                break;
            case "colosseum":
                if (simChoice == 1) { addRelic(o, "Nunchaku"); o.hp -= 36; o.gold += 100; }
                break;
            case "thejoust":
                if (simChoice == 0) o.gold += 125; // EV of the 70% bet
                break;
            case "maskedbandits":
                if (simChoice == 0) { o.gold = 0; }
                else if (simChoice == 1) { addRelic(o, "Red Mask"); o.hp -= 12; }
                break;
            case "forgottenaltar":
                if (simChoice == 0) {
                    removeRelic(o, "Golden Idol");
                    addRelic(o, "Bloody Idol");
                } else if (simChoice == 1) {
                    int dmg = Math.round(o.maxHp * (a15 ? 0.35f : 0.25f));
                    o.maxHp += 5;
                    o.hp -= dmg;
                } else if (simChoice == 2) {
                    addCard(o.deck, "Decay");
                }
                break;
            case "cursedtome":
                if (simChoice == 0) { o.hp -= (a15 ? 21 : 16); addRelic(o, "Necronomicon"); addCard(o.deck, "Necronomicurse"); }
                break;
            case "backtobasics":
                if (simChoice == 1) upgradeAllStrikesAndDefends(o.deck);
                else if (simChoice == 0) removeFirstStrike(o.deck);
                break;
            case "knowingskull":
                if (simChoice == 0) { o.gold += 90; o.hp -= 6; }
                else if (simChoice == 1) o.hp -= 5; // potion omitted
                break;

            // === Act 3 ===
            case "mindbloom":
                if (simChoice == 0) {
                    addRelic(o, "Pear");
                    o.gold += (asc >= 13 ? 25 : 50);
                } else if (simChoice == 1) {
                    upgradeAll(o.deck);
                    addRelic(o, "Mark of the Bloom");
                } else if (simChoice == 2) {
                    int fl = getFloorNum();
                    if (fl <= 40) {
                        o.gold += 999;
                        addCard(o.deck, "Normality");
                        addCard(o.deck, "Normality");
                    } else {
                        o.hp = o.maxHp;
                        addCard(o.deck, "Doubt");
                    }
                }
                break;
            case "ensorystone":
            case "sensory":
                if (simChoice == 1) o.hp = Math.max(1, o.hp - 5);
                else if (simChoice == 2) o.hp = Math.max(1, o.hp - 10);
                for (int i = 0; i <= simChoice && simChoice < 3; i++) addCard(o.deck, "Apotheosis");
                break; // representative colorless (identity random in Rust)
            case "falling":
                if (simChoice == 0) removeFirstSkill(o.deck);
                else if (simChoice == 1) removeFirstPower(o.deck);
                else if (simChoice == 2) removeFirstAttack(o.deck);
                break;
            case "windinghalls":
                if (simChoice == 0) {
                    o.hp = Math.max(1, o.hp - Math.round(o.maxHp * (a15 ? 0.18f : 0.125f)));
                    addCard(o.deck, "Madness");
                    addCard(o.deck, "Madness");
                } else if (simChoice == 1) {
                    o.hp = Math.min(o.maxHp, o.hp + Math.round(o.maxHp * (a15 ? 0.20f : 0.25f)));
                    addCard(o.deck, "Writhe");
                } else if (simChoice == 2) {
                    int maxLoss = Math.max(1, (int) (o.maxHp * 0.05f));
                    o.maxHp = Math.max(1, o.maxHp - maxLoss);
                    o.hp = Math.min(o.hp, o.maxHp);
                }
                break;
            case "moaihead":
                if (simChoice == 0) {
                    int loss = Math.round(o.maxHp * (a15 ? 0.18f : 0.125f));
                    o.maxHp = Math.max(1, o.maxHp - loss);
                    o.hp = o.maxHp;
                } else if (simChoice == 1) {
                    removeRelic(o, "Golden Idol");
                    o.gold += 333;
                }
                break;
            case "mysterioussphere":
                if (simChoice == 0) {
                    o.hp = Math.max(1, o.hp - 18);
                    o.gold += 50;
                    addRelic(o, "Du-Vu Doll");
                }
                break;

            // === Canonical Missing Events & Shrines ===
            case "tombredmask":
                if (simChoice == 0) {
                    if (hasRelic(o, "Red Mask")) {
                        o.gold += 222;
                    }
                } else if (simChoice == 1) {
                    o.gold = 0;
                    addRelic(o, "Red Mask");
                }
                break;
            case "secretportal":
                // Option 0: Enter portal (teleports to boss).
                // Option 1: Leave.
                break;
            case "transmorgrifier":
                if (simChoice == 0) {
                    removeFirstStrikeOrDefend(o.deck);
                    addCard(o.deck, "Iron Wave");
                }
                break;
            case "fountainofcleansing":
                if (simChoice == 0) {
                    o.deck.removeIf(c -> c.type == AbstractCard.CardType.CURSE && !isUnremovableCurse(c));
                }
                break;
            case "designer": {
                int adjCost = a15 ? 50 : 40;
                int cleanCost = a15 ? 75 : 60;
                int fullCost = a15 ? 110 : 90;
                int punchDmg = a15 ? 5 : 3;
                if (simChoice == 0 && o.gold >= adjCost) {
                    o.gold -= adjCost;
                    upgradeFirst(o.deck);
                } else if (simChoice == 1 && o.gold >= cleanCost) {
                    o.gold -= cleanCost;
                    removeFirstStrikeOrDefend(o.deck);
                } else if (simChoice == 2 && o.gold >= fullCost) {
                    o.gold -= fullCost;
                    removeFirstStrikeOrDefend(o.deck);
                    upgradeFirst(o.deck);
                } else if (simChoice == 3) {
                    o.hp = Math.max(1, o.hp - punchDmg);
                }
                break;
            }
            case "nloth":
                if (simChoice == 0) {
                    if (!o.relics.isEmpty()) {
                        o.relics.remove(0);
                    }
                    addRelic(o, "Nloth's Gift");
                }
                break;
            case "beggar":
                if (simChoice == 0 && o.gold >= 75) {
                    o.gold -= 75;
                    removeFirstStrikeOrDefend(o.deck);
                }
                break;
            case "wemeetagain":
                if (simChoice == 0) {
                    addRelic(o, "Pen Nib");
                } else if (simChoice == 1 && o.gold >= 50) {
                    o.gold -= 50;
                    addRelic(o, "Happy Flower");
                }
                break;
            default:
                break; // unknown -> no change
        }
        return o;
    }

    /** Hint tables per event: how real-game buttons map to sim choices. */
    private static ChoiceDef[] choiceDefs(String cls) {
        switch (matchEvent(cls)) {
            case "scrapooze":        return new ChoiceDef[]{ new ChoiceDef(0, "reach", "inside"), new ChoiceDef(-1, "leave") };
            case "goldenwing":       return new ChoiceDef[]{ new ChoiceDef(0, "remov"), new ChoiceDef(1, "gold", "gather"), new ChoiceDef(-1, "leave") };
            case "worldofgoop":      return new ChoiceDef[]{ new ChoiceDef(0, "gold", "gather"), new ChoiceDef(-1, "leave") };
            case "livingwall":       return new ChoiceDef[]{ new ChoiceDef(0, "forget"), new ChoiceDef(1, "grow", "upgrade"), new ChoiceDef(-1, "change", "transform") };
            case "bigfish":          return new ChoiceDef[]{ new ChoiceDef(0, "banana"), new ChoiceDef(1, "donut"), new ChoiceDef(2, "box") };
            case "shininglight":     return new ChoiceDef[]{ new ChoiceDef(0, "enter"), new ChoiceDef(-1, "leave") };
            case "thecleric":        return new ChoiceDef[]{ new ChoiceDef(0, "heal"), new ChoiceDef(1, "purify"), new ChoiceDef(-1, "leave") };
            case "mushrooms":        return new ChoiceDef[]{ new ChoiceDef(0, "step", "stomp", "fight"), new ChoiceDef(1, "eat", "heal", "parasite") };
            case "deadadventurer":   return new ChoiceDef[]{ new ChoiceDef(0, "search"), new ChoiceDef(-1, "leave") };
            case "womaninblue":      return new ChoiceDef[]{ new ChoiceDef(0, "small", "one potion", "20"), new ChoiceDef(1, "two", "large", "30"), new ChoiceDef(-1, "leave") };
            case "goldenidol":       return new ChoiceDef[]{ new ChoiceDef(0, "idol", "take"), new ChoiceDef(-1, "leave", "run") };
            case "facetrader":       return new ChoiceDef[]{ new ChoiceDef(0, "touch"), new ChoiceDef(1, "trade"), new ChoiceDef(-1, "leave", "ignore") };
            case "ssserpent":        return new ChoiceDef[]{ new ChoiceDef(0, "agree", "accept", "yes"), new ChoiceDef(-1, "refuse", "no", "disagree") };
            case "accursedblacksmith": return new ChoiceDef[]{ new ChoiceDef(0, "forge"), new ChoiceDef(1, "rummage"), new ChoiceDef(-1, "leave") };
            case "bonfirespirits":   return new ChoiceDef[]{ new ChoiceDef(0, "strike", "offer"), new ChoiceDef(1, "defend") };
            case "duplicator":       return new ChoiceDef[]{ new ChoiceDef(0, "duplicate", "bless", "pray") };
            case "purifier":         return new ChoiceDef[]{ new ChoiceDef(0, "remove", "purify", "pray") };
            case "upgradeshrine":    return new ChoiceDef[]{ new ChoiceDef(0, "upgrade", "pray", "bless") };
            case "wheelofchange":    return new ChoiceDef[]{ new ChoiceDef(0, "spin", "button") };
            case "thelab":           return new ChoiceDef[]{ new ChoiceDef(0, "search", "examine") };
            case "councilofghosts":  return new ChoiceDef[]{ new ChoiceDef(0, "accept"), new ChoiceDef(-1, "refuse") };
            case "vampires":         return new ChoiceDef[]{ new ChoiceDef(0, "accept", "become"), new ChoiceDef(-1, "refuse", "leave") };
            case "drugdealer":       return new ChoiceDef[]{ new ChoiceDef(0, "j.a.x", "jax", "test"), new ChoiceDef(1, "subject", "transform"), new ChoiceDef(2, "mutagen", "ingest") };
            case "addict":           return new ChoiceDef[]{ new ChoiceDef(0, "pawn", "gold", "85"), new ChoiceDef(-1, "leave", "ignore") };
            case "nest":             return new ChoiceDef[]{ new ChoiceDef(0, "gold", "steal"), new ChoiceDef(1, "dagger", "ritual") };
            case "thelibrary":       return new ChoiceDef[]{ new ChoiceDef(0, "read"), new ChoiceDef(1, "sleep") };
            case "themausoleum":     return new ChoiceDef[]{ new ChoiceDef(0, "open", "coffin"), new ChoiceDef(-1, "leave") };
            case "colosseum":        return new ChoiceDef[]{ new ChoiceDef(-1, "coward", "run", "escape"), new ChoiceDef(1, "fight", "glory", "victory") };
            case "thejoust":         return new ChoiceDef[]{ new ChoiceDef(0, "bet", "watch", "murderer"), new ChoiceDef(-1, "leave") };
            case "maskedbandits":     return new ChoiceDef[]{ new ChoiceDef(0, "pay", "gold"), new ChoiceDef(1, "fight", "red mask") };
            case "forgottenaltar":   return new ChoiceDef[]{ new ChoiceDef(0, "idol", "sacrifice", "golden"), new ChoiceDef(1, "offer", "blood", "shed"), new ChoiceDef(2, "desecrate", "decay", "smash") };
            case "cursedtome":       return new ChoiceDef[]{ new ChoiceDef(0, "read"), new ChoiceDef(-1, "leave", "stop") };
            case "backtobasics":     return new ChoiceDef[]{ new ChoiceDef(0, "elegance"), new ChoiceDef(1, "simplicity") };
            case "knowingskull":     return new ChoiceDef[]{ new ChoiceDef(0, "success", "riches", "gold"), new ChoiceDef(1, "potion", "invigoration"), new ChoiceDef(-1, "leave", "escape") };
            case "mindbloom":        return new ChoiceDef[]{ new ChoiceDef(0, "war"), new ChoiceDef(1, "awake", "peace"), new ChoiceDef(2, "rich", "healthy", "fortune") };
            case "ensorystone":
            case "sensory":          return new ChoiceDef[]{ new ChoiceDef(0, "vivid", "1"), new ChoiceDef(1, "colored", "2"), new ChoiceDef(2, "abstract", "3") };
            case "falling":          return new ChoiceDef[]{ new ChoiceDef(0, "skill", "defend"), new ChoiceDef(1, "power"), new ChoiceDef(2, "attack", "strike") };
            case "windinghalls":     return new ChoiceDef[]{ new ChoiceDef(0, "embrace", "madness"), new ChoiceDef(1, "focus"), new ChoiceDef(2, "retrace", "back") };
            case "moaihead":         return new ChoiceDef[]{ new ChoiceDef(0, "jump", "inside"), new ChoiceDef(1, "idol", "offer"), new ChoiceDef(-1, "leave", "step away") };
            case "mysterioussphere": return new ChoiceDef[]{ new ChoiceDef(0, "open"), new ChoiceDef(-1, "leave") };
            case "tombredmask":      return new ChoiceDef[]{ new ChoiceDef(0, "don", "mask", "wear"), new ChoiceDef(1, "offer", "gold", "tribute"), new ChoiceDef(-1, "leave") };
            case "secretportal":     return new ChoiceDef[]{ new ChoiceDef(0, "enter", "portal"), new ChoiceDef(-1, "leave") };
            case "transmorgrifier":  return new ChoiceDef[]{ new ChoiceDef(0, "transform", "pray"), new ChoiceDef(-1, "leave") };
            case "fountainofcleansing": return new ChoiceDef[]{ new ChoiceDef(0, "drink"), new ChoiceDef(-1, "leave") };
            case "designer":         return new ChoiceDef[]{ new ChoiceDef(0, "adjustment", "upgrade"), new ChoiceDef(1, "clean", "remove"), new ChoiceDef(2, "full service"), new ChoiceDef(3, "punch") };
            case "nloth":            return new ChoiceDef[]{ new ChoiceDef(0, "offer", "give", "relic"), new ChoiceDef(-1, "leave", "refuse") };
            case "beggar":           return new ChoiceDef[]{ new ChoiceDef(0, "offer", "give", "gold", "75"), new ChoiceDef(-1, "leave") };
            case "wemeetagain":      return new ChoiceDef[]{ new ChoiceDef(0, "potion", "give potion"), new ChoiceDef(1, "gold", "50"), new ChoiceDef(-1, "leave", "attack") };
            default:                 return null;
        }
    }

    /** Normalize real-game event class names to the sim event key. */
    private static String matchEvent(String clsLower) {
        if (clsLower.contains("scrapooze")) return "scrapooze";
        if (clsLower.contains("goldenwing")) return "goldenwing";
        if (clsLower.contains("goop")) return "worldofgoop";
        if (clsLower.contains("livingwall")) return "livingwall";
        if (clsLower.contains("bigfish")) return "bigfish";
        if (clsLower.contains("shininglight")) return "shininglight";
        if (clsLower.contains("cleric")) return "thecleric";
        if (clsLower.contains("mushroom")) return "mushrooms";
        if (clsLower.contains("deadadventurer")) return "deadadventurer";
        if (clsLower.contains("match")) return "matchandkeep"; // minigame, never scored
        if (clsLower.contains("womaninblue")) return "womaninblue";
        if (clsLower.contains("goldenidol")) return "goldenidol";
        if (clsLower.contains("facetrader")) return "facetrader";
        if (clsLower.contains("sserpent")) return "ssserpent";
        if (clsLower.contains("blacksmith")) return "accursedblacksmith";
        if (clsLower.contains("bonfire")) return "bonfirespirits";
        if (clsLower.contains("duplicator")) return "duplicator";
        if (clsLower.contains("purifier")) return "purifier";
        if (clsLower.contains("upgradeshrine")) return "upgradeshrine";
        if (clsLower.contains("wheel")) return "wheelofchange"; // minigame, never scored
        if (clsLower.contains("lab")) return "thelab";
        if (clsLower.contains("council")) return "councilofghosts";
        if (clsLower.contains("vampire")) return "vampires";
        if (clsLower.contains("drugdealer")) return "drugdealer";
        if (clsLower.contains("addict")) return "addict";
        if (clsLower.contains("nest")) return "nest";
        if (clsLower.contains("library")) return "thelibrary";
        if (clsLower.contains("mausoleum")) return "themausoleum";
        if (clsLower.contains("colosseum")) return "colosseum";
        if (clsLower.contains("joust")) return "thejoust";
        if (clsLower.contains("maskedbandit") || clsLower.contains("bandit")) return "maskedbandits";
        if (clsLower.contains("forgottenaltar")) return "forgottenaltar";
        if (clsLower.contains("cursedtome")) return "cursedtome";
        if (clsLower.contains("backtobasics")) return "backtobasics";
        if (clsLower.contains("knowingskull")) return "knowingskull";
        if (clsLower.contains("mindbloom")) return "mindbloom";
        if (clsLower.contains("sensory")) return "sensory";
        if (clsLower.contains("falling")) return "falling";
        if (clsLower.contains("windinghall")) return "windinghalls";
        if (clsLower.contains("moai")) return "moaihead";
        if (clsLower.contains("sphere")) return "mysterioussphere";
        if (clsLower.contains("tomb") || clsLower.contains("redmask")) return "tombredmask";
        if (clsLower.contains("portal")) return "secretportal";
        if (clsLower.contains("transmorgrifier")) return "transmorgrifier";
        if (clsLower.contains("fountain")) return "fountainofcleansing";
        if (clsLower.contains("designer")) return "designer";
        if (clsLower.contains("nloth")) return "nloth";
        if (clsLower.contains("beggar")) return "beggar";
        if (clsLower.contains("wemeetagain") || clsLower.contains("meetagain")) return "wemeetagain";
        return "unknown";
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private static String norm(String s) {
        return s.toLowerCase().replace("[", "").replace("]", "");
    }

    private static List<AbstractCard> copyDeck(CardGroup deck) {
        List<AbstractCard> out = new ArrayList<>();
        if (deck == null) return out;
        for (AbstractCard c : deck.group) out.add(copyCard(c));
        return out;
    }

    private static AbstractCard copyCard(AbstractCard c) {
        try {
            return c.makeStatEquivalentCopy();
        } catch (Exception e) {
            return c.makeCopy();
        }
    }

    private static boolean isStrike(AbstractCard c) {
        return c.cardID != null && c.cardID.toLowerCase().startsWith("strike");
    }

    private static boolean isDefend(AbstractCard c) {
        return c.cardID != null && c.cardID.toLowerCase().startsWith("defend");
    }

    private static void removeFirstStrike(List<AbstractCard> deck) {
        for (int i = 0; i < deck.size(); i++) {
            if (isStrike(deck.get(i))) { deck.remove(i); return; }
        }
    }

    private static void removeFirstDefend(List<AbstractCard> deck) {
        for (int i = 0; i < deck.size(); i++) {
            if (isDefend(deck.get(i))) { deck.remove(i); return; }
        }
    }

    private static void removeFirstStrikeOrDefend(List<AbstractCard> deck) {
        for (int i = 0; i < deck.size(); i++) {
            if (isStrike(deck.get(i)) || isDefend(deck.get(i))) { deck.remove(i); return; }
        }
    }

    private static void upgradeFirst(List<AbstractCard> deck) {
        for (AbstractCard c : deck) {
            if (!c.upgraded && c.canUpgrade()) { c.upgrade(); return; }
        }
    }

    private static void upgradeN(List<AbstractCard> deck, int n) {
        int done = 0;
        for (AbstractCard c : deck) {
            if (done >= n) break;
            if (!c.upgraded && c.canUpgrade()) { c.upgrade(); done++; }
        }
    }

    private static void upgradeAll(List<AbstractCard> deck) {
        for (AbstractCard c : deck) if (!c.upgraded && c.canUpgrade()) c.upgrade();
    }

    private static void upgradeAllStrikesAndDefends(List<AbstractCard> deck) {
        for (AbstractCard c : deck) {
            if ((isStrike(c) || isDefend(c)) && !c.upgraded && c.canUpgrade()) c.upgrade();
        }
    }

    private static AbstractCard findPriorityCard(List<AbstractCard> deck, String[] priorityIds) {
        for (String id : priorityIds) {
            for (AbstractCard c : deck) {
                if (id.equalsIgnoreCase(c.cardID)) return c;
            }
        }
        return null;
    }

    private static void addCard(List<AbstractCard> deck, String cardId) {
        addCard(deck, cardId, false);
    }

    private static void addCard(List<AbstractCard> deck, String cardId, boolean upgraded) {
        try {
            AbstractCard c = lookupCard(cardId);
            if (c == null) {
                // Rust uses space-free names for a few cards; retry normalized.
                c = lookupCard(cardId.replace(" ", ""));
            }
            if (c != null) {
                if (upgraded && c.canUpgrade()) c.upgrade();
                deck.add(c);
            } else {
                System.out.println("[STS-AI] EventOutcomeModel: unknown card id " + cardId);
            }
        } catch (Exception e) {
            System.out.println("[STS-AI] EventOutcomeModel: card add failed for " + cardId + ": " + e);
        }
    }

    /** Reflective CardLibrary.getCopy — CardLibrary is absent from the compile
     *  stub jar but present in the real game at runtime. */
    private static AbstractCard lookupCard(String cardId) {
        try {
            Class<?> lib = Class.forName("com.megacrit.cardcrawl.cards.CardLibrary");
            java.lang.reflect.Method m = lib.getMethod("getCopy", String.class);
            return (AbstractCard) m.invoke(null, cardId);
        } catch (Throwable t) {
            return null;
        }
    }

    private static void addRelic(Outcome o, String relicId) {
        try {
            AbstractRelic r = lookupRelic(relicId);
            if (r == null) {
                r = lookupRelic(relicId.replace(" ", ""));
            }
            if (r != null) o.relics.add(r.makeCopy());
            else System.out.println("[STS-AI] EventOutcomeModel: unknown relic id " + relicId);
        } catch (Exception e) {
            System.out.println("[STS-AI] EventOutcomeModel: relic add failed for " + relicId + ": " + e);
        }
    }

    /** Reflective RelicLibrary.getRelic — same stub-jar reason as lookupCard. */
    private static AbstractRelic lookupRelic(String relicId) {
        try {
            Class<?> lib = Class.forName("com.megacrit.cardcrawl.relics.RelicLibrary");
            java.lang.reflect.Method m = lib.getMethod("getRelic", String.class);
            return (AbstractRelic) m.invoke(null, relicId);
        } catch (Throwable t) {
            return null;
        }
    }

    private static boolean hasRelic(AbstractPlayer p, String relicId) {
        if (p == null) return false;
        try {
            if (p.hasRelic(relicId) || p.hasRelic(relicId.replace(" ", ""))) return true;
        } catch (Throwable ignored) {}
        if (p.relics == null) return false;
        String target = relicId.replace(" ", "").toLowerCase();
        for (AbstractRelic r : p.relics) {
            if (r != null && r.relicId != null && (r.relicId.equalsIgnoreCase(relicId) || r.relicId.replace(" ", "").equalsIgnoreCase(target))) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasRelic(Outcome o, String relicId) {
        if (o == null || o.relics == null) return false;
        String target = relicId.replace(" ", "").toLowerCase();
        for (AbstractRelic r : o.relics) {
            if (r != null && r.relicId != null && (r.relicId.equalsIgnoreCase(relicId) || r.relicId.replace(" ", "").equalsIgnoreCase(target))) {
                return true;
            }
        }
        return false;
    }

    private static void removeRelic(Outcome o, String relicId) {
        if (o == null || o.relics == null) return;
        String target = relicId.replace(" ", "").toLowerCase();
        for (int i = 0; i < o.relics.size(); i++) {
            AbstractRelic r = o.relics.get(i);
            if (r != null && r.relicId != null && (r.relicId.equalsIgnoreCase(relicId) || r.relicId.replace(" ", "").equalsIgnoreCase(target))) {
                o.relics.remove(i);
                return;
            }
        }
    }

    private static void removeFirstSkill(List<AbstractCard> deck) {
        if (deck == null) return;
        for (int i = 0; i < deck.size(); i++) {
            if (deck.get(i).type == AbstractCard.CardType.SKILL) { deck.remove(i); return; }
        }
    }

    private static void removeFirstPower(List<AbstractCard> deck) {
        if (deck == null) return;
        for (int i = 0; i < deck.size(); i++) {
            if (deck.get(i).type == AbstractCard.CardType.POWER) { deck.remove(i); return; }
        }
    }

    private static void removeFirstAttack(List<AbstractCard> deck) {
        if (deck == null) return;
        for (int i = 0; i < deck.size(); i++) {
            if (deck.get(i).type == AbstractCard.CardType.ATTACK) { deck.remove(i); return; }
        }
    }

    private static boolean isUnremovableCurse(AbstractCard c) {
        if (c == null || c.cardID == null) return false;
        String id = c.cardID.toLowerCase();
        return id.contains("ascendersbane") || id.contains("curseofthebell") || id.contains("necronomicurse");
    }

    private static int getFloorNum() {
        try {
            return com.megacrit.cardcrawl.dungeons.AbstractDungeon.floorNum;
        } catch (Throwable t) {
            return 38;
        }
    }

    private static int getAscensionLevel() {
        try {
            return com.megacrit.cardcrawl.dungeons.AbstractDungeon.ascensionLevel;
        } catch (Throwable t) {
            return 0;
        }
    }

    /**
     * 3-Tier Macro Event Decision Engine in Java.
     * Evaluates candidate options across survival hard vetoes (Tier 1),
     * synergy overrides (Tier 2), and multi-attribute utility scoring (Tier 3).
     * Eliminates hardcoded option 0 across all real-game event screens.
     */
    public static int evalSafeButtonChoice(AbstractPlayer p, String eventName, List<LargeDialogOptionButton> options) {
        if (options == null || options.isEmpty()) return -1;
        if (p == null) {
            for (int i = 0; i < options.size(); i++) {
                if (!options.get(i).isDisabled) return i;
            }
            return -1;
        }

        String evKey = matchEvent(eventName.toLowerCase());
        int curHp = p.currentHealth;
        int maxHp = Math.max(1, p.maxHealth);
        float hpRatio = (float) curHp / maxHp;
        boolean hasOmamori = hasRelic(p, "Omamori");
        boolean hasBloom = hasRelic(p, "Mark of the Bloom") || hasRelic(p, "MarkOfTheBloom");
        boolean hasGoldenIdol = hasRelic(p, "Golden Idol") || hasRelic(p, "GoldenIdol");
        boolean hasRedMask = hasRelic(p, "Red Mask") || hasRelic(p, "RedMask");
        int floor = getFloorNum();

        boolean hasBasicStrike = p.masterDeck != null && p.masterDeck.group.stream().anyMatch(EventOutcomeModel::isStrike);
        boolean hasBasicDefend = p.masterDeck != null && p.masterDeck.group.stream().anyMatch(EventOutcomeModel::isDefend);
        boolean hasRemovableCurse = p.masterDeck != null && p.masterDeck.group.stream().anyMatch(c ->
                c.type == AbstractCard.CardType.CURSE && !isUnremovableCurse(c));
        int unupgradedBasics = p.masterDeck != null ? (int) p.masterDeck.group.stream().filter(c ->
                !c.upgraded && (isStrike(c) || isDefend(c))).count() : 0;

        int n = options.size();
        int[] simChoices = new int[n];
        for (int i = 0; i < n; i++) {
            LargeDialogOptionButton btn = options.get(i);
            if (btn == null || btn.isDisabled) {
                simChoices[i] = -999;
            } else {
                simChoices[i] = mapOptionToSimChoice(evKey, i, btn.msg);
            }
        }

        // =====================================================================
        // Tier 2: Synergy Overrides (Deterministic High-Value Plays)
        // =====================================================================
        Integer synergyChoice = null;
        switch (evKey) {
            case "bigfish":
                if (curHp >= (int) (maxHp * 0.90f)) synergyChoice = 1; // Donut (+5 max HP)
                else if (curHp <= (int) (maxHp * 0.65f)) synergyChoice = 0; // Banana (heal)
                break;
            case "moaihead":
                if (hasGoldenIdol) synergyChoice = 1; // Offer Golden Idol (+333 gold)
                else if (((maxHp - curHp) > 35 || curHp <= (int) (maxHp * 0.35f)) && !hasBloom) synergyChoice = 0; // Jump inside (heal full)
                else synergyChoice = -1; // Leave
                break;
            case "forgottenaltar":
                if (hasGoldenIdol) synergyChoice = 0; // Bloody Idol
                break;
            case "tombredmask":
                if (hasRedMask) synergyChoice = 0; // Don Mask (+222 gold)
                else if (p.gold <= 50) synergyChoice = 1;
                else synergyChoice = -1; // Leave
                break;
            case "fountainofcleansing":
                if (hasRemovableCurse) synergyChoice = 0; // Drink
                else synergyChoice = -1; // Leave
                break;
            case "bonfirespirits":
                if (hasBasicStrike) synergyChoice = 0;
                else if (hasBasicDefend) synergyChoice = 1;
                break;
            case "wemeetagain":
                boolean hasPot = p.potions != null && p.potions.stream().anyMatch(pot ->
                        pot != null && pot.ID != null && !pot.ID.equals("Potion Slot"));
                if (hasPot) {
                    synergyChoice = 0; // Pen Nib
                } else if (p.gold >= 50) {
                    synergyChoice = 1; // Happy Flower
                } else {
                    synergyChoice = -1; // Leave
                }
                break;
            case "designer":
                if (p.gold >= 90 && (hasBasicStrike || hasBasicDefend)) synergyChoice = 2; // Full service
                else if (p.gold >= 60 && (hasBasicStrike || hasBasicDefend)) synergyChoice = 1; // Clean up
                else if (p.gold >= 40) synergyChoice = 0; // Adjustments
                else if (curHp > 3) synergyChoice = 3; // Punch
                break;
            case "backtobasics":
                if (unupgradedBasics >= 3) synergyChoice = 1; // Simplicity
                else synergyChoice = 0; // Elegance
                break;
            case "beggar":
                if (p.gold >= 75 && (hasBasicStrike || hasBasicDefend || hasRemovableCurse)) synergyChoice = 0;
                else synergyChoice = -1;
                break;
            case "thelibrary":
                if (curHp <= (int) (maxHp * 0.40f) && !hasBloom) synergyChoice = 1; // Sleep
                else synergyChoice = 0; // Read
                break;
            case "windinghalls":
                if (curHp >= (int) (maxHp * 0.70f) && !hasOmamori) synergyChoice = 2; // Retrace
                break;
            case "mindbloom":
                if (floor <= 40) {
                    if (!hasOmamori) {
                        if (curHp >= (int) (maxHp * 0.90f) && !hasBloom) synergyChoice = 1; // Awake
                        else synergyChoice = 0; // War
                    }
                } else {
                    if (curHp <= (int) (maxHp * 0.50f) && !hasBloom) synergyChoice = 2; // Healthy
                    else if (curHp >= (int) (maxHp * 0.90f) && !hasBloom) synergyChoice = 1; // Awake
                    else synergyChoice = 0; // War
                }
                break;
            case "falling":
                if (hasBasicStrike) synergyChoice = 2;
                else if (hasBasicDefend) synergyChoice = 0;
                break;
            default:
                break;
        }

        if (synergyChoice != null) {
            for (int i = 0; i < n; i++) {
                if (simChoices[i] != -999 && (simChoices[i] == synergyChoice || (synergyChoice == -1 && simChoices[i] < 0))) {
                    return i;
                }
            }
        }

        // =====================================================================
        // Tier 1: Survival Hard Veto
        // =====================================================================
        List<Integer> feasibleIndices = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (simChoices[i] == -999) continue;
            int sc = simChoices[i];
            LargeDialogOptionButton btn = options.get(i);

            int hpLossText = 0;
            if (btn.msg != null) {
                java.util.regex.Matcher mat = java.util.regex.Pattern.compile("lose\\s*#?[a-z]?\\s*(\\d+)\\s*#?[a-z]?\\s*hp", java.util.regex.Pattern.CASE_INSENSITIVE).matcher(btn.msg);
                if (mat.find()) {
                    try { hpLossText = Integer.parseInt(mat.group(1)); } catch (Exception ignored) {}
                }
            }

            Outcome out = apply(p, evKey, sc);
            int deltaHp = out.hp - curHp;
            int hpLoss = Math.max(hpLossText, deltaHp < 0 ? -deltaHp : 0);

            // Veto 1: Immediate lethal damage
            if (hpLoss >= curHp || out.hp <= 0) continue;

            // Veto 2: Critical low HP bleed (<25% or <= 18 HP)
            if ((curHp <= 18 || hpRatio <= 0.25f) && hpLoss > 5 && sc >= 0) {
                if (evKey.equals("cursedtome") || evKey.equals("shininglight") || evKey.equals("goldenidol")
                        || evKey.equals("colosseum") || evKey.equals("mysterioussphere") || evKey.equals("worldofgoop")) {
                    continue;
                }
            }

            // Veto 3: Specific dangerous branches
            boolean a15 = getAscensionLevel() >= 15;
            if (evKey.equals("scrapooze") && sc == 0 && (curHp <= (a15 ? 5 : 3) || curHp <= 6)) continue;
            if (evKey.equals("goldenwing") && sc == 0 && (curHp <= 7 || curHp <= 18)) continue;
            if (evKey.equals("worldofgoop") && sc == 0 && (curHp <= 11 || curHp <= 18)) continue;
            if (evKey.equals("shininglight") && sc == 0 && (curHp <= Math.round(maxHp * (a15 ? 0.30f : 0.20f)) || curHp <= 18)) continue;
            if (evKey.equals("goldenidol") && sc == 0 && (curHp <= (int)(maxHp * (a15 ? 0.35f : 0.25f)) || curHp <= 18)) continue;
            if (evKey.equals("accursedblacksmith") && (sc == 0 || sc == 1) && !hasOmamori) continue;
            if (evKey.equals("councilofghosts") && sc == 0 && maxHp <= 50) continue;
            if (evKey.equals("cursedtome") && sc == 0 && curHp <= (a15 ? 21 : 20)) continue;
            if (evKey.equals("colosseum") && sc == 1 && curHp <= 38) continue;
            if (evKey.equals("mysterioussphere") && sc == 0 && curHp <= 22) continue;
            if (evKey.equals("mindbloom") && sc == 1 && curHp < (int)(maxHp * 0.90f)) continue;
            if (evKey.equals("mindbloom") && sc == 2 && floor <= 40 && !hasOmamori) continue;

            feasibleIndices.add(i);
        }

        if (feasibleIndices.isEmpty()) {
            for (int i = n - 1; i >= 0; i--) {
                if (simChoices[i] != -999) return i;
            }
            return 0;
        }
        if (feasibleIndices.size() == 1) {
            return feasibleIndices.get(0);
        }

        // =====================================================================
        // Tier 3: Multi-Attribute Utility Scoring
        // =====================================================================
        int bestIdx = feasibleIndices.get(0);
        float bestScore = -1e9f;

        for (int idx : feasibleIndices) {
            int sc = simChoices[idx];
            Outcome out = apply(p, evKey, sc);

            int dHp = out.hp - curHp;
            int dMaxHp = out.maxHp - maxHp;
            int dGold = out.gold - p.gold;

            float penaltyMult = 1.0f + 3.5f * (1.0f - hpRatio) * (1.0f - hpRatio);
            float uHp = 0.0f;
            if (dHp < 0) {
                uHp = dHp * penaltyMult * 2.0f;
            } else if (dHp > 0) {
                float effHeal = Math.max(0.0f, Math.min(dHp, maxHp - curHp));
                uHp = effHeal * (1.5f * (1.0f - hpRatio) + 0.5f);
            }

            float uMaxHp = dMaxHp > 0 ? dMaxHp * 8.0f : dMaxHp * 12.0f;
            float goldMult = floor <= 16 ? 1.0f : (floor <= 33 ? 0.8f : 0.5f);
            float uGold = dGold * goldMult * 0.6f;

            float uDeck = 0.0f;
            float curseCost = 0.0f;
            if (out.deck != null && p.masterDeck != null) {
                int cardCountDiff = out.deck.size() - p.masterDeck.size();
                if (cardCountDiff < 0) uDeck += 60.0f;
                else if (cardCountDiff > 0) uDeck += 30.0f;

                for (AbstractCard c : out.deck) {
                    if (c.type == AbstractCard.CardType.CURSE && !isUnremovableCurse(c)) {
                        long inOrig = p.masterDeck.group.stream().filter(orig -> orig.cardID != null && orig.cardID.equals(c.cardID)).count();
                        long inOut = out.deck.stream().filter(cand -> cand.cardID != null && cand.cardID.equals(c.cardID)).count();
                        if (inOut > inOrig) {
                            if (c.cardID != null && (c.cardID.equalsIgnoreCase("Normality") || c.cardID.equalsIgnoreCase("Pain"))) {
                                curseCost += 250.0f;
                            } else {
                                curseCost += 100.0f;
                            }
                        }
                    }
                }
            }
            if (hasOmamori) curseCost = 0.0f;

            float uRelic = 0.0f;
            if (out.relics != null && p.relics != null) {
                int relicDiff = out.relics.size() - p.relics.size();
                if (relicDiff > 0) uRelic += relicDiff * 100.0f;
            }

            float totalScore = uHp + uMaxHp + uGold + uDeck + uRelic - curseCost;
            if (totalScore > bestScore) {
                bestScore = totalScore;
                bestIdx = idx;
            }
        }

        return bestIdx;
    }
}
