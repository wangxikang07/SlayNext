package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.AbstractCreature;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.potions.AbstractPotion;
import com.megacrit.cardcrawl.potions.PotionSlot;
import com.megacrit.cardcrawl.powers.AbstractPower;
import com.megacrit.cardcrawl.ui.panels.EnergyPanel;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Locale;

/** fidelity12 parity experiment: dump every battle decision point.
 *
 * Enabled with -Dstsai.obsdump=1 (parallel_real_run.py forwards the STSAI_OBSDUMP
 * env var). Writes one JSON line per combat decision to obsdump.jsonl in the
 * instance cwd: the FULL 460-dim obs, the 66-dim legal mask, the policy
 * logits, the action the driver chose, and a structured live-state snapshot
 * (same field vocabulary as the search-pilot SYNC protocol) so the state can
 * later be re-encoded by the Rust engine for a bitwise parity check.
 *
 * This is the decisive experiment for the 15-floor real-game plateau: if the
 * model degrades on dumped real obs AND the dump disagrees with a Rust
 * re-encoding of the same state, the hand-written battle encoder is guilty.
 * It is also the acceptance prerequisite for on-device search, which will eat
 * Java-encoded obs every step.
 *
 * SYNC protocol channels (audit B3): the per-pile `*_costs` arrays carry the REAL
 * `AbstractCard.costForTurn`; the "free to play this turn" flags (freeToPlayOnce /
 * FreeAttackPower) live in the parallel `*_free` arrays. The two must NOT be
 * conflated: the Rust engine reads `*_costs` as `Card::cost_override`, so writing a
 * synthetic 0 there changes the cost the injected/search path plays with. */
public final class ObsDumper {
    private static final boolean ENABLED = "1".equals(System.getProperty("stsai.obsdump", "0"));
    private static BufferedWriter writer = null;
    private static long stepCounter = 0;
    /** Identity self-proof: the deploy pipeline writes buildinfo.properties into
     * the jar; embedding it in every dump record lets offline parity tools
     * verify which encoder build actually produced the data (the 57.7%
     * parity investigation showed dumps cannot otherwise prove their jar). */
    private static String BUILD_ID = null;

    private static synchronized String buildId() {
        if (BUILD_ID == null) {
            String tag = "unknown", ts = "?";
            try (java.io.InputStream in = ObsDumper.class.getResourceAsStream("/buildinfo.properties")) {
                if (in != null) {
                    java.util.Properties pr = new java.util.Properties();
                    pr.load(in);
                    tag = pr.getProperty("build.tag", "unknown");
                    ts = pr.getProperty("build.timestamp", "?");
                }
            } catch (Exception ignored) {}
            BUILD_ID = tag + "|" + ts;
        }
        return BUILD_ID;
    }

    private ObsDumper() {}

    public static boolean enabled() { return ENABLED; }

    private static synchronized BufferedWriter writer() throws IOException {
        if (writer == null) {
            File f = new File("obsdump.jsonl");
            writer = new BufferedWriter(new FileWriter(f, true), 1 << 16);
            System.out.println("[STS-AI] ObsDumper ENABLED -> " + f.getAbsolutePath());
        }
        return writer;
    }

    /** Called once per combat decision point, right after policy inference. */
    public static synchronized void dump(float[] obs, float[] mask, float[] logits,
                                         int chosen, AbstractPlayer p) {
        if (!ENABLED) return;
        try {
            StringBuilder sb = new StringBuilder(8192);
            sb.append("{\"step\":").append(stepCounter++)
              .append(",\"t\":").append(System.currentTimeMillis())
              .append(",\"build\":\"").append(buildId()).append('"')
              .append(",\"floor\":").append(AbstractDungeon.floorNum)
              .append(",\"act\":").append(AbstractDungeon.actNum)
              .append(",\"is_hard_or_boss\":").append(obs != null && obs.length > 24 && obs[24] > 0.5f)
              .append(",\"floors_to_boss\":").append(obs != null && obs.length > 25 ? String.format(Locale.US, "%.4f", obs[25]) : "0.0")
              .append(",\"chosen\":").append(chosen)
              .append(",\"energy\":").append(EnergyPanel.getCurrentEnergy())
              // fidelity12 M3: relics feed obs[32..64] and max_energy the energy
              // dim — both required for exact engine re-encoding.
              .append(",\"energy_max\":").append(p.energy == null ? 3 : p.energy.energyMaster)
              .append(",\"relics\":[").append(relicIds(p)).append(']')
              .append(",\"obs\":").append(floats(obs))
              .append(",\"mask\":").append(floats(mask))
              .append(",\"logits\":").append(floats(logits))
              .append(",\"snap\":").append(snapshot(p))
              .append("}\n");
            BufferedWriter w = writer();
            w.write(sb.toString());
            w.flush();
        } catch (Throwable t) {
            // A dump failure must never break combat.
            System.out.println("[STS-AI] ObsDumper error: " + t);
        }
    }

    /** Dump the EXACT JSON the search engine will parse.
     *
     * The search path's whole value depends on BossSnapshotBuilder -> Rust
     * Game::from_sync_state reproducing the live fight. ObsDumper.snapshot is a
     * different (older) vocabulary, so a snapshot-level post-mortem needs the
     * bytes that actually cross the JNI boundary. Written next to obsdump.jsonl
     * and gated by the same -Dstsai.obsdump=1 flag. */
    public static synchronized void dumpSearchState(String snapshotJson) {
        if (!ENABLED) return;
        try {
            File f = new File("snapdump.jsonl");
            try (BufferedWriter w = new BufferedWriter(new FileWriter(f, true), 1 << 16)) {
                w.write("{\"t\":" + System.currentTimeMillis()
                        + ",\"build\":\"" + buildId() + "\""
                        + ",\"act\":" + AbstractDungeon.actNum
                        + ",\"floor\":" + AbstractDungeon.floorNum
                        + ",\"json\":" + snapshotJson + "}\n");
            }
        } catch (Throwable t) {
            System.out.println("[STS-AI] SnapshotDumper error: " + t);
        }
    }

    private static String floats(float[] v) {
        StringBuilder sb = new StringBuilder(v.length * 8);
        sb.append('[');
        for (int i = 0; i < v.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(String.format(Locale.US, "%.4g", v[i]));
        }
        sb.append(']');
        return sb.toString();
    }

    /** Live-state snapshot in the search-pilot SYNC vocabulary. */
    private static String snapshot(AbstractPlayer p) {
        int str = p.hasPower("Strength") ? p.getPower("Strength").amount : 0;
        int dex = p.hasPower("Dexterity") ? p.getPower("Dexterity").amount : 0;
        StringBuilder sb = new StringBuilder(2048);
        sb.append("{\"hp\":").append(p.currentHealth)
          .append(",\"max\":").append(p.maxHealth)
          .append(",\"block\":").append(p.currentBlock)
          .append(",\"str\":").append(str)
          .append(",\"dex\":").append(dex)
          .append(",\"powers\":").append(powers(p))
          .append(",\"stance\":\"").append(p.stance != null ? p.stance.ID : "Neutral").append('"')
          .append(",\"turn\":").append(AbstractDungeon.actionManager != null ? AbstractDungeon.actionManager.turn : 1)
          .append(",\"cards_played_this_turn\":").append(
              (AbstractDungeon.actionManager != null && AbstractDungeon.actionManager.cardsPlayedThisTurn != null)
              ? AbstractDungeon.actionManager.cardsPlayedThisTurn.size() : 0)
          .append(",\"hand\":[");
        if (p.hand != null) {
            boolean first = true;
            for (AbstractCard c : p.hand.group) {
                if (!first) sb.append(',');
                first = false;
                sb.append('"').append(c.cardID).append(c.timesUpgraded > 0 ? "+" + c.timesUpgraded : "").append('"');
            }
        }
        sb.append("],\"draw_n\":").append(p.drawPile == null ? -1 : p.drawPile.size())
          .append(",\"discard_n\":").append(p.discardPile == null ? -1 : p.discardPile.size())
          .append(",\"exhaust_n\":").append(p.exhaustPile == null ? -1 : p.exhaustPile.size())
          // fidelity12 M3: full pile contents are the raw material for engine
          // re-encoding (injection parity) and search determinization (the
          // draw list is passed UNORDERED — the engine reshuffles it per sim,
          // so no hidden order leaks). SYNC protocol §3 vocabulary.
          .append(",\"draw\":").append(cardList(p.drawPile == null ? null : p.drawPile.group))
          .append(",\"discard\":").append(cardList(p.discardPile == null ? null : p.discardPile.group))
          .append(",\"exhaust\":").append(cardList(p.exhaustPile == null ? null : p.exhaustPile.group))
          // fidelity13 M3 cost-override channel: the live costForTurn of every
          // card (covers Snecko randomization, Blood-for-Blood discounts,
          // Setup, Madness, Corruption... — modifiers with no traceable
          // power). Aligned index-by-index with the id lists above.
          .append(",\"hand_costs\":").append(costList(p.hand == null ? null : p.hand.group))
          .append(",\"draw_costs\":").append(costList(p.drawPile == null ? null : p.drawPile.group))
          .append(",\"discard_costs\":").append(costList(p.discardPile == null ? null : p.discardPile.group))
          .append(",\"exhaust_costs\":").append(costList(p.exhaustPile == null ? null : p.exhaustPile.group))
          // B3 parity: the "free this turn" flags moved out of the cost channel
          // (see costList) into these parallel arrays, so the cost arrays above
          // carry the real costForTurn everywhere.
          .append(",\"hand_free\":").append(freeList(p.hand == null ? null : p.hand.group))
          .append(",\"draw_free\":").append(freeList(p.drawPile == null ? null : p.drawPile.group))
          .append(",\"discard_free\":").append(freeList(p.discardPile == null ? null : p.discardPile.group))
          .append(",\"exhaust_free\":").append(freeList(p.exhaustPile == null ? null : p.exhaustPile.group))
          .append(",\"potions\":[");
        if (p.potions != null) {
            boolean first = true;
            for (AbstractPotion pot : p.potions) {
                if (!first) sb.append(',');
                first = false;
                sb.append('"').append(pot instanceof PotionSlot ? "slot" : pot.ID).append('"');
            }
        }
        sb.append("],\"monsters\":[");
        if (AbstractDungeon.getCurrRoom() != null && AbstractDungeon.getCurrRoom().monsters != null) {
            boolean first = true;
            for (AbstractMonster m : AbstractDungeon.getCurrRoom().monsters.monsters) {
                if (m == null || m.isDeadOrEscaped()) continue;
                if (!first) sb.append(',');
                first = false;
                sb.append("{\"name\":\"").append(m.id)
                  .append("\",\"hp\":").append(m.currentHealth)
                  .append(",\"max\":").append(m.maxHealth)
                  .append(",\"block\":").append(m.currentBlock)
                  .append(",\"intent\":\"").append(m.intent == null ? "?" : m.intent.name()).append('"')
                  // fidelity12 M3: base intent damage + hit count, same semantics
                  // as StateEncoder (base dmg, Strength NOT folded — the engine
                  // folds live strength during encoding).
                  .append(",\"intent_dmg\":").append(intentBaseDmg(m))
                  .append(",\"intent_hits\":").append(intentHits(m))
                  // No generic intent-block/slimed fields exist (decompiled
                  // EnemyMoveInfo carries only damage) — known-move lookup table.
                  .append(",\"intent_block\":").append(intentBlockKnown(m))
                  .append(",\"intent_slimed\":").append(intentSlimedKnown(m))
                  .append(",\"powers\":").append(powers(m))
                  .append('}');
            }
        }
        sb.append("],\"rngs\":").append(allRngsJson()).append('}');
        return sb.toString();
    }

    private static String rngJson(com.megacrit.cardcrawl.random.Random rng) {
        if (rng == null || rng.random == null) return "{}";
        return "{\"counter\":" + rng.counter +
               ",\"seed0\":\"" + Long.toUnsignedString(rng.random.getState(0)) + "\"" +
               ",\"seed1\":\"" + Long.toUnsignedString(rng.random.getState(1)) + "\"}";
    }

    private static String allRngsJson() {
        return "{\"ai\":" + rngJson(AbstractDungeon.aiRng) +
               ",\"card_random\":" + rngJson(AbstractDungeon.cardRandomRng) +
               ",\"misc\":" + rngJson(AbstractDungeon.miscRng) +
               ",\"monster_hp\":" + rngJson(AbstractDungeon.monsterHpRng) +
               ",\"potion\":" + rngJson(AbstractDungeon.potionRng) +
               ",\"shuffle\":" + rngJson(AbstractDungeon.shuffleRng) + "}";
    }

    /** costForTurn values aligned with the corresponding id list.
     *
     * B3 parity fix: this used to append `c.freeToPlay() ? 0 : c.costForTurn`,
     * which lied about the cost channel. `freeToPlay()` is true for
     * `freeToPlayOnce` (e.g. Insulin / Generalized Everything / event cards) and
     * for any ATTACK while FreeAttackPower is active — neither of them touches
     * `costForTurn`, so the dump reported 0 for cards whose real effective cost
     * is not 0. The Rust engine consumes this channel as `Card::cost_override`
     * (rust_engine/src/card.rs:43), so the injected/search path rebuilt those
     * cards at the wrong cost (measured on 12/5953 real records, dims 70/71/72 +
     * the hand cost dims).
     *
     * The channel now reports the REAL `costForTurn` (0 only when the card is
     * genuinely 0-cost this turn). The "free to play" information is preserved in
     * the new parallel `*_free` arrays (1/0 per pile, same index alignment)
     * instead of overloading the cost itself. The existing JSON field names are
     * unchanged, so the Rust SYNC parser and tools/sync_parity_real.py keep
     * working untouched. */
    private static String costList(java.util.ArrayList<AbstractCard> cards) {
        StringBuilder sb = new StringBuilder(128);
        sb.append('[');
        if (cards != null) {
            boolean first = true;
            for (AbstractCard c : cards) {
                if (!first) sb.append(',');
                first = false;
                sb.append(c.costForTurn);
            }
        }
        sb.append(']');
        return sb.toString();
    }

    /** free-to-play flags aligned with the corresponding id list (1 = playable for
     *  free this turn via freeToPlayOnce / FreeAttackPower, 0 = normal cost).
     *  Companion of costList(): costList now reports the real costForTurn, so the
     *  "costs nothing to play this turn" fact lives here instead of being folded
     *  into the cost channel as a bogus 0. */
    private static String freeList(java.util.ArrayList<AbstractCard> cards) {
        StringBuilder sb = new StringBuilder(128);
        sb.append('[');
        if (cards != null) {
            boolean first = true;
            for (AbstractCard c : cards) {
                if (!first) sb.append(',');
                first = false;
                sb.append(c.freeToPlay() ? 1 : 0);
            }
        }
        sb.append(']');
        return sb.toString();
    }

    /** Card ids with upgrade suffix ("Strike_R+1"), JSON array of strings. */
    private static String cardList(java.util.ArrayList<AbstractCard> cards) {
        StringBuilder sb = new StringBuilder(256);
        sb.append('[');
        if (cards != null) {
            boolean first = true;
            for (AbstractCard c : cards) {
                if (!first) sb.append(',');
                first = false;
                sb.append('"').append(c.cardID).append(c.timesUpgraded > 0 ? "+" + c.timesUpgraded : "").append('"');
            }
        }
        sb.append(']');
        return sb.toString();
    }

    /** Known block-gaining intents (A0). EnemyMoveInfo has no block field, so
     * this is a curated table of decompiled values; unknown intents = 0. */
    private static int intentBlockKnown(AbstractMonster m) {
        if (m.intent == null) return 0;
        switch (m.id) {
            case "TheGuardian":
                return m.intent == AbstractMonster.Intent.DEFEND ? 9 : 0;  // Charge Up
            case "SphericGuardian":
                return 20; // Hardened rolls 20/25 — approximate with 20
            case "Champ":
                return m.intent == AbstractMonster.Intent.DEFEND ? 20 : 0; // Defensive Stance
            case "Centurion":
                return m.intent == AbstractMonster.Intent.DEFEND ? 15 : 0;
            case "JawWorm":
                return m.intent == AbstractMonster.Intent.BUFF ? 6 : 0;    // Bellow
            default:
                return 0;
        }
    }

    /** Known status-card-injecting debuff intents (matches the engine's
     * game.rs status-generation hooks). */
    private static int intentSlimedKnown(AbstractMonster m) {
        if (m.intent != AbstractMonster.Intent.DEBUFF) return 0;
        if (m.id != null && m.id.startsWith("Sentry")) return 2;  // Bolt: 2 Dazed
        if ("Repulsor".equals(m.id)) return 2;                    // 2 Dazed
        if ("SlimeBoss".equals(m.id)) return 3;                   // Goop Spray: 3 Slimed
        return 0;
    }

    /** Relic ids as JSON string list. */
    private static String relicIds(AbstractPlayer p) {
        StringBuilder sb = new StringBuilder(128);
        boolean first = true;
        if (p.relics != null) {
            for (com.megacrit.cardcrawl.relics.AbstractRelic r : p.relics) {
                if (!first) sb.append(',');
                first = false;
                if (r.counter >= 0) {
                    sb.append("{\"id\":\"").append(r.relicId).append("\",\"counter\":").append(r.counter).append("}");
                } else {
                    sb.append('"').append(r.relicId).append('"');
                }
            }
        }
        return sb.toString();
    }

    /** Base intent damage (Strength NOT folded), mirroring StateEncoder. */
    private static int intentBaseDmg(AbstractMonster m) {
        int baseDmg = m.getIntentBaseDmg();
        return baseDmg >= 0 ? baseDmg : 0;
    }

    /** Multi-hit count for the current intent, mirroring StateEncoder. */
    private static int intentHits(AbstractMonster m) {
        if (intentBaseDmg(m) <= 0) return 0;
        int hits = 1;
        try {
            java.lang.reflect.Field fMulti = AbstractMonster.class.getDeclaredField("isMultiDmg");
            fMulti.setAccessible(true);
            if (fMulti.getBoolean(m)) {
                java.lang.reflect.Field fAmt = AbstractMonster.class.getDeclaredField("intentMultiAmt");
                fAmt.setAccessible(true);
                hits = Math.max(1, fAmt.getInt(m));
            }
        } catch (Exception ignored) {}
        return hits;
    }

    private static String powers(AbstractCreature c) {
        StringBuilder sb = new StringBuilder(128);
        sb.append('{');
        boolean first = true;
        if (c.powers != null) {
            for (AbstractPower pw : c.powers) {
                if (!first) sb.append(',');
                first = false;
                sb.append('"').append(pw.ID).append("\":").append(pw.amount);
            }
        }
        if (c instanceof AbstractPlayer) {
            AbstractPlayer p = (AbstractPlayer) c;
            if (p.stance != null && !"Neutral".equals(p.stance.ID) && !"None".equals(p.stance.ID)) {
                if (!first) sb.append(',');
                first = false;
                sb.append('"').append(p.stance.ID).append("\":1");
            }
        }
        sb.append('}');
        return sb.toString();
    }
}
