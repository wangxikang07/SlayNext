package com.stsai;

import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.monsters.AbstractMonster;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.util.ArrayList;
import java.util.List;

/** fidelity13 telemetry: prediction-vs-actual outcome logging (search-pilot
 * charter §6). At every END TURN the model's world-view predicts the incoming
 * enemy damage; at the next decision point the real HP outcome is measured.
 * The delta stream is the project's first PROSPECTIVE fidelity data source —
 * every |delta| > 0 is a simulator work order, and the per-monster intent/HP
 * fields double as the Act 2/3 sequence-mining corpus.
 *
 * Enabled with -Dstsai.telemetry=1 (parallel_real_run.py forwards the
 * STSAI_TELEMETRY env var). Records go to telemetry.jsonl in the instance cwd,
 * each record self-identifies its jar build (identity proof, same discipline
 * as ObsDumper). */
public final class TelemetryLogger {
    private static final boolean ENABLED = "1".equals(System.getProperty("stsai.telemetry", "0"));
    private static BufferedWriter writer = null;
    private static String BUILD_ID = null;

    // Pending prediction (written at END TURN, resolved at the next decision).
    private static int pendingFloor = -1;
    private static int pendingTurn = 0;
    private static String pendingMonsters = null;   // name signature
    private static int pendingHp = 0;
    private static int pendingBlock = 0;
    private static float pendingIncoming = 0f;
    private static float pendingUnblocked = 0f;
    private static float pendingHpAfter = 0f;
    private static String pendingMonsterJson = null;
    private static int[] pendingMoveCounts = null;
    private static int turnCounter = 0;
    private static String lastBattleSig = null;

    private TelemetryLogger() {}

    public static boolean enabled() { return ENABLED; }

    private static synchronized String buildId() {
        if (BUILD_ID == null) {
            String tag = "unknown", ts = "?";
            try (java.io.InputStream in = TelemetryLogger.class.getResourceAsStream("/buildinfo.properties")) {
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

    private static synchronized BufferedWriter writer() throws java.io.IOException {
        if (writer == null) {
            File f = new File("telemetry.jsonl");
            writer = new BufferedWriter(new FileWriter(f, true), 1 << 16);
            System.out.println("[STS-AI] TelemetryLogger ENABLED -> " + f.getAbsolutePath());
        }
        return writer;
    }

    private static String battleSig() {
        List<AbstractMonster> mons = livingMonsters();
        StringBuilder sb = new StringBuilder();
        sb.append(AbstractDungeon.floorNum).append(':');
        for (AbstractMonster m : mons) sb.append(m.id).append(',');
        return sb.toString();
    }

    private static List<AbstractMonster> livingMonsters() {
        List<AbstractMonster> out = new ArrayList<>();
        if (AbstractDungeon.getMonsters() != null) {
            for (AbstractMonster m : AbstractDungeon.getMonsters().monsters) {
                if (m != null && !m.isDeadOrEscaped()) out.add(m);
            }
        }
        return out;
    }

    /** Called the moment the AI ends its turn: snapshot the prediction. */
    public static synchronized void onEndTurn(AbstractPlayer p) {
        if (!ENABLED) return;
        try {
            String sig = battleSig();
            if (!sig.equals(lastBattleSig)) {
                turnCounter = 0;
                lastBattleSig = sig;
            }
            turnCounter += 1;
            List<AbstractMonster> mons = livingMonsters();
            float incoming = StateEncoder.estimateIncomingDamage(p);
            float unblocked = Math.max(0f, incoming - p.currentBlock);
            pendingFloor = AbstractDungeon.floorNum;
            pendingTurn = turnCounter;
            pendingHp = p.currentHealth;
            pendingBlock = p.currentBlock;
            pendingIncoming = incoming;
            pendingUnblocked = unblocked;
            pendingHpAfter = p.currentHealth - unblocked;
            pendingMonsters = sig;
            pendingMoveCounts = new int[mons.size()];
            StringBuilder mj = new StringBuilder("[");
            for (int i = 0; i < mons.size(); i++) {
                AbstractMonster m = mons.get(i);
                pendingMoveCounts[i] = (m.moveHistory == null) ? 0 : m.moveHistory.size();
                if (i > 0) mj.append(',');
                mj.append("{\"name\":\"").append(m.id)
                  .append("\",\"intent\":\"").append(m.intent == null ? "?" : m.intent.name())
                  .append("\",\"dmg\":").append(StateEncoder.intentBaseDmg(m))
                  .append(",\"hits\":").append(StateEncoder.intentHits(m))
                  .append(",\"hp\":").append(m.currentHealth)
                  .append(",\"max\":").append(m.maxHealth)
                  .append(",\"str\":").append((int) StateEncoder.getPowerAmount(m, "Strength"))
                  .append(",\"moves\":").append(pendingMoveCounts[i])
                  .append('}');
            }
            mj.append(']');
            pendingMonsterJson = mj.toString();
        } catch (Throwable t) {
            System.out.println("[STS-AI] Telemetry onEndTurn error: " + t);
        }
    }

    /** Called at the next combat decision: resolve the pending prediction. */
    public static synchronized void onDecision(AbstractPlayer p) {
        if (!ENABLED || pendingMonsterJson == null) return;
        try {
            String sig = battleSig();
            if (!sig.equals(pendingMonsters)) {
                // Battle ended or changed before resolution — drop the record.
                pendingMonsterJson = null;
                return;
            }
            List<AbstractMonster> mons = livingMonsters();
            boolean enemiesActed = false;
            if (mons.size() == pendingMoveCounts.length) {
                for (int i = 0; i < mons.size(); i++) {
                    int mc = (mons.get(i).moveHistory == null) ? 0 : mons.get(i).moveHistory.size();
                    if (mc > pendingMoveCounts[i]) { enemiesActed = true; break; }
                }
            }
            if (!enemiesActed) return; // still the same turn, wait

            int actualHp = p.currentHealth;
            int hpLost = Math.max(0, pendingHp - actualHp);
            StringBuilder nj = new StringBuilder("[");
            for (int i = 0; i < mons.size(); i++) {
                AbstractMonster m = mons.get(i);
                if (i > 0) nj.append(',');
                nj.append("{\"name\":\"").append(m.id)
                  .append("\",\"intent\":\"").append(m.intent == null ? "?" : m.intent.name())
                  .append("\",\"hp\":").append(m.currentHealth)
                  .append(",\"moves\":").append(m.moveHistory == null ? 0 : m.moveHistory.size())
                  .append('}');
            }
            nj.append(']');

            StringBuilder sb = new StringBuilder(1024);
            sb.append("{\"t\":").append(System.currentTimeMillis())
              .append(",\"build\":\"").append(buildId()).append('"')
              .append(",\"floor\":").append(pendingFloor)
              .append(",\"turn\":").append(pendingTurn)
              .append(",\"monsters\":").append(pendingMonsterJson)
              .append(",\"player\":{\"hp\":").append(pendingHp)
              .append(",\"block\":").append(pendingBlock).append('}')
              .append(",\"predicted\":{\"incoming\":").append(String.format(java.util.Locale.US, "%.1f", pendingIncoming))
              .append(",\"unblocked\":").append(String.format(java.util.Locale.US, "%.1f", pendingUnblocked))
              .append(",\"hp_after\":").append(String.format(java.util.Locale.US, "%.1f", pendingHpAfter)).append('}')
              .append(",\"actual\":{\"hp\":").append(actualHp)
              .append(",\"hp_lost\":").append(hpLost).append('}')
              .append(",\"delta\":{\"hp\":").append(Math.round(pendingHpAfter - actualHp))
              .append(",\"damage\":").append(String.format(java.util.Locale.US, "%.1f", pendingUnblocked - hpLost)).append('}')
              .append(",\"next\":").append(nj)
              .append("}\n");
            BufferedWriter w = writer();
            w.write(sb.toString());
            w.flush();
            pendingMonsterJson = null;
        } catch (Throwable t) {
            System.out.println("[STS-AI] Telemetry onDecision error: " + t);
            pendingMonsterJson = null;
        }
    }
}
