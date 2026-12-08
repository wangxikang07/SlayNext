import os

code = """package com.stsai;

import com.megacrit.cardcrawl.characters.Ironclad;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.localization.*;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.monsters.MonsterGroup;
import com.megacrit.cardcrawl.monsters.beyond.AwakenedOne;
import com.megacrit.cardcrawl.monsters.beyond.Darkling;
import com.megacrit.cardcrawl.monsters.beyond.Spiker;
import com.megacrit.cardcrawl.monsters.beyond.TimeEater;
import com.megacrit.cardcrawl.monsters.beyond.WrithingMass;
import com.megacrit.cardcrawl.monsters.city.BookOfStabbing;
import com.megacrit.cardcrawl.monsters.city.BronzeAutomaton;
import com.megacrit.cardcrawl.monsters.city.BronzeOrb;
import com.megacrit.cardcrawl.monsters.city.Champ;
import com.megacrit.cardcrawl.monsters.city.Mugger;
import com.megacrit.cardcrawl.monsters.exordium.GremlinWizard;
import com.megacrit.cardcrawl.monsters.exordium.Hexaghost;
import com.megacrit.cardcrawl.monsters.exordium.Looter;
import com.megacrit.cardcrawl.monsters.exordium.LouseDefensive;
import com.megacrit.cardcrawl.monsters.exordium.LouseNormal;
import com.megacrit.cardcrawl.monsters.exordium.SlaverRed;
import com.megacrit.cardcrawl.monsters.exordium.TheGuardian;
import com.megacrit.cardcrawl.powers.AbstractPower;
import com.megacrit.cardcrawl.powers.UnawakenedPower;
import com.megacrit.cardcrawl.rooms.MonsterRoomBoss;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.cards.CardGroup;
import com.megacrit.cardcrawl.actions.GameActionManager;
import com.megacrit.cardcrawl.random.Random;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;

public class TestMonsterMiscInfo {

    private static void assertTrue(String msg, boolean cond) {
        if (!cond) {
            throw new AssertionError("ASSERTION FAILED: " + msg);
        }
    }

    private static void assertEquals(String msg, int expected, int actual) {
        if (expected != actual) {
            throw new AssertionError("ASSERTION FAILED: " + msg + " (expected: " + expected + ", got: " + actual + ")");
        }
    }

    private static Object unsafe;
    private static Method allocateInstanceMethod;

    static {
        try {
            Class<?> uc = Class.forName("sun.misc.Unsafe");
            Field f = uc.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            unsafe = f.get(null);
            allocateInstanceMethod = uc.getMethod("allocateInstance", Class.class);
            allocateInstanceMethod.setAccessible(true);

            // Initialize CardCrawlGame.languagePack to prevent static initializer crashes
            LocalizedStrings lp = (LocalizedStrings) allocateInstanceMethod.invoke(unsafe, LocalizedStrings.class);

            Field uiField = LocalizedStrings.class.getDeclaredField("ui");
            uiField.setAccessible(true);
            Map<String, UIStrings> uiMap = new HashMap<String, UIStrings>() {
                @Override
                public boolean containsKey(Object k) { return true; }
                @Override
                public UIStrings get(Object k) {
                    UIStrings u = new UIStrings();
                    u.TEXT = new String[]{"", "", "", "", "", "", "", "", "", ""};
                    return u;
                }
            };
            uiField.set(null, uiMap);

            Field mField = LocalizedStrings.class.getDeclaredField("monsters");
            mField.setAccessible(true);
            Map<String, MonsterStrings> mMap = new HashMap<String, MonsterStrings>() {
                @Override
                public boolean containsKey(Object k) { return true; }
                @Override
                public MonsterStrings get(Object k) {
                    MonsterStrings m = new MonsterStrings();
                    m.NAME = String.valueOf(k);
                    m.MOVES = new String[]{"", "", "", "", "", "", "", "", "", ""};
                    m.DIALOG = new String[]{"", "", "", "", "", "", "", "", "", ""};
                    return m;
                }
            };
            mField.set(null, mMap);

            Field tutField = LocalizedStrings.class.getDeclaredField("tutorials");
            tutField.setAccessible(true);
            Map<String, TutorialStrings> tutMap = new HashMap<String, TutorialStrings>() {
                @Override
                public boolean containsKey(Object k) { return true; }
                @Override
                public TutorialStrings get(Object k) {
                    TutorialStrings t = new TutorialStrings();
                    t.TEXT = new String[]{"", "", "", "", ""};
                    t.LABEL = new String[]{"", "", "", "", ""};
                    return t;
                }
            };
            tutField.set(null, tutMap);

            Field charField = LocalizedStrings.class.getDeclaredField("characters");
            charField.setAccessible(true);
            Map<String, CharacterStrings> charMap = new HashMap<String, CharacterStrings>() {
                @Override
                public boolean containsKey(Object k) { return true; }
                @Override
                public CharacterStrings get(Object k) {
                    CharacterStrings c = new CharacterStrings();
                    c.NAMES = new String[]{"", "", "", "", ""};
                    c.TEXT = new String[]{"", "", "", "", ""};
                    return c;
                }
            };
            charField.set(null, charMap);

            Field powField = LocalizedStrings.class.getDeclaredField("powers");
            powField.setAccessible(true);
            Map<String, PowerStrings> powMap = new HashMap<String, PowerStrings>() {
                @Override
                public boolean containsKey(Object k) { return true; }
                @Override
                public PowerStrings get(Object k) {
                    PowerStrings p = new PowerStrings();
                    p.NAME = String.valueOf(k);
                    p.DESCRIPTIONS = new String[]{"", "", "", "", ""};
                    return p;
                }
            };
            powField.set(null, powMap);

            com.badlogic.gdx.Gdx.files = (com.badlogic.gdx.Files) java.lang.reflect.Proxy.newProxyInstance(
                com.badlogic.gdx.Files.class.getClassLoader(),
                new Class<?>[]{com.badlogic.gdx.Files.class},
                new java.lang.reflect.InvocationHandler() {
                    @Override
                    public Object invoke(Object proxy, Method method, Object[] args) {
                        if (method.getReturnType().equals(com.badlogic.gdx.files.FileHandle.class)) {
                            return new com.badlogic.gdx.files.FileHandle() {
                                @Override
                                public boolean exists() { return false; }
                            };
                        }
                        return null;
                    }
                }
            );

            CardCrawlGame.languagePack = lp;
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    @SuppressWarnings("unchecked")
    private static <T> T newInstanceWithoutConstructor(Class<T> clazz) throws Exception {
        return (T) allocateInstanceMethod.invoke(unsafe, clazz);
    }

    public static void main(String[] args) throws Exception {
        System.out.println("Starting exhaustive Monster misc_info reflection unit tests...");

        // Dummy player
        Ironclad player = newInstanceWithoutConstructor(Ironclad.class);
        player.currentHealth = 80;
        player.maxHealth = 80;

        // 1. Hexaghost: misc_info = (curHp / 12) + 1
        Hexaghost hexa = newInstanceWithoutConstructor(Hexaghost.class);
        hexa.id = "Hexaghost";
        assertEquals("Hexaghost at 80 HP", 7, BossSnapshotBuilder.getMonsterMiscInfo(player, hexa));

        player.currentHealth = 48;
        assertEquals("Hexaghost at 48 HP", 5, BossSnapshotBuilder.getMonsterMiscInfo(player, hexa));

        player.currentHealth = 1;
        assertEquals("Hexaghost at 1 HP", 1, BossSnapshotBuilder.getMonsterMiscInfo(player, hexa));

        player.currentHealth = 80; // reset

        // 2. BookOfStabbing: multi-stab hit counter (stabCount)
        BookOfStabbing stabBook = newInstanceWithoutConstructor(BookOfStabbing.class);
        stabBook.id = "BookOfStabbing";
        Field stabF = BookOfStabbing.class.getDeclaredField("stabCount");
        stabF.setAccessible(true);
        stabF.setInt(stabBook, 5);
        assertEquals("BookOfStabbing reflected stabCount", 5, BossSnapshotBuilder.getMonsterMiscInfo(player, stabBook));

        // 2b. BookOfStabbing fallback to moveHistory
        stabF.setInt(stabBook, 0); // reflection returns <=0, triggers moveHistory fallback
        stabBook.moveHistory = new ArrayList<Byte>();
        stabBook.moveHistory.add((byte) 1);
        stabBook.moveHistory.add((byte) 2);
        stabBook.moveHistory.add((byte) 1);
        stabBook.nextMove = (byte) 1;
        assertEquals("BookOfStabbing moveHistory fallback", 4, BossSnapshotBuilder.getMonsterMiscInfo(player, stabBook));

        // 3. GremlinWizard: charge count before Ultimate Blast (currentCharge)
        GremlinWizard wizard = newInstanceWithoutConstructor(GremlinWizard.class);
        wizard.id = "GremlinWizard";
        Field wizF = GremlinWizard.class.getDeclaredField("currentCharge");
        wizF.setAccessible(true);
        wizF.setInt(wizard, 2);
        assertEquals("GremlinWizard currentCharge 2", 2, BossSnapshotBuilder.getMonsterMiscInfo(player, wizard));

        wizF.setInt(wizard, 0);
        assertEquals("GremlinWizard currentCharge 0", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, wizard));

        // 4. Champ: phase 2 enrage / Execute threshold (thresholdReached or HP <= 50%)
        Champ champ = newInstanceWithoutConstructor(Champ.class);
        champ.id = "Champ";
        champ.currentHealth = 420;
        champ.maxHealth = 420;
        Field champThresh = Champ.class.getDeclaredField("thresholdReached");
        champThresh.setAccessible(true);
        champThresh.setBoolean(champ, false);
        Field champForge = Champ.class.getDeclaredField("forgeTimes");
        champForge.setAccessible(true);
        champForge.setInt(champ, 0);
        assertEquals("Champ phase 1, no forge", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, champ));

        champForge.setInt(champ, 1);
        assertEquals("Champ phase 1, forgeTimes 1", 1, BossSnapshotBuilder.getMonsterMiscInfo(player, champ));

        // Phase 2 via thresholdReached
        champThresh.setBoolean(champ, true);
        assertEquals("Champ phase 2 via thresholdReached", 5, BossSnapshotBuilder.getMonsterMiscInfo(player, champ));

        // Phase 2 via HP <= 50%
        champThresh.setBoolean(champ, false);
        champ.currentHealth = 200; // <= 210
        assertEquals("Champ phase 2 via HP <= 50%", 5, BossSnapshotBuilder.getMonsterMiscInfo(player, champ));

        // 5. TimeEater: half-HP haste usage flag (usedHaste)
        TimeEater te = newInstanceWithoutConstructor(TimeEater.class);
        te.id = "TimeEater";
        Field teHaste = TimeEater.class.getDeclaredField("usedHaste");
        teHaste.setAccessible(true);
        teHaste.setBoolean(te, false);
        assertEquals("TimeEater usedHaste false", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, te));

        teHaste.setBoolean(te, true);
        assertEquals("TimeEater usedHaste true", 1, BossSnapshotBuilder.getMonsterMiscInfo(player, te));

        // 6. BronzeOrb: stasis card steal flag (usedStasis)
        BronzeOrb orb = newInstanceWithoutConstructor(BronzeOrb.class);
        orb.id = "BronzeOrb";
        orb.powers = new ArrayList<>();
        Field orbStasis = BronzeOrb.class.getDeclaredField("usedStasis");
        orbStasis.setAccessible(true);
        orbStasis.setBoolean(orb, false);
        assertEquals("BronzeOrb usedStasis false", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, orb));

        orbStasis.setBoolean(orb, true);
        assertEquals("BronzeOrb usedStasis true", 1, BossSnapshotBuilder.getMonsterMiscInfo(player, orb));

        // 7. RedSlaver: entangle usage flag (usedEntangle)
        SlaverRed slaver = newInstanceWithoutConstructor(SlaverRed.class);
        slaver.id = "SlaverRed";
        Field slaverEntangle = SlaverRed.class.getDeclaredField("usedEntangle");
        slaverEntangle.setAccessible(true);
        slaverEntangle.setBoolean(slaver, false);
        assertEquals("RedSlaver usedEntangle false", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, slaver));

        slaverEntangle.setBoolean(slaver, true);
        assertEquals("RedSlaver usedEntangle true", 1, BossSnapshotBuilder.getMonsterMiscInfo(player, slaver));

        // 8. WrithingMass: parasite implant usage flag (usedMegaDebuff)
        WrithingMass wm = newInstanceWithoutConstructor(WrithingMass.class);
        wm.id = "WrithingMass";
        Field wmDebuff = WrithingMass.class.getDeclaredField("usedMegaDebuff");
        wmDebuff.setAccessible(true);
        wmDebuff.setBoolean(wm, false);
        assertEquals("WrithingMass usedMegaDebuff false", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, wm));

        wmDebuff.setBoolean(wm, true);
        assertEquals("WrithingMass usedMegaDebuff true", 1, BossSnapshotBuilder.getMonsterMiscInfo(player, wm));

        // 9. Spiker: thorn buff usage count (thornsCount)
        Spiker spiker = newInstanceWithoutConstructor(Spiker.class);
        spiker.id = "Spiker";
        Field spikerThorns = Spiker.class.getDeclaredField("thornsCount");
        spikerThorns.setAccessible(true);
        spikerThorns.setInt(spiker, 3);
        assertEquals("Spiker thornsCount 3", 3, BossSnapshotBuilder.getMonsterMiscInfo(player, spiker));

        // 10. BronzeAutomaton: numTurns >= 3
        BronzeAutomaton auto = newInstanceWithoutConstructor(BronzeAutomaton.class);
        auto.id = "BronzeAutomaton";
        Field autoTurns = BronzeAutomaton.class.getDeclaredField("numTurns");
        autoTurns.setAccessible(true);
        autoTurns.setInt(auto, 2);
        assertEquals("BronzeAutomaton numTurns 2", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, auto));
        autoTurns.setInt(auto, 3);
        assertEquals("BronzeAutomaton numTurns 3", 1, BossSnapshotBuilder.getMonsterMiscInfo(player, auto));

        // 11. AwakenedOne: phase 2 flag (absence of Unawakened power)
        AwakenedOne awk = newInstanceWithoutConstructor(AwakenedOne.class);
        awk.id = "AwakenedOne";
        awk.powers = new ArrayList<>();
        assertEquals("AwakenedOne stage 2 (no power)", 1, BossSnapshotBuilder.getMonsterMiscInfo(player, awk));
        UnawakenedPower unawk = newInstanceWithoutConstructor(UnawakenedPower.class);
        unawk.ID = "Unawakened";
        awk.powers.add(unawk);
        assertEquals("AwakenedOne stage 1 (with power)", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, awk));

        // 12. Lice: FuzzyLouseNormal and FuzzyLouseDefensive
        LouseNormal louseN = newInstanceWithoutConstructor(LouseNormal.class);
        louseN.id = "FuzzyLouseNormal";
        Field louseNBite = LouseNormal.class.getDeclaredField("biteDamage");
        louseNBite.setAccessible(true);
        louseNBite.setInt(louseN, 7);
        assertEquals("LouseNormal FuzzyLouseNormal biteDamage", 7, BossSnapshotBuilder.getMonsterMiscInfo(player, louseN));

        LouseDefensive louseD = newInstanceWithoutConstructor(LouseDefensive.class);
        louseD.id = "FuzzyLouseDefensive";
        Field louseDBite = LouseDefensive.class.getDeclaredField("biteDamage");
        louseDBite.setAccessible(true);
        louseDBite.setInt(louseD, 6);
        assertEquals("LouseDefensive FuzzyLouseDefensive biteDamage", 6, BossSnapshotBuilder.getMonsterMiscInfo(player, louseD));

        // 13. Darkling: nipDmg
        Darkling darkling = newInstanceWithoutConstructor(Darkling.class);
        darkling.id = "Darkling";
        Field darkNip = Darkling.class.getDeclaredField("nipDmg");
        darkNip.setAccessible(true);
        darkNip.setInt(darkling, 11);
        assertEquals("Darkling nipDmg", 11, BossSnapshotBuilder.getMonsterMiscInfo(player, darkling));

        // 14. TheGuardian: dmgThreshold
        TheGuardian guardian = newInstanceWithoutConstructor(TheGuardian.class);
        guardian.id = "TheGuardian";
        Field guardThresh = TheGuardian.class.getDeclaredField("dmgThreshold");
        guardThresh.setAccessible(true);
        guardThresh.setInt(guardian, 35);
        assertEquals("TheGuardian dmgThreshold 35", 35, BossSnapshotBuilder.getMonsterMiscInfo(player, guardian));

        // 15. Looter & Mugger: stolenGold
        Looter looter = newInstanceWithoutConstructor(Looter.class);
        looter.id = "Looter";
        Field lootF = Looter.class.getDeclaredField("stolenGold");
        lootF.setAccessible(true);
        lootF.setInt(looter, 45);
        assertEquals("Looter stolenGold 45", 45, BossSnapshotBuilder.getMonsterMiscInfo(player, looter));

        Mugger mugger = newInstanceWithoutConstructor(Mugger.class);
        mugger.id = "Mugger";
        Field mugF = Mugger.class.getDeclaredField("stolenGold");
        mugF.setAccessible(true);
        mugF.setInt(mugger, 30);
        assertEquals("Mugger stolenGold 30", 30, BossSnapshotBuilder.getMonsterMiscInfo(player, mugger));

        // 16. Exception safety check (null inputs, unknown monsters)
        assertEquals("null monster", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, null));
        com.megacrit.cardcrawl.monsters.exordium.Cultist unk = newInstanceWithoutConstructor(com.megacrit.cardcrawl.monsters.exordium.Cultist.class);
        unk.id = "NonExistentMonster";
        assertEquals("unknown monster", 0, BossSnapshotBuilder.getMonsterMiscInfo(player, unk));

        // 17. Benchmark cached reflection speed (including negative lookups)
        System.out.println("Benchmarking cached reflection throughput (200,000 queries)..." );
        long t0 = System.nanoTime();
        int sum = 0;
        for (int i = 0; i < 200000; i++) {
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, hexa);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, stabBook);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, wizard);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, champ);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, te);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, orb);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, slaver);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, wm);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, spiker);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, guardian);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, louseN);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, darkling);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, looter);
            sum += BossSnapshotBuilder.getMonsterMiscInfo(player, mugger);
        }
        long elapsedNs = System.nanoTime() - t0;
        double avgUs = (double) elapsedNs / (200000.0 * 14.0) / 1000.0;
        System.out.println(String.format("Benchmark completed: 2,800,000 lookups in %.2f ms (avg %.3f us per lookup, sum=%d)",
            elapsedNs / 1e6, avgUs, sum));
        assertTrue("Reflection lookup must be faster than 2 us on average", avgUs < 2.0);

        // 17. Verify Hexaghost snapshot JSON carries non-zero misc_info = 7 matching (80/12) + 1
        player.currentHealth = 80;
        hexa.currentHealth = 250;
        hexa.maxHealth = 250;
        hexa.currentBlock = 0;
        hexa.nextMove = (byte) 1; // DIVIDER
        hexa.moveHistory = new ArrayList<Byte>();
        hexa.moveHistory.add((byte) 5); // ACTIVATE
        hexa.powers = new ArrayList<>();
        String hexaJson = BossSnapshotBuilder.monsterJson(player, hexa);
        System.out.println("Generated Hexaghost Monster JSON: " + hexaJson);
        assertTrue("Snapshot JSON must contain Hexaghost id", hexaJson.contains("\\\"id\\\":\\\"Hexaghost\\\""));
        assertTrue("Snapshot JSON must carry misc_info: 7", hexaJson.contains("\\\"misc_info\\\":7"));

        // Also test at 48 HP -> misc_info: 5
        player.currentHealth = 48;
        String hexaJson48 = BossSnapshotBuilder.monsterJson(player, hexa);
        assertTrue("Snapshot JSON at 48 HP must carry misc_info: 5", hexaJson48.contains("\\\"misc_info\\\":5"));

        // Also test BookOfStabbing snapshot JSON carries misc_info = stabCount
        String bookJson = BossSnapshotBuilder.monsterJson(player, stabBook);
        assertTrue("Snapshot JSON for BookOfStabbing must carry misc_info: 4", bookJson.contains("\\\"misc_info\\\":4"));

        System.out.println("ALL MONSTER MISC_INFO REFLECTION AND SNAPSHOT TESTS PASSED PERFECTLY!");
    }
}
"""

os.makedirs("mod/build/smoke", exist_ok=True)
with open("mod/build/smoke/TestMonsterMiscInfo.java", "w", encoding="utf-8") as f:
    f.write(code)
print("Wrote TestMonsterMiscInfo.java successfully!")

