"""Regression tests ensuring Runic Dome hides enemy intents across Rust, PyO3, and Java."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.engine_version import guard  # noqa: E402

guard("tests/test_runic_dome_bias.py")
import sts_rust_engine as E  # noqa: E402


MOD_DIR = ROOT / "mod"
LIBS = "lib/desktop-1.0.jar;lib/BaseMod.jar;lib/ModTheSpire.jar;lib/onnxruntime.jar"


def _sync_args(
    relics: list[str],
    intent: str,
    dmg: int,
    hits: int,
    intent_block: int,
    hand: list[str] | None = None,
    draw: list[str] | None = None,
    monsters: list[tuple] | None = None,
    turn: int = 2,
    rng_seed: int = 2026,
):
    cards_hand = [(c, None) for c in (hand if hand is not None else ["SpotWeakness", "Defend_R", "Strike_R"])]
    cards_draw = [(c, None) for c in (draw if draw is not None else [])]
    mons = list(
        monsters
        if monsters is not None
        else [("JawWorm", 42, 42, 0, True, intent, dmg, hits, intent_block, 0)]
    )
    player = (70, 80, 0, 3, 3, [])
    potions = [None, None, None]
    monster_powers = [[] for _ in mons]
    return (
        player,
        potions,
        relics,
        cards_hand,
        cards_draw,
        [],
        [],
        mons,
        monster_powers,
        turn,
        rng_seed,
    )


def test_sync_battle_encode_search_and_plan_ignore_leaked_intent_under_runic_dome():
    atk_dome = _sync_args(["Runic Dome"], "ATTACK", 28, 1, 0)
    buf_dome = _sync_args(["Runic Dome"], "DEFEND_BUFF", 0, 0, 6)

    obs_atk = E.sync_battle_encode(*atk_dome)
    obs_buf = E.sync_battle_encode(*buf_dome)
    assert len(obs_atk) == 492
    assert obs_atk == obs_buf

    # With draw_pool empty, RunicDome must perform 3 determinizations internally and ignore leaked intent
    res_atk = E.sync_battle_search(*atk_dome, 24)
    res_buf = E.sync_battle_search(*buf_dome, 24)
    assert len(res_atk) == 4
    assert res_atk == res_buf

    plan_atk = E.sync_battle_turn_plan(*atk_dome, 16, 6, 0)
    plan_buf = E.sync_battle_turn_plan(*buf_dome, 16, 6, 0)
    assert plan_atk == plan_buf

    # Control sanity check: without Runic Dome, Attack vs Defend+Buff must produce distinct obs
    atk_ctrl = _sync_args([], "ATTACK", 28, 1, 0)
    buf_ctrl = _sync_args([], "DEFEND_BUFF", 0, 0, 6)
    assert E.sync_battle_encode(*atk_ctrl) != E.sync_battle_encode(*buf_ctrl)


def test_jni_search_json_hides_intent_and_uses_three_determinizations():
    def _mk_snap(intent: str, dmg: int, hits: int, block: int, move_id: int) -> str:
        payload = {
            "hp": 70,
            "max_hp": 80,
            "block": 0,
            "energy": 3,
            "energy_max": 3,
            "turn": 2,
            "floor": 4,
            "act": 1,
            "relics": ["Runic Dome"],
            "potions": ["slot", "slot", "slot"],
            "powers": {},
            "hand": ["SpotWeakness", "Defend_R", "Strike_R"],
            "draw": [],
            "discard": [],
            "exhaust": [],
            "monsters": [
                {
                    "id": "JawWorm",
                    "current_hp": 42,
                    "max_hp": 42,
                    "block": 0,
                    "alive": True,
                    "move_id": move_id,
                    "last_move_id": 1,
                    "second_last_move_id": -1,
                    "intent": intent,
                    "intent_dmg": dmg,
                    "intent_hits": hits,
                    "intent_block": block,
                    "intent_slimed": 0,
                    "powers": {},
                    "misc_info": 0,
                }
            ],
            "rngs": {
                "ai": {"counter": 10, "seed0": "1234567", "seed1": "89101112"},
                "card_random": {"counter": 2, "seed0": "33", "seed1": "44"},
                "misc": {"counter": 1, "seed0": "55", "seed1": "66"},
                "monster_hp": {"counter": 1, "seed0": "77", "seed1": "88"},
                "potion": {"counter": 0, "seed0": "99", "seed1": "100"},
                "shuffle": {"counter": 3, "seed0": "111", "seed1": "222"},
            },
        }
        return json.dumps(payload)

    j_atk = _mk_snap("ATTACK", 28, 1, 0, 1)
    j_buf = _mk_snap("DEFEND_BUFF", 0, 0, 6, 2)

    enc_atk = E.encode_snapshot_json(j_atk)
    enc_buf = E.encode_snapshot_json(j_buf)
    assert enc_atk["obs"] == enc_buf["obs"]

    search_atk = json.loads(E.jni_search(j_atk, 24))
    search_buf = json.loads(E.jni_search(j_buf, 24))
    search_atk.pop("latency_ms", None)
    search_buf.pop("latency_ms", None)
    assert search_atk["dets"] == 3
    assert search_atk == search_buf
    assert search_atk["action_id"] in enc_atk["valid_actions"]


def test_battle_and_full_run_env_runic_dome_endpoints():
    b_env = E.RustBattleEnv(
        ["SpotWeakness", "Defend_R", "Strike_R", "HeavyBlade", "Bash"],
        ["JawWorm"],
        1.0,
        2026,
        ["RunicDome"],
    )
    plans = b_env.turn_plan(12, 6)
    assert isinstance(plans, list)
    act, dist = b_env.run_mcts(24, 99)
    assert act in b_env.valid_actions()
    assert abs(sum(dist) - 1.0) < 1e-4
    acts, terms, obss = b_env.battle_leaves(6, 3, 24, 17, True)
    assert len(acts) > 0 and len(acts) == len(terms) == len(obss)

    fr = E.RustFullRunEnv(2026)
    fr.set_player_loadout(["Burning Blood", "RunicDome"])
    fr.jump_to_boss(1, "TheGuardian")
    if fr.phase_str() == "MAP":
        fr.step_macro(0)
    assert fr.phase_str() == "BATTLE"
    valid = fr.valid_actions()
    assert len(valid) > 0
    previews = fr.preview_battle_actions(valid)
    assert len(previews) == len(valid)
    for obs, reward, done, won in previews:
        assert len(obs) == 492
        assert reward == reward  # finite
    cands_act, cands_feats = fr.get_battle_playout_candidates()
    assert len(cands_feats) == len(cands_act) * 64
    assert all(x == x for x in cands_feats)
    m_act, m_dist = fr.get_battle_mcts(16)
    assert m_act in valid
    assert abs(sum(m_dist) - 1.0) < 1e-4
    l_acts, l_terms, l_obss = fr.get_battle_leaves(6, 3, 24, True)
    assert len(l_acts) > 0 and len(l_acts) == len(l_terms) == len(l_obss)


def _ensure_main_java_compiled() -> Path:
    main_out = MOD_DIR / "build" / "_javac_check"
    main_src_paths = sorted((MOD_DIR / "src" / "main" / "java" / "com" / "stsai").glob("*.java"))
    macro_cls = main_out / "com" / "stsai" / "MacroEncoder.class"
    snap_cls = main_out / "com" / "stsai" / "BossSnapshotBuilder.class"
    driver_cls = main_out / "com" / "stsai" / "CombatAgentDriver.class"
    needs_compile = (
        not macro_cls.exists()
        or not snap_cls.exists()
        or not driver_cls.exists()
        or max(p.stat().st_mtime for p in main_src_paths)
        > min(macro_cls.stat().st_mtime, snap_cls.stat().st_mtime, driver_cls.stat().st_mtime)
    )
    if needs_compile:
        main_srcs = [str(p.relative_to(MOD_DIR)) for p in main_src_paths]
        subprocess.run(
            ["javac", "--release", "8", "-proc:none", "-cp", LIBS, "-d", "build/_javac_check"] + main_srcs,
            cwd=str(MOD_DIR),
            check=True,
            capture_output=True,
            text=True,
        )
    return main_out


def test_java_boss_snapshot_and_driver_hide_runic_dome_intents(tmp_path: Path):
    main_out = _ensure_main_java_compiled()

    java_src = tmp_path / "RunicDomeParityCheck.java"
    java_src.write_text(
        r"""import com.megacrit.cardcrawl.characters.Ironclad;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.localization.*;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.monsters.MonsterGroup;
import com.megacrit.cardcrawl.monsters.city.BookOfStabbing;
import com.megacrit.cardcrawl.monsters.exordium.JawWorm;
import com.megacrit.cardcrawl.potions.BlockPotion;
import com.megacrit.cardcrawl.relics.RunicDome;
import com.megacrit.cardcrawl.rooms.MonsterRoom;
import com.stsai.BossSnapshotBuilder;
import com.stsai.CombatAgentDriver;
import com.stsai.StateEncoder;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;

public class RunicDomeParityCheck {
    private static Object unsafe;
    private static Method allocateMethod;

    static {
        try {
            Class<?> uc = Class.forName("sun.misc.Unsafe");
            Field f = uc.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            unsafe = f.get(null);
            allocateMethod = uc.getMethod("allocateInstance", Class.class);
            allocateMethod.setAccessible(true);

            LocalizedStrings lp = (LocalizedStrings) allocateMethod.invoke(unsafe, LocalizedStrings.class);
            Field uiField = LocalizedStrings.class.getDeclaredField("ui");
            uiField.setAccessible(true);
            uiField.set(null, new HashMap<String, UIStrings>() {
                @Override public boolean containsKey(Object k) { return true; }
                @Override public UIStrings get(Object k) {
                    UIStrings u = new UIStrings();
                    u.TEXT = new String[]{"", "", "", "", "", "", "", "", "", ""};
                    return u;
                }
            });
            Field mField = LocalizedStrings.class.getDeclaredField("monsters");
            mField.setAccessible(true);
            mField.set(null, new HashMap<String, MonsterStrings>() {
                @Override public boolean containsKey(Object k) { return true; }
                @Override public MonsterStrings get(Object k) {
                    MonsterStrings m = new MonsterStrings();
                    m.NAME = String.valueOf(k);
                    m.MOVES = new String[]{"", "", "", "", "", "", "", "", "", ""};
                    m.DIALOG = new String[]{"", "", "", "", "", "", "", "", "", ""};
                    return m;
                }
            });
            Field tutField = LocalizedStrings.class.getDeclaredField("tutorials");
            tutField.setAccessible(true);
            tutField.set(null, new HashMap<String, TutorialStrings>() {
                @Override public boolean containsKey(Object k) { return true; }
                @Override public TutorialStrings get(Object k) {
                    TutorialStrings t = new TutorialStrings();
                    t.TEXT = new String[]{"", "", "", "", ""};
                    t.LABEL = new String[]{"", "", "", "", ""};
                    return t;
                }
            });
            Field charField = LocalizedStrings.class.getDeclaredField("characters");
            charField.setAccessible(true);
            charField.set(null, new HashMap<String, CharacterStrings>() {
                @Override public boolean containsKey(Object k) { return true; }
                @Override public CharacterStrings get(Object k) {
                    CharacterStrings c = new CharacterStrings();
                    c.NAMES = new String[]{"", "", "", "", ""};
                    c.TEXT = new String[]{"", "", "", "", ""};
                    return c;
                }
            });
            Field powField = LocalizedStrings.class.getDeclaredField("powers");
            powField.setAccessible(true);
            powField.set(null, new HashMap<String, PowerStrings>() {
                @Override public boolean containsKey(Object k) { return true; }
                @Override public PowerStrings get(Object k) {
                    PowerStrings p = new PowerStrings();
                    p.NAME = String.valueOf(k);
                    p.DESCRIPTIONS = new String[]{"", "", "", "", ""};
                    return p;
                }
            });
            Field potField = LocalizedStrings.class.getDeclaredField("potions");
            potField.setAccessible(true);
            potField.set(null, new HashMap<String, PotionStrings>() {
                @Override public boolean containsKey(Object k) { return true; }
                @Override public PotionStrings get(Object k) {
                    PotionStrings ps = new PotionStrings();
                    ps.NAME = String.valueOf(k);
                    ps.DESCRIPTIONS = new String[]{"", "", "", "", ""};
                    return ps;
                }
            });
            Field relField = LocalizedStrings.class.getDeclaredField("relics");
            relField.setAccessible(true);
            relField.set(null, new HashMap<String, RelicStrings>() {
                @Override public boolean containsKey(Object k) { return true; }
                @Override public RelicStrings get(Object k) {
                    RelicStrings rs = new RelicStrings();
                    rs.NAME = String.valueOf(k);
                    rs.FLAVOR = "";
                    rs.DESCRIPTIONS = new String[]{"", "", "", "", ""};
                    return rs;
                }
            });
            com.badlogic.gdx.Gdx.files = (com.badlogic.gdx.Files) java.lang.reflect.Proxy.newProxyInstance(
                com.badlogic.gdx.Files.class.getClassLoader(),
                new Class<?>[]{com.badlogic.gdx.Files.class},
                new java.lang.reflect.InvocationHandler() {
                    @Override
                    public Object invoke(Object proxy, Method method, Object[] args) {
                        if (method.getReturnType().equals(com.badlogic.gdx.files.FileHandle.class)) {
                            return new com.badlogic.gdx.files.FileHandle() {
                                @Override public boolean exists() { return false; }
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
    private static <T> T alloc(Class<T> cls) throws Exception {
        return (T) allocateMethod.invoke(unsafe, cls);
    }

    private static void assertTrue(String msg, boolean cond) {
        if (!cond) throw new AssertionError("FAILED: " + msg);
    }

    private static Ironclad mkPlayer(boolean withDome) throws Exception {
        Ironclad p = alloc(Ironclad.class);
        p.currentHealth = 20;
        p.maxHealth = 80;
        p.currentBlock = 0;
        p.relics = new ArrayList<>();
        if (withDome) {
            RunicDome dome = alloc(RunicDome.class);
            Field fRelicId = com.megacrit.cardcrawl.relics.AbstractRelic.class.getDeclaredField("relicId");
            fRelicId.setAccessible(true);
            fRelicId.set(dome, "Runic Dome");
            p.relics.add(dome);
        }
        BlockPotion bp = alloc(BlockPotion.class);
        bp.ID = "Block Potion";
        p.potions = new ArrayList<>();
        p.potions.add(bp);
        return p;
    }

    private static JawWorm mkJawWorm(AbstractMonster.Intent intent, int dmg, boolean multi, int hits, byte nextMove, byte... hist) throws Exception {
        JawWorm jw = alloc(JawWorm.class);
        jw.id = "JawWorm";
        jw.currentHealth = 42;
        jw.maxHealth = 42;
        jw.currentBlock = 0;
        jw.intent = intent;
        jw.nextMove = nextMove;
        jw.powers = new ArrayList<>();
        jw.moveHistory = new ArrayList<>();
        for (byte b : hist) jw.moveHistory.add(b);

        Field fBase = AbstractMonster.class.getDeclaredField("intentBaseDmg");
        fBase.setAccessible(true);
        fBase.setInt(jw, dmg);
        Field fDmg = AbstractMonster.class.getDeclaredField("intentDmg");
        fDmg.setAccessible(true);
        fDmg.setInt(jw, dmg * (multi ? hits : 1));
        Field fMulti = AbstractMonster.class.getDeclaredField("isMultiDmg");
        fMulti.setAccessible(true);
        fMulti.setBoolean(jw, multi);
        Field fAmt = AbstractMonster.class.getDeclaredField("intentMultiAmt");
        fAmt.setAccessible(true);
        fAmt.setInt(jw, hits);
        return jw;
    }

    public static void main(String[] args) throws Exception {
        Ironclad ctrl = mkPlayer(false);
        Ironclad dome = mkPlayer(true);

        // 1. JawWorm: executed move 2, current unexecuted secret move 1 (ATTACK 18x2)
        JawWorm jw = mkJawWorm(AbstractMonster.Intent.ATTACK, 18, true, 2, (byte) 1, (byte) 2, (byte) 1);
        String ctrlJson = BossSnapshotBuilder.monsterJson(ctrl, jw);
        assertTrue("ctrl exposes move_id:1 -> " + ctrlJson, ctrlJson.contains("\"move_id\":1"));
        assertTrue("ctrl exposes last_move_id:1 -> " + ctrlJson, ctrlJson.contains("\"last_move_id\":1"));
        assertTrue("ctrl exposes ATTACK -> " + ctrlJson, ctrlJson.contains("\"intent\":\"ATTACK\""));
        assertTrue("ctrl exposes intent_dmg:18 -> " + ctrlJson, ctrlJson.contains("\"intent_dmg\":18"));
        assertTrue("ctrl exposes intent_hits:2 -> " + ctrlJson, ctrlJson.contains("\"intent_hits\":2"));

        String domeJson = BossSnapshotBuilder.monsterJson(dome, jw);
        assertTrue("dome hides move_id:-1 -> " + domeJson, domeJson.contains("\"move_id\":-1"));
        assertTrue("dome strips trailing nextMove so last_move_id:2 -> " + domeJson, domeJson.contains("\"last_move_id\":2"));
        assertTrue("dome second_last_move_id:-1 -> " + domeJson, domeJson.contains("\"second_last_move_id\":-1"));
        assertTrue("dome hides intent:UNKNOWN -> " + domeJson, domeJson.contains("\"intent\":\"UNKNOWN\""));
        assertTrue("dome hides intent_dmg:0 -> " + domeJson, domeJson.contains("\"intent_dmg\":0"));
        assertTrue("dome hides intent_hits:0 -> " + domeJson, domeJson.contains("\"intent_hits\":0"));
        assertTrue("dome hides intent_block:0 -> " + domeJson, domeJson.contains("\"intent_block\":0"));
        assertTrue("dome hides intent_slimed:0 -> " + domeJson, domeJson.contains("\"intent_slimed\":0"));

        // 2. Public STUN must stay visible while move_id and dmg remain hidden under Runic Dome
        JawWorm stunned = mkJawWorm(AbstractMonster.Intent.STUN, 12, false, 1, (byte) 4, (byte) 1, (byte) 4);
        String stunJson = BossSnapshotBuilder.monsterJson(dome, stunned);
        assertTrue("dome keeps STUN visible -> " + stunJson, stunJson.contains("\"intent\":\"STUN\""));
        assertTrue("dome keeps move_id:-1 on STUN -> " + stunJson, stunJson.contains("\"move_id\":-1"));

        // 3. BookOfStabbing: completed history [1, 2], current unexecuted turn move 1 (stabCount incremented to 3)
        //    vs current unexecuted move 2 (stabCount remains 2). Runic Dome must return 2 for BOTH!
        BookOfStabbing bosMulti = alloc(BookOfStabbing.class);
        bosMulti.id = "BookOfStabbing";
        bosMulti.nextMove = (byte) 1;
        bosMulti.moveHistory = new ArrayList<>();
        bosMulti.moveHistory.add((byte) 1);
        bosMulti.moveHistory.add((byte) 2);
        bosMulti.moveHistory.add((byte) 1);
        Field stabF = BookOfStabbing.class.getDeclaredField("stabCount");
        stabF.setAccessible(true);
        stabF.setInt(bosMulti, 3);

        BookOfStabbing bosSingle = alloc(BookOfStabbing.class);
        bosSingle.id = "BookOfStabbing";
        bosSingle.nextMove = (byte) 2;
        bosSingle.moveHistory = new ArrayList<>();
        bosSingle.moveHistory.add((byte) 1);
        bosSingle.moveHistory.add((byte) 2);
        bosSingle.moveHistory.add((byte) 2);
        stabF.setInt(bosSingle, 2);

        if (BossSnapshotBuilder.getMonsterMiscInfo(ctrl, bosMulti) != 3) {
            throw new AssertionError("ctrl expected stabCount 3");
        }
        int dMulti = BossSnapshotBuilder.getMonsterMiscInfo(dome, bosMulti);
        int dSingle = BossSnapshotBuilder.getMonsterMiscInfo(dome, bosSingle);
        if (dMulti != 2 || dSingle != 2) {
            throw new AssertionError("Runic Dome leaked BookOfStabbing stabCount: dMulti=" + dMulti + " dSingle=" + dSingle);
        }

        // 4. CombatAgentDriver.computeIncomingIntentDamage & pickSafetyPotionAction must short-circuit
        //    to 0 / -1 under Runic Dome without reading monster intents.
        Method mIncoming = CombatAgentDriver.class.getDeclaredMethod(
            "computeIncomingIntentDamage", com.megacrit.cardcrawl.characters.AbstractPlayer.class
        );
        mIncoming.setAccessible(true);
        int domeIncoming = (Integer) mIncoming.invoke(null, dome);
        assertTrue("Runic Dome computeIncomingIntentDamage must return 0, got " + domeIncoming, domeIncoming == 0);

        CombatAgentDriver driver = alloc(CombatAgentDriver.class);
        float[] mask = new float[StateEncoder.ACTION_DIM];
        for (int i = 0; i < mask.length; i++) mask[i] = 1.0f;
        int domePot = driver.pickSafetyPotionAction(dome, mask);
        assertTrue("Runic Dome must disable clairvoyant safety potion trigger, got " + domePot, domePot == -1);

        System.out.println("[JAVA-RUNIC-DOME] ALL CHECKS PASSED");
    }
}
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "classes"
    out_dir.mkdir(parents=True, exist_ok=True)
    cp_libs = f"{MOD_DIR / 'lib' / 'desktop-1.0.jar'};{MOD_DIR / 'lib' / 'BaseMod.jar'};{MOD_DIR / 'lib' / 'ModTheSpire.jar'};{MOD_DIR / 'lib' / 'onnxruntime.jar'};{main_out}"
    comp = subprocess.run(
        ["javac", "--release", "8", "-proc:none", "-encoding", "UTF-8", "-cp", cp_libs, "-d", str(out_dir), str(java_src)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert comp.returncode == 0, f"javac failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"
    res = subprocess.run(
        ["java", "-cp", f"{out_dir};{cp_libs}", "RunicDomeParityCheck"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res.returncode == 0, f"Java check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "[JAVA-RUNIC-DOME] ALL CHECKS PASSED" in res.stdout
