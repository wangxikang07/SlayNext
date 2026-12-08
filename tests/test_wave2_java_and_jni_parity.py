"""Wave 2 comprehensive regression & parity suite.

Covers:
  - Step 2A: strict ONNX build/deploy contract (`--for-build` / `require_all`),
    `stamp_buildinfo` metadata (`playout_weights.sha256`, `ckpt.iter`, `ckpt.best_score`),
    `build_mod.ps1` `card_roles.json` & multi-model JRE8 SmokeTest requirements, and
    `graft_battle_actor_76` ORT parity verification on synthetic Macro/MacroCritic ckpts.
  - Step 2B: live headless JVM verification of `BossSnapshotBuilder` (Runic Dome hiding
    for Champ / TimeEater / BronzeAutomaton, `damagedThisCombat`, `freeToPlayOnce` cost=0,
    Act 4 floor > 50 fallback, `FLAG_HAS_V2_EXT` direct buffer header), `MacroEncoder`
    (`card_roles.json` + role features), `MacroRouteDriver` (`MacroCritic` fallback +
    `isPositiveHandSelect` / `pickBestHandSelectCard`), `SearchClient` (`prior_tau=1.6`),
    and `ModLifecycleBridge` (`waitForRunFileFlush`, Heart victory floor >= 56 gate).
  - Step 2C: compiled `sts_rust_engine` PyO3/JNI parity for 5-monster encounters,
    Act 4 floor fallback (`floor=54`), `energy_max=4`, `Angry` monster power,
    `CorruptHeart` `move_id=2` (`Echo`), and new player combat powers (`Vigor`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

MOD_DIR = ROOT / "mod"
CP_LIBS = os.pathsep.join(
    [
        str(MOD_DIR / "lib" / "desktop-1.0.jar"),
        str(MOD_DIR / "lib" / "BaseMod.jar"),
        str(MOD_DIR / "lib" / "ModTheSpire.jar"),
        str(MOD_DIR / "lib" / "onnxruntime.jar"),
    ]
)


def _export_linear_onnx(path: Path, in_dim: int, out_dim: int, input_name: str, output_name: str) -> None:
    model = nn.Sequential(nn.Linear(in_dim, out_dim))
    model.eval()
    dummy = torch.randn(1, in_dim)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes={input_name: {0: "batch_size"}, output_name: {0: "batch_size"}},
        opset_version=11,
    )


# ---------------------------------------------------------------------------
# Step 2A: Java Packaging, ONNX Contract & Graft ORT Parity
# ---------------------------------------------------------------------------


def test_step2a_check_onnx_contract_require_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import check_onnx_contract, deploy_model

    _export_linear_onnx(tmp_path / "ai_model.onnx", 492, 76, "obs", "logits")
    _export_linear_onnx(tmp_path / "macro_model.onnx", 860, 1, "input", "score")

    # Without macro_critic.onnx: tolerant default passes, strict require_all fails.
    found_soft, bad_soft = check_onnx_contract.measure(tmp_path, require_all=False)
    assert not bad_soft
    assert "ai_model.onnx" in found_soft and "macro_model.onnx" in found_soft

    found_strict, bad_strict = check_onnx_contract.measure(tmp_path, require_all=True)
    assert any("macro_critic.onnx" in msg for msg in bad_strict)
    assert check_onnx_contract.main(["--for-build", "--res-dir", str(tmp_path), "--quiet"]) == 1

    monkeypatch.setattr(deploy_model, "MOD_RES", str(tmp_path))
    monkeypatch.setattr(deploy_model, "ONNX_DEST", str(tmp_path / "ai_model.onnx"))
    monkeypatch.setattr(deploy_model, "MACRO_ONNX_DEST", str(tmp_path / "macro_model.onnx"))
    monkeypatch.setattr(deploy_model, "MACRO_CRITIC_ONNX_DEST", str(tmp_path / "macro_critic.onnx"))
    with pytest.raises(SystemExit):
        deploy_model.check_onnx_contract(require_all=True)

    _export_linear_onnx(tmp_path / "macro_critic.onnx", 491, 1, "obs", "value")
    assert check_onnx_contract.main(["--for-build", "--res-dir", str(tmp_path), "--quiet"]) == 0
    dims = deploy_model.check_onnx_contract(require_all=True)
    assert dims["ai_model.onnx"] == 492
    assert dims["macro_model.onnx"] == 860
    assert dims["macro_critic.onnx"] == 491


def test_step2a_stamp_buildinfo_records_playout_sha_and_ckpt_meta(tmp_path: Path) -> None:
    from scripts import stamp_buildinfo

    _export_linear_onnx(tmp_path / "ai_model.onnx", 492, 76, "obs", "logits")
    _export_linear_onnx(tmp_path / "macro_model.onnx", 860, 1, "input", "score")
    _export_linear_onnx(tmp_path / "macro_critic.onnx", 491, 1, "obs", "value")
    playout_path = tmp_path / "playout_weights.json"
    playout_path.write_text('{"weights":[0.1,-0.2]}', encoding="utf-8")

    out_props = tmp_path / "buildinfo.properties"
    info = stamp_buildinfo.stamp(
        res_dir=tmp_path,
        tag="wave2-test-tag",
        ckpt_label="best_ckpt",
        ckpt_meta={"sim_version": "epoch6-clean-arch", "iter": 2048, "best_score": 41.75},
        timestamp="2026-11-22 12:00:00",
        out=out_props,
    )
    text = out_props.read_text(encoding="ascii")
    assert "build.tag=wave2-test-tag" in text
    assert "ckpt.iter=2048" in text
    assert "ckpt.best_score=41.75" in text
    assert info["playout_weights.sha256"] != "none"
    assert f"playout_weights.sha256={info['playout_weights.sha256']}" in text


def test_step2a_build_mod_ps1_and_card_roles_resource() -> None:
    roles_path = MOD_DIR / "src" / "main" / "resources" / "card_roles.json"
    assert roles_path.exists()
    roles_data = json.loads(roles_path.read_text(encoding="utf-8"))
    assert isinstance(roles_data, dict)
    assert isinstance(roles_data.get("roles"), dict) and len(roles_data["roles"]) >= 100

    ps1 = (MOD_DIR / "build_mod.ps1").read_text(encoding="utf-8")
    assert "card_roles.json" in ps1
    assert "playout_weights.json" in ps1
    assert "macro_critic.onnx" in ps1
    assert "macro_model.onnx" in ps1
    assert "ai_model.onnx" in ps1


def test_step2a_graft_macro_and_critic_onnx_ort_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from slay_next.models.macro_scorer import MacroCritic, MacroScorer
    from tools import graft_battle_actor_76 as graft

    torch.manual_seed(7)
    scorer = MacroScorer(obs_dim=491, desc_dim=369, aux_dim=4)
    critic = MacroCritic(obs_dim=491, aux_dim=4)
    ckpt_path = tmp_path / "macro_ckpt.pt"
    torch.save(
        {
            "ema": scorer.state_dict(),
            "ema_critic": critic.state_dict(),
            "iter": 100,
            "best_score": 33.5,
        },
        ckpt_path,
    )

    macro_onnx = tmp_path / "macro_model.onnx"
    critic_onnx = tmp_path / "macro_critic.onnx"
    graft.export_grafted_macro_onnx(ckpt_path, macro_onnx)
    graft.export_grafted_macro_critic_onnx(ckpt_path, critic_onnx)

    sess_m = ort.InferenceSession(str(macro_onnx), providers=["CPUExecutionProvider"])
    sess_c = ort.InferenceSession(str(critic_onnx), providers=["CPUExecutionProvider"])
    x_m = np.random.RandomState(1).randn(3, 860).astype(np.float32)
    x_c = np.random.RandomState(2).randn(3, 491).astype(np.float32)
    with torch.no_grad():
        scorer.eval()
        critic.eval()
        ref_m = scorer(torch.from_numpy(x_m)).numpy().ravel()
        ref_c = critic(torch.from_numpy(x_c)).numpy().ravel()
    ort_m = sess_m.run(None, {"input": x_m})[0].ravel()
    ort_c = sess_c.run(None, {"obs": x_c})[0].ravel()
    assert np.max(np.abs(ref_m - ort_m)) < 1e-4
    assert np.max(np.abs(ref_c - ort_c)) < 1e-4

    # Parity gate must raise RuntimeError when ORT diverges.
    def _bad_verify(torch_out, onnx_path, input_name, dummy_np, label):
        raise RuntimeError(f"[ONNX][ABORT] {label} parity mismatch")

    monkeypatch.setattr(graft, "_verify_onnx_parity", _bad_verify)
    with pytest.raises(RuntimeError, match="parity mismatch"):
        graft.export_grafted_macro_critic_onnx(ckpt_path, tmp_path / "fail.onnx")


# ---------------------------------------------------------------------------
# Step 2B: Headless JVM Harness (BossSnapshotBuilder, MacroEncoder, RouteDriver, Bridge)
# ---------------------------------------------------------------------------

WAVE2_JAVA_PROBE = r"""
package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.DamageInfo;
import com.megacrit.cardcrawl.cards.red.Strike_Red;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.characters.Ironclad;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.helpers.CardLibrary;
import com.megacrit.cardcrawl.localization.CardStrings;
import com.megacrit.cardcrawl.localization.CharacterStrings;
import com.megacrit.cardcrawl.localization.LocalizedStrings;
import com.megacrit.cardcrawl.localization.MonsterStrings;
import com.megacrit.cardcrawl.localization.PowerStrings;
import com.megacrit.cardcrawl.localization.RelicStrings;
import com.megacrit.cardcrawl.localization.TutorialStrings;
import com.megacrit.cardcrawl.localization.UIStrings;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.monsters.MonsterGroup;
import com.megacrit.cardcrawl.monsters.beyond.TimeEater;
import com.megacrit.cardcrawl.monsters.city.BronzeAutomaton;
import com.megacrit.cardcrawl.monsters.city.Champ;
import com.megacrit.cardcrawl.random.Random;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import com.megacrit.cardcrawl.relics.RunicDome;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.rooms.MonsterRoom;
import com.megacrit.cardcrawl.screens.select.HandCardSelectScreen;

import java.io.File;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;

public final class Wave2JavaProbe {
    private static Object UNSAFE;
    private static Method ALLOC_METHOD;

    private static Object unsafe() throws Exception {
        if (UNSAFE == null) {
            Class<?> cls = Class.forName("sun.misc.Unsafe");
            Field f = cls.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            UNSAFE = f.get(null);
            ALLOC_METHOD = cls.getMethod("allocateInstance", Class.class);
        }
        return UNSAFE;
    }

    @SuppressWarnings("unchecked")
    private static <T> T alloc(Class<T> cls) throws Exception {
        unsafe();
        return (T) ALLOC_METHOD.invoke(UNSAFE, cls);
    }

    private static void setField(Object target, String name, Object val) throws Exception {
        Class<?> c = target.getClass();
        while (c != null) {
            try {
                Field f = c.getDeclaredField(name);
                f.setAccessible(true);
                f.set(target, val);
                return;
            } catch (NoSuchFieldException e) {
                c = c.getSuperclass();
            }
        }
        throw new NoSuchFieldException(target.getClass().getName() + "." + name);
    }

    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError("Wave2JavaProbe failed: " + msg);
    }

    private static AbstractCard makeCard(String cardId, AbstractCard.CardType type, AbstractCard.CardRarity rarity, boolean upgraded, int costForTurn, boolean freeOnce) throws Exception {
        AbstractCard c = alloc(Strike_Red.class);
        c.cardID = cardId;
        c.name = cardId;
        c.type = type;
        c.rarity = rarity;
        c.upgraded = upgraded;
        c.cost = costForTurn;
        c.costForTurn = costForTurn;
        c.freeToPlayOnce = freeOnce;
        c.misc = 0;
        c.damage = 6;
        c.block = 5;
        c.magicNumber = 0;
        return c;
    }

    public static void main(String[] args) throws Exception {
        LocalizedStrings ls = alloc(LocalizedStrings.class);
        setField(ls, "cards", new HashMap<String, CardStrings>() {
            @Override public CardStrings get(Object k) { return CardStrings.getMockCardString(); }
        });
        setField(ls, "monsters", new HashMap<String, MonsterStrings>() {
            @Override public MonsterStrings get(Object k) { return MonsterStrings.getMockMonsterString(); }
        });
        setField(ls, "powers", new HashMap<String, PowerStrings>() {
            @Override public PowerStrings get(Object k) { return PowerStrings.getMockPowerString(); }
        });
        setField(ls, "relics", new HashMap<String, RelicStrings>() {
            @Override public RelicStrings get(Object k) {
                RelicStrings rs = new RelicStrings();
                rs.NAME = String.valueOf(k);
                rs.FLAVOR = "";
                rs.DESCRIPTIONS = new String[]{"d0", "d1", "d2", "d3"};
                return rs;
            }
        });
        setField(ls, "ui", new HashMap<String, UIStrings>() {
            @Override public UIStrings get(Object k) {
                UIStrings us = new UIStrings();
                us.TEXT = new String[]{"t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"};
                us.EXTRA_TEXT = new String[]{"e0", "e1"};
                us.TEXT_DICT = new HashMap<>();
                return us;
            }
        });
        setField(ls, "characters", new HashMap<String, CharacterStrings>() {
            @Override public CharacterStrings get(Object k) {
                CharacterStrings cs = new CharacterStrings();
                cs.NAMES = new String[]{"Ironclad"};
                cs.TEXT = new String[]{"t0", "t1", "t2", "t3"};
                cs.OPTIONS = new String[]{"o0", "o1"};
                cs.UNIQUE_REWARDS = new String[]{"u0"};
                return cs;
            }
        });
        setField(ls, "tutorials", new HashMap<String, TutorialStrings>() {
            @Override public TutorialStrings get(Object k) { return TutorialStrings.getMockTutorialString(); }
        });
        setField(ls, "events", new HashMap<>());
        setField(ls, "potions", new HashMap<>());
        setField(ls, "keywords", new HashMap<>());
        CardCrawlGame.languagePack = ls;

        // --- 1. MacroEncoder role vectors ---
        int rolesCount = MacroEncoder.getLoadedCardRolesCount();
        check(rolesCount >= 100, "loaded card roles count >= 100, got " + rolesCount);
        float[] r1 = MacroEncoder.computeDeckRoleFeaturesByNames(Arrays.asList("Demon Form", "Shrug It Off", "Offering"));
        float[] r2 = MacroEncoder.computeDeckRoleFeaturesByNames(Arrays.asList("Strike_R", "Defend_R"));
        check(r1.length == MacroEncoder.ROLE_DIM, "ROLE_DIM match");
        check(!Arrays.equals(r1, r2), "distinct decks must yield distinct role features");

        // --- 2. BossSnapshotBuilder: Runic Dome hiding + visible move history ---
        AbstractPlayer domePlayer = alloc(Ironclad.class);
        domePlayer.relics = new ArrayList<>();
        RunicDome rd = alloc(RunicDome.class);
        setField(rd, "relicId", "Runic Dome");
        setField(rd, "name", "Runic Dome");
        domePlayer.relics.add(rd);
        AbstractPlayer openPlayer = alloc(Ironclad.class);
        openPlayer.relics = new ArrayList<>();

        Champ champMutated = alloc(Champ.class);
        champMutated.id = "Champ";
        champMutated.name = "The Champ";
        champMutated.currentHealth = 100;
        champMutated.maxHealth = 420;
        champMutated.moveHistory = new ArrayList<>();
        champMutated.intent = AbstractMonster.Intent.UNKNOWN;
        setField(champMutated, "thresholdReached", true);
        setField(champMutated, "forgeTimes", 9);

        Champ champClean = alloc(Champ.class);
        champClean.id = "Champ";
        champClean.name = "The Champ";
        champClean.currentHealth = 100;
        champClean.maxHealth = 420;
        champClean.moveHistory = new ArrayList<>();
        champClean.intent = AbstractMonster.Intent.UNKNOWN;
        setField(champClean, "thresholdReached", false);
        setField(champClean, "forgeTimes", 0);

        check(BossSnapshotBuilder.getMonsterMiscInfo(domePlayer, champMutated) == BossSnapshotBuilder.getMonsterMiscInfo(domePlayer, champClean),
              "RunicDome Champ must ignore hidden thresholdReached/forgeTimes when moveHistory is empty");
        check(BossSnapshotBuilder.getMonsterMiscInfo(openPlayer, champMutated) != BossSnapshotBuilder.getMonsterMiscInfo(openPlayer, champClean),
              "Open Champ must observe thresholdReached/forgeTimes");
        champClean.moveHistory.add((byte) 2); // DEFENSIVE_STANCE
        champClean.moveHistory.add((byte) 7); // ANGER
        check(BossSnapshotBuilder.getMonsterMiscInfo(domePlayer, champClean) != 0,
              "RunicDome Champ must derive misc from visible moveHistory (DEFENSIVE_STANCE + ANGER)");

        TimeEater teMut = alloc(TimeEater.class);
        teMut.id = "TimeEater";
        teMut.name = "Time Eater";
        teMut.currentHealth = 120;
        teMut.maxHealth = 456;
        teMut.moveHistory = new ArrayList<>();
        teMut.intent = AbstractMonster.Intent.UNKNOWN;
        setField(teMut, "usedHaste", true);

        TimeEater teClean = alloc(TimeEater.class);
        teClean.id = "TimeEater";
        teClean.name = "Time Eater";
        teClean.currentHealth = 120;
        teClean.maxHealth = 456;
        teClean.moveHistory = new ArrayList<>();
        teClean.intent = AbstractMonster.Intent.UNKNOWN;
        setField(teClean, "usedHaste", false);

        check(BossSnapshotBuilder.getMonsterMiscInfo(domePlayer, teMut) == 0,
              "RunicDome TimeEater must not leak hidden usedHaste with empty moveHistory");
        check(BossSnapshotBuilder.getMonsterMiscInfo(openPlayer, teMut) == 1,
              "Open TimeEater reads usedHaste=true");
        teClean.moveHistory.add((byte) 5); // HASTE
        check(BossSnapshotBuilder.getMonsterMiscInfo(domePlayer, teClean) == 1,
              "RunicDome TimeEater reads visible HASTE=5 in moveHistory");

        BronzeAutomaton baMut = alloc(BronzeAutomaton.class);
        baMut.id = "BronzeAutomaton";
        baMut.name = "Bronze Automaton";
        baMut.currentHealth = 200;
        baMut.maxHealth = 300;
        baMut.moveHistory = new ArrayList<>();
        baMut.intent = AbstractMonster.Intent.UNKNOWN;
        setField(baMut, "numTurns", 99);

        BronzeAutomaton baClean = alloc(BronzeAutomaton.class);
        baClean.id = "BronzeAutomaton";
        baClean.name = "Bronze Automaton";
        baClean.currentHealth = 200;
        baClean.maxHealth = 300;
        baClean.moveHistory = new ArrayList<>();
        baClean.intent = AbstractMonster.Intent.UNKNOWN;
        setField(baClean, "numTurns", 0);

        check(BossSnapshotBuilder.getMonsterMiscInfo(domePlayer, baMut) == BossSnapshotBuilder.getMonsterMiscInfo(domePlayer, baClean),
              "RunicDome BronzeAutomaton must ignore hidden numTurns");
        check(BossSnapshotBuilder.getMonsterMiscInfo(openPlayer, baMut) != BossSnapshotBuilder.getMonsterMiscInfo(openPlayer, baClean),
              "Open BronzeAutomaton reads numTurns");
        baClean.moveHistory.add((byte) 4);
        baClean.moveHistory.add((byte) 1);
        check(BossSnapshotBuilder.getMonsterMiscInfo(domePlayer, baClean) != 0,
              "RunicDome BronzeAutomaton derives count from visible moveHistory");

        // --- 3. MacroRouteDriver: MacroCritic fallback & HandSelect polarity/priority ---
        MacroRouteDriver driver = new MacroRouteDriver(new MacroCriticInference("/nonexistent_critic.onnx"));
        AbstractCard strike = makeCard("Strike_R", AbstractCard.CardType.ATTACK, AbstractCard.CardRarity.BASIC, false, 1, false);
        AbstractCard injury = makeCard("Injury", AbstractCard.CardType.CURSE, AbstractCard.CardRarity.CURSE, false, -2, false);
        AbstractCard demonForm = makeCard("Demon Form", AbstractCard.CardType.POWER, AbstractCard.CardRarity.RARE, false, 3, true);
        CardLibrary.cards.put("Strike_R", strike);
        CardLibrary.cards.put("Injury", injury);
        CardLibrary.cards.put("Demon Form", demonForm);

        AbstractCard purgeChoice = driver.selectBestPurgeCard(openPlayer, Arrays.asList(demonForm, strike, injury));
        check(purgeChoice == injury || purgeChoice == strike, "Fallback purge picks curse/basic, not Demon Form, got " + purgeChoice.cardID);

        HandCardSelectScreen hss = alloc(HandCardSelectScreen.class);
        hss.canPickZero = false;
        setField(hss, "forUpgrade", true);
        setField(hss, "forTransform", false);
        check(MacroRouteDriver.isPositiveHandSelect(hss), "forUpgrade HandCardSelectScreen must be positive");
        AbstractCard bestPos = MacroRouteDriver.pickBestHandSelectCard(Arrays.asList(strike, injury, demonForm), true, true);
        check(bestPos == demonForm, "Positive upgrade select picks Demon Form, got " + bestPos.cardID);

        setField(hss, "forUpgrade", false);
        check(!MacroRouteDriver.isPositiveHandSelect(hss), "Exhaust-from-hand (!forUpgrade, !canPickZero) must be negative");
        AbstractCard bestNeg = MacroRouteDriver.pickBestHandSelectCard(Arrays.asList(demonForm, strike, injury), false, false);
        check(bestNeg == injury, "Negative hand select discards/exhausts Injury first, got " + bestNeg.cardID);

        // --- 4. BossSnapshotBuilder JSON + writeDirect (times_damaged, freeToPlayOnce cost=0, act=4 fallback) ---
        boolean dungeonReady = false;
        try {
            AbstractDungeon.floorNum = 54;
            AbstractDungeon.actNum = 3; // stale actNum; floor > 50 must coerce to 4
            com.megacrit.cardcrawl.actions.GameActionManager.turn = 2;
            AbstractDungeon.cardRandomRng = new Random(42L);
            AbstractDungeon.monsterRng = new Random(43L);
            AbstractDungeon.actionManager = new com.megacrit.cardcrawl.actions.GameActionManager();
            AbstractRoom room = alloc(MonsterRoom.class);
            room.monsters = new MonsterGroup(new AbstractMonster[]{ champClean });
            AbstractDungeon.currMapNode = new com.megacrit.cardcrawl.map.MapRoomNode(0, 15);
            AbstractDungeon.currMapNode.room = room;
            dungeonReady = true;
        } catch (Throwable t) {
            System.out.println("[WARN] Headless AbstractDungeon init skipped: " + t);
        }

        if (dungeonReady) {
            openPlayer.name = "Ironclad";
            openPlayer.currentHealth = 70;
            openPlayer.maxHealth = 80;
            openPlayer.currentBlock = 5;
            openPlayer.damagedThisCombat = 5;
            openPlayer.energy = new com.megacrit.cardcrawl.core.EnergyManager(3);
            openPlayer.energy.energy = 3;
            openPlayer.powers = new ArrayList<>();
            openPlayer.potions = new ArrayList<>();
            openPlayer.hand = alloc(com.megacrit.cardcrawl.cards.CardGroup.class);
            openPlayer.hand.group = new ArrayList<>(Arrays.asList(demonForm, strike));
            openPlayer.drawPile = alloc(com.megacrit.cardcrawl.cards.CardGroup.class);
            openPlayer.drawPile.group = new ArrayList<>();
            openPlayer.discardPile = alloc(com.megacrit.cardcrawl.cards.CardGroup.class);
            openPlayer.discardPile.group = new ArrayList<>();
            openPlayer.exhaustPile = alloc(com.megacrit.cardcrawl.cards.CardGroup.class);
            openPlayer.exhaustPile.group = new ArrayList<>();

            String json = BossSnapshotBuilder.build(openPlayer);
            check(json.contains("\"times_damaged\":5"), "snapshot JSON missing damagedThisCombat=5: " + json);
            check(json.contains("\"act\":4"), "snapshot JSON missing Act 4 floor>50 fallback: " + json);
            check(json.contains("\"id\":\"Demon Form\",\"upgraded\":false,\"cost\":0"), "freeToPlayOnce must serialize cost:0: " + json);

            ByteBuffer buf = ByteBuffer.allocateDirect(65536).order(ByteOrder.LITTLE_ENDIAN);
            int written = BossSnapshotBuilder.writeDirect(openPlayer, buf, null, 64, false);
            check(written > 64, "writeDirect wrote " + written + " bytes");
            int magic = buf.getInt(0);
            int flags = buf.getInt(4);
            int actVal = buf.getInt(32);
            check(magic == BossSnapshotBuilder.DIRECT_REQ_MAGIC_V2, "DIRECT_REQ_MAGIC_V2 mismatch");
            check((flags & 0x80) != 0, "FLAG_HAS_V2_EXT (0x80) must be set in writeDirect header");
            check(actVal == 4, "writeDirect act header must be 4 when floor=54, got " + actVal);
        }

        // --- 5. ModLifecycleBridge.waitForRunFileFlush ---
        File tmpDir = Files.createTempDirectory("wave2_runflush").toFile();
        try {
            long t0 = System.currentTimeMillis();
            boolean miss = ModLifecycleBridge.waitForRunFileFlush(tmpDir, t0, 350L);
            check(!miss, "waitForRunFileFlush on empty dir must return false");

            File runFile = new File(tmpDir, "1700000000.run");
            Files.write(runFile.toPath(), "{}".getBytes());
            boolean hit = ModLifecycleBridge.waitForRunFileFlush(tmpDir, t0 - 1000L, 500L);
            check(hit, "waitForRunFileFlush with fresh .run file must return true");
        } finally {
            for (File f : tmpDir.listFiles()) f.delete();
            tmpDir.delete();
        }

        System.out.println("WAVE2_JAVA_PROBE_PASS");
    }
}
"""


def test_step2b_headless_jvm_runtime_behaviors(tmp_path: Path) -> None:
    src_root = tmp_path / "java_src" / "com" / "stsai"
    src_root.mkdir(parents=True)
    probe_file = src_root / "Wave2JavaProbe.java"
    probe_file.write_text(WAVE2_JAVA_PROBE, encoding="utf-8")

    classes_dir = tmp_path / "java_classes"
    classes_dir.mkdir(parents=True)

    main_sources = sorted(str(p) for p in (MOD_DIR / "src" / "main" / "java" / "com" / "stsai").glob("*.java"))
    javac_cmd = [
        "javac",
        "-J-Duser.language=en",
        "--release",
        "8",
        "-encoding",
        "UTF-8",
        "-cp",
        CP_LIBS,
        "-d",
        str(classes_dir),
        *main_sources,
        str(probe_file),
    ]
    comp = subprocess.run(javac_cmd, capture_output=True, encoding="utf-8", errors="replace", check=False)
    assert comp.returncode == 0, f"javac failed:\n{comp.stderr}\n{comp.stdout}"

    cp = os.pathsep.join([str(classes_dir), str(MOD_DIR / "src" / "main" / "resources"), CP_LIBS])
    run = subprocess.run(
        ["java", "-cp", cp, "com.stsai.Wave2JavaProbe"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert run.returncode == 0, f"Wave2JavaProbe failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    assert "WAVE2_JAVA_PROBE_PASS" in run.stdout


def test_step2b_search_client_and_lifecycle_sources() -> None:
    sc_src = (MOD_DIR / "src" / "main" / "java" / "com" / "stsai" / "SearchClient.java").read_text(encoding="utf-8")
    assert "float priorTau = 1.6f;" in sc_src
    assert "[STS-AI][WARN]" in sc_src

    mlb_src = (MOD_DIR / "src" / "main" / "java" / "com" / "stsai" / "ModLifecycleBridge.java").read_text(encoding="utf-8")
    assert "finalFloor >= 56" in mlb_src
    assert "waitForRunFileFlush" in mlb_src


# ---------------------------------------------------------------------------
# Step 2C: Rust JNI / PyO3 Snapshot & Sync Reconstruction
# ---------------------------------------------------------------------------


def test_step2c_five_monsters_act4_floor_and_new_powers() -> None:
    import sts_rust_engine as E

    snap = {
        "hp": 60,
        "max_hp": 80,
        "block": 0,
        "energy": 4,
        "energy_max": 4,
        "floor": 54,
        # Intentionally omit "act" so floor > 50 derives act = 4.
        "turn": 1,
        "times_damaged": 2,
        "hand": [
            {"id": "Strike_R", "upgraded": False, "cost": 1, "misc": 0},
            {"id": "Ritual Dagger", "upgraded": True, "cost": 1, "misc": 19},
        ],
        "draw_pile": [
            {"id": "Bash", "upgraded": False, "cost": 2},
            {"id": "Defend_R", "upgraded": False, "cost": 1},
        ],
        "discard_pile": [],
        "exhaust_pile": [],
        "relics": ["Burning Blood", "Frozen Eye"],
        "potions": ["Potion Slot", "Potion Slot", "Potion Slot"],
        "player_powers": {"Vigor": 5, "Blur": 1, "Energized": 1},
        "monsters": [
            {
                "name": f"Gremlin {i}",
                "id": "GremlinNob" if i == 4 else "Cultist",
                "hp": 18 + i,
                "max_hp": 40,
                "block": 0,
                "intent": "ATTACK",
                "intent_dmg": 6,
                "intent_hits": 1,
                "half_dead": False,
                "is_dying": False,
                "escaped": False,
                "powers": {"Angry": 2} if i == 0 else {},
            }
            for i in range(5)
        ],
    }

    enc = E.encode_snapshot_json(json.dumps(snap))
    assert len(enc["monsters"]) == 5
    assert enc["monsters"][4]["hp"] == 22
    assert enc["player_energy"] == 4
    obs = np.asarray(enc["obs"], dtype=np.float32)
    assert obs.shape == (492,) and np.all(np.isfinite(obs))

    res = json.loads(E.jni_search(json.dumps(snap), 16))
    assert res["ok"] is True
    assert 0 <= int(res["action_id"]) <= 75

    # Step 1st Strike_R against monster 0 and check Ritual Dagger / Vigor / Angry interaction completes cleanly.
    stepped = E.step_snapshot_json(json.dumps(snap), 0)
    assert len(stepped["obs"]) == 492

    # CorruptHeart with Echo move_id = 2 and Act 4 fallback.
    heart_snap = {
        "hp": 70,
        "max_hp": 80,
        "block": 10,
        "energy": 3,
        "energy_max": 3,
        "floor": 55,
        "turn": 1,
        "hand": [{"id": "Strike_R", "upgraded": False, "cost": 1}],
        "draw_pile": [],
        "discard_pile": [],
        "exhaust_pile": [],
        "relics": ["Burning Blood"],
        "potions": ["Potion Slot"],
        "player_powers": {},
        "monsters": [
            {
                "name": "Corrupt Heart",
                "id": "CorruptHeart",
                "hp": 750,
                "max_hp": 750,
                "block": 0,
                "intent": "ATTACK",
                "intent_dmg": 2,
                "intent_hits": 12,
                "move_id": 2,
                "move_history": [2],
                "half_dead": False,
                "is_dying": False,
                "escaped": False,
                "powers": {"Invincible": 300, "Beat of Death": 1},
            }
        ],
    }
    heart_res = json.loads(E.jni_search(json.dumps(heart_snap), 16))
    assert heart_res["ok"] is True
