# REAL turn-1 telegraph census — operator acceptance criterion

> Regenerated 2026-10-02 with the per-slot classification fix.
>
> **Why regenerated:** the first version classified every monster in a
> multi-monster encounter using slot 0's obs dims (mi=0), so a 3-Sentry
> fight reported Sentry_Left's telegraph for all three sentries. That
> corrupted every multi-monster row (Sentry 99% DEBUFF was really
> Sentry_Left slot 0; GremlinFat 41/38/20 was really 98% ATTACK_DEBUFF).
> Each monster is now classified at ITS OWN slot index.

## Method

- source: `_sts_instances/p*/obsdump.jsonl`, filtered `snap.turn == 1`,
  so each battle contributes exactly one genuine first telegraph
  (this also makes intent[0] == intent[1] == intent[2] within a battle).
- class from intent-flag dims 47/48/49, with dim 43 (block) resolving DEFEND_BUFF.
- verdict thresholds: **DETERMINISTIC** top class >= 95%;
>   **RANDOMIZED** top class < 90%.
>
> The verdict is the ACCEPTANCE SPEC for the engine, not a description of it:
> a DETERMINISTIC monster must stay single-valued (randomizing it would create a
> new bias), a RANDOMIZED monster must match its distribution.

## Table

| monster | n | distribution | verdict |
|---|---|---|---|
| Sentry | 4951 | DEBUFF:3392(68%), ATTACK:1535(31%), PASSIVE:24(0%) | RANDOMIZED |
| Cultist | 3908 | BUFF:3790(96%), PASSIVE:118(3%) | DETERMINISTIC |
| FuzzyLouseDefensive | 3287 | ATTACK:2536(77%), DEBUFF:751(22%) | RANDOMIZED |
| FuzzyLouseNormal | 3218 | ATTACK:2397(74%), BUFF:645(20%), DEFEND_BUFF:170(5%), PASSIVE:6(0%) | RANDOMIZED |
| JawWorm | 2775 | ATTACK:2533(91%), DEFEND_BUFF:98(3%), BUFF:94(3%), PASSIVE:50(1%) | MOSTLY-DET |
| FungiBeast | 2409 | ATTACK:1491(61%), BUFF:886(36%), PASSIVE:32(1%) | RANDOMIZED |
| Byrd | 2365 | ATTACK:1321(55%), BUFF:872(36%), PASSIVE:172(7%) | RANDOMIZED |
| SpikeSlime_S | 1936 | ATTACK:1758(90%), DEAD:176(9%), PASSIVE:2(0%) | MOSTLY-DET |
| Looter | 1820 | ATTACK:1786(98%), PASSIVE:34(1%) | DETERMINISTIC |
| SlaverBlue | 1800 | ATTACK:1119(62%), ATTACK_DEBUFF:649(36%), PASSIVE:32(1%) | RANDOMIZED |
| AcidSlime_S | 1604 | DEBUFF:775(48%), ATTACK:703(43%), DEAD:126(7%) | RANDOMIZED |
| SpikeSlime_M | 1474 | DEBUFF:1044(70%), ATTACK_DEBUFF:424(28%), PASSIVE:6(0%) | RANDOMIZED |
| AcidSlime_M | 1450 | ATTACK:586(40%), DEBUFF:433(29%), ATTACK_DEBUFF:427(29%), PASSIVE:4(0%) | RANDOMIZED |
| Chosen | 1420 | ATTACK:1361(95%), PASSIVE:59(4%) | DETERMINISTIC |
| GremlinNob | 1361 | BUFF:1356(99%), PASSIVE:5(0%) | DETERMINISTIC |
| SphericGuardian | 1319 | PASSIVE:1319(100%) | DETERMINISTIC |
| SlaverRed | 1284 | ATTACK:1252(97%), PASSIVE:32(2%) | DETERMINISTIC |
| Lagavulin | 1258 | PASSIVE:1215(96%), DEBUFF:43(3%) | DETERMINISTIC |
| Shelled Parasite | 1253 | ATTACK:632(50%), ATTACK_BUFF:565(45%), PASSIVE:56(4%) | RANDOMIZED |
| Darkling | 1174 | PASSIVE:644(54%), ATTACK:530(45%) | RANDOMIZED |
| SnakePlant | 969 | ATTACK:646(66%), DEBUFF:271(27%), PASSIVE:52(5%) | RANDOMIZED |
| SlimeBoss | 921 | DEBUFF:910(98%), PASSIVE:11(1%) | DETERMINISTIC |
| Centurion | 910 | ATTACK:566(62%), PASSIVE:344(37%) | RANDOMIZED |
| Healer | 892 | ATTACK_DEBUFF:545(61%), BUFF:330(36%), PASSIVE:17(1%) | RANDOMIZED |
| TheGuardian | 889 | PASSIVE:810(91%), DEFEND_BUFF:73(8%), BUFF:6(0%) | MOSTLY-DET |
| Hexaghost | 821 | PASSIVE:821(100%) | DETERMINISTIC |
| GremlinWarrior | 766 | ATTACK:756(98%), PASSIVE:10(1%) | DETERMINISTIC |
| Mugger | 710 | ATTACK:676(95%), PASSIVE:34(4%) | DETERMINISTIC |
| SlaverBoss | 667 | ATTACK_DEBUFF:635(95%), PASSIVE:32(4%) | DETERMINISTIC |
| Snecko | 645 | DEBUFF:635(98%), PASSIVE:10(1%) | DETERMINISTIC |
| GremlinFat | 625 | ATTACK_DEBUFF:615(98%), PASSIVE:10(1%) | DETERMINISTIC |
| GremlinLeader | 604 | BUFF:354(58%), ATTACK:232(38%), PASSIVE:18(2%) | RANDOMIZED |
| GremlinThief | 599 | ATTACK:593(98%), PASSIVE:6(1%) | DETERMINISTIC |
| Orb Walker | 531 | ATTACK_DEBUFF:251(47%), ATTACK:215(40%), PASSIVE:65(12%) | RANDOMIZED |
| BookOfStabbing | 522 | ATTACK:522(100%) | DETERMINISTIC |
| Spiker | 511 | ATTACK:234(45%), BUFF:226(44%), PASSIVE:51(9%) | RANDOMIZED |
| Exploder | 479 | ATTACK:436(91%), PASSIVE:43(8%) | MOSTLY-DET |
| Repulsor | 477 | DEBUFF:351(73%), ATTACK:83(17%), PASSIVE:43(9%) | RANDOMIZED |
| AcidSlime_L | 474 | ATTACK:181(38%), DEBUFF:140(29%), ATTACK_DEBUFF:134(28%), PASSIVE:19(4%) | RANDOMIZED |
| BronzeAutomaton | 460 | PASSIVE:460(100%) | DETERMINISTIC |
| SpikeSlime_L | 442 | DEBUFF:296(66%), ATTACK_DEBUFF:122(27%), PASSIVE:24(5%) | RANDOMIZED |
| TheCollector | 405 | PASSIVE:405(100%) | DETERMINISTIC |
| Champ | 380 | ATTACK:210(55%), BUFF:84(22%), ATTACK_DEBUFF:82(21%), PASSIVE:4(1%) | RANDOMIZED |
| GremlinTsundere | 362 | PASSIVE:362(100%) | DETERMINISTIC |
| GremlinWizard | 296 | PASSIVE:296(100%) | DETERMINISTIC |
| Transient | 177 | ATTACK:111(62%), PASSIVE:66(37%) | RANDOMIZED |
| Serpent | 160 | DEBUFF:99(61%), ATTACK:55(34%), PASSIVE:6(3%) | RANDOMIZED |
| Deca | 135 | ATTACK_DEBUFF:135(100%) | DETERMINISTIC |
| Donu | 135 | BUFF:135(100%) | DETERMINISTIC |
| Dagger | 128 | ATTACK_DEBUFF:128(100%) | DETERMINISTIC |
| BanditLeader | 127 | PASSIVE:127(100%) | DETERMINISTIC |
| BanditBear | 127 | DEBUFF:120(94%), PASSIVE:7(5%) | MOSTLY-DET |
| Maw | 115 | DEBUFF:105(91%), PASSIVE:10(8%) | MOSTLY-DET |
| WrithingMass | 112 | ATTACK:61(54%), ATTACK_DEBUFF:27(24%), PASSIVE:18(16%), DEBUFF:6(5%) | RANDOMIZED |
| BanditChild | 108 | ATTACK:102(94%), PASSIVE:6(5%) | MOSTLY-DET |
| GiantHead | 85 | DEBUFF:69(81%), ATTACK:16(18%) | RANDOMIZED |
| Reptomancer | 84 | PASSIVE:84(100%) | DETERMINISTIC |
| Nemesis | 71 | ATTACK:38(53%), DEBUFF:18(25%), PASSIVE:15(21%) | RANDOMIZED |
| AwakenedOne | 70 | ATTACK:55(78%), PASSIVE:15(21%) | RANDOMIZED |
| TimeEater | 65 | ATTACK_DEBUFF:27(41%), DEBUFF:17(26%), ATTACK:13(20%), PASSIVE:8(12%) | RANDOMIZED |
