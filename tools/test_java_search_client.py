import subprocess

java_code = """package com.stsai;

public class TestSearchClientLive {
    public static void main(String[] args) throws Exception {
        System.out.println("Testing SearchClient against live search server on port 18080...");
        String snap = "{\\"seed\\":42,\\"floor\\":16,\\"ascension_level\\":0,\\"encounter_name\\":\\"Hexaghost\\"," +
            "\\"relics\\":[{\\"id\\":\\"Burning Blood\\",\\"counter\\":-1}]," +
            "\\"potions\\":[]," +
            "\\"combat_state\\":{" +
            "\\"turn\\":2,\\"energy_per_turn\\":3,\\"cards_discarded_this_turn\\":0,\\"times_damaged\\":0," +
            "\\"player\\":{\\"current_hp\\":80,\\"max_hp\\":80,\\"block\\":0,\\"energy\\":3,\\"powers\\":[]}," +
            "\\"hand\\":[{\\"id\\":\\"Defend_R\\",\\"cost\\":1,\\"upgrades\\":0,\\"misc\\":0}," +
                        "{\\"id\\":\\"Defend_R\\",\\"cost\\":1,\\"upgrades\\":0,\\"misc\\":0}," +
                        "{\\"id\\":\\"Strike_R\\",\\"cost\\":1,\\"upgrades\\":0,\\"misc\\":0}]," +
            "\\"draw_pile\\":[],\\"discard_pile\\":[],\\"exhaust_pile\\":[]," +
            "\\"monsters\\":[{\\"id\\":\\"Hexaghost\\",\\"current_hp\\":250,\\"max_hp\\":250,\\"block\\":0,\\"move_id\\":1,\\"last_move_id\\":5,\\"misc_info\\":7,\\"powers\\":[]}]" +
            "}}";

        SearchClient.Result res = SearchClient.query(snap, 200, 2500);
        System.out.println("Result Hexaghost: ok=" + res.ok + " actionId=" + res.actionId + " cmd=" + res.command + " latency=" + res.latencyMs + " ms error=" + res.error);
        if (!res.ok) {
            throw new RuntimeException("SearchClient query failed: " + res.error);
        }

        // Test Act 1 Hallway combat (Jaw Worm)
        String snapHallway = "{\\"seed\\":42,\\"floor\\":1,\\"ascension_level\\":0,\\"encounter_name\\":\\"Jaw Worm\\"," +
            "\\"relics\\":[{\\"id\\":\\"Burning Blood\\",\\"counter\\":-1}]," +
            "\\"potions\\":[]," +
            "\\"combat_state\\":{" +
            "\\"turn\\":1,\\"energy_per_turn\\":3,\\"cards_discarded_this_turn\\":0,\\"times_damaged\\":0," +
            "\\"player\\":{\\"current_hp\\":80,\\"max_hp\\":80,\\"block\\":0,\\"energy\\":3,\\"powers\\":[]}," +
            "\\"hand\\":[{\\"id\\":\\"Strike_R\\",\\"cost\\":1,\\"upgrades\\":0,\\"misc\\":0}," +
                        "{\\"id\\":\\"Defend_R\\",\\"cost\\":1,\\"upgrades\\":0,\\"misc\\":0}," +
                        "{\\"id\\":\\"Bash\\",\\"cost\\":2,\\"upgrades\\":0,\\"misc\\":0}]," +
            "\\"draw_pile\\":[],\\"discard_pile\\":[],\\"exhaust_pile\\":[]," +
            "\\"monsters\\":[{\\"id\\":\\"Jaw Worm\\",\\"current_hp\\":42,\\"max_hp\\":42,\\"block\\":0,\\"move_id\\":1,\\"last_move_id\\":-1,\\"powers\\":[]}]" +
            "}}";

        SearchClient.Result resHallway = SearchClient.query(snapHallway, 250, 1500);
        System.out.println("Result Hallway (Jaw Worm): ok=" + resHallway.ok + " actionId=" + resHallway.actionId + " cmd=" + resHallway.command + " latency=" + resHallway.latencyMs + " ms error=" + resHallway.error);
        if (!resHallway.ok) {
            throw new RuntimeException("Hallway SearchClient query failed: " + resHallway.error);
        }

        System.out.println("LIVE SEARCH CLIENT TEST (BOSS + ACT 1 HALLWAY) PASSED!");
    }
}
"""

with open("mod/build/smoke/TestSearchClientLive.java", "w", encoding="utf-8") as f:
    f.write(java_code)

r1 = subprocess.run(["javac", "--release", "8", "-encoding", "UTF-8", "-proc:none", "-cp", "mod/dist/stsai-mod.jar", "-d", "mod/build/smoke", "mod/build/smoke/TestSearchClientLive.java"], capture_output=True, text=True)
if r1.returncode != 0:
    print("Compilation failed:", r1.stderr)
    exit(1)

jre_bin = r"D:\SteamLibrary\steamapps\common\SlayTheSpire\jre\bin\java.exe"
r2 = subprocess.run([jre_bin, "-cp", "mod/dist/stsai-mod.jar;mod/build/smoke", "com.stsai.TestSearchClientLive"], capture_output=True, text=True)
print("Return code:", r2.returncode)
print(r2.stdout)
if r2.stderr:
    print("Stderr:", r2.stderr)
if r2.returncode != 0:
    exit(1)
