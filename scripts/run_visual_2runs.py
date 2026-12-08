"""
SlayNext 3.0 - Visual Real-Game Runner (2 Runs)

Runs exactly 2 games sequentially in a visible 1280x720 windowed game client.
Allows the user to observe:
1. Neow blessing & autonomous path planning
2. Fast-paced combat & Boss MCTS deep search (port 18080)
3. Campfire Rest vs. Smith autonomous decision making (macro-smith-emergence1)
4. Post-run metrics and card upgrade analysis
"""

import os
import sys
import time
import json
import glob
import socket
import subprocess

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST_DIR = r"C:\made_in_AI\slay\_sts_instances\p1"
GAME_DIR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire"
MOD_THE_SPIRE = r"D:\SteamLibrary\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar"
JAVA_EXE = os.path.join(GAME_DIR, "jre", "bin", "java.exe")
SEARCH_PORT = 18080


def check_search_server():
    """Verify MCTS search server is active on port 18080."""
    try:
        s = socket.socket()
        s.settimeout(1.5)
        s.connect(("127.0.0.1", SEARCH_PORT))
        s.close()
        return True
    except Exception:
        return False


def ensure_search_server():
    if not check_search_server():
        print("[VISUAL RUN] MCTS Search Server is NOT active on port 18080. Starting it now...", flush=True)
        py_exe = sys.executable
        server_script = os.path.join(ROOT, "scripts", "search_server.py")
        subprocess.Popen([py_exe, server_script, "--port", str(SEARCH_PORT)],
                         cwd=ROOT,
                         creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0)
        for _ in range(10):
            time.sleep(0.5)
            if check_search_server():
                print("[VISUAL RUN] MCTS Search Server connected successfully!", flush=True)
                return
        print("[VISUAL RUN] Warning: Search server did not respond in time.", flush=True)
    else:
        print("[VISUAL RUN] MCTS Search Server is active and ready on port 18080.", flush=True)


def clean_autosaves():
    """Quarantine any leftover autosaves so each run starts fresh at Floor 1."""
    saves_dir = os.path.join(INST_DIR, "saves")
    quarantine = os.path.join(INST_DIR, "autosave_quarantine")
    os.makedirs(quarantine, exist_ok=True)
    targets = [
        os.path.join(saves_dir, "IRONCLAD.autosave"),
        os.path.join(saves_dir, "IRONCLAD.autosave.backUp"),
        os.path.join(INST_DIR, "STSSaveSlots"),
        os.path.join(INST_DIR, "STSSaveSlots.backUp"),
    ]
    for path in targets:
        if os.path.exists(path):
            try:
                dest = os.path.join(quarantine, f"{os.path.basename(path)}.{int(time.time()*1000)}")
                os.rename(path, dest)
            except Exception as e:
                try:
                    os.remove(path)
                except Exception:
                    pass


def get_existing_runs():
    runs_dir = os.path.join(INST_DIR, "runs", "IRONCLAD")
    if not os.path.isdir(runs_dir):
        return set()
    return set(glob.glob(os.path.join(runs_dir, "*.run")))


def analyze_run_file(run_path):
    try:
        with open(run_path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
    except Exception as e:
        return {"error": str(e)}

    floor = data.get("floor_reached", 0)
    victory = data.get("victory", False)
    score = data.get("score", 0)
    killed_by = data.get("killed_by", "Unknown/None")
    campfires = data.get("campfire_choices", [])
    smiths = sum(1 for c in campfires if c.get("key") == "SMITH")
    rests = sum(1 for c in campfires if c.get("key") == "REST")
    upgraded_cards = [c.get("data") for c in campfires if c.get("key") == "SMITH" and c.get("data")]
    card_choices = data.get("card_choices", [])
    cards_picked = [c.get("picked") for c in card_choices if c.get("picked") and c.get("picked") != "SKIP"]
    relics = data.get("relics", [])
    damage_taken = data.get("damage_taken", [])

    return {
        "floor": floor,
        "victory": victory,
        "score": score,
        "killed_by": killed_by,
        "smiths": smiths,
        "rests": rests,
        "upgraded_cards": upgraded_cards,
        "cards_picked": cards_picked,
        "relics": relics,
        "damage_taken": damage_taken,
        "file": os.path.basename(run_path)
    }


def run_one_game(run_index, total_runs=2):
    print("\n" + "=" * 70, flush=True)
    print(f"       SLAYNEXT 3.0 可视化实机观战对局 [第 {run_index}/{total_runs} 局]", flush=True)
    print("=" * 70, flush=True)
    print("[*] 正在准备对局环境，清理历史存档...", flush=True)
    clean_autosaves()
    seen_runs = get_existing_runs()

    cmd = [
        JAVA_EXE,
        "-Dstsai.search=1",
        "-Dstsai.obsdump=1",
        "-Dstsai.telemetry=1",
        "-jar", MOD_THE_SPIRE,
        "--mods", "basemod,stsai",
        "--skip-launcher"
    ]

    print("[*] 启动 Slay the Spire 客户端 (1280x720 窗口化)...", flush=True)
    print("[*] 提示: 游戏窗口将在屏幕上弹出，AI 将自动进入游戏并开始对局。", flush=True)
    print("[*] 提示: 随时按下 ESC 键或查看牌组可暂停 AI；关闭菜单后 AI 自动继续。", flush=True)
    print("-" * 70, flush=True)

    # Launch with a new console so the user can see real-time Mod logs alongside the window
    flags = subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
    start_time = time.time()
    proc = subprocess.Popen(cmd, cwd=INST_DIR, creationflags=flags)

    print(f"[*] 游戏进程已启动 (PID: {proc.pid})，正在进行实战...", flush=True)

    # Monitor run completion
    proc.wait()
    elapsed = time.time() - start_time
    print(f"\n[*] 游戏进程已退出 (用时: {elapsed:.1f} 秒)。正在收集战报...", flush=True)

    # Find the newly generated run file
    time.sleep(1.0)
    current_runs = get_existing_runs()
    new_runs = list(current_runs - seen_runs)

    if new_runs:
        newest = max(new_runs, key=os.path.getmtime)
        stats = analyze_run_file(newest)
        outcome_str = "通关 (VICTORY!)" if stats['victory'] else f"阵亡 (死于: {stats.get('killed_by', 'Unknown')})"
        print("\n" + "-" * 70, flush=True)
        print(f" [战报] 第 {run_index} 局对局结果结算:", flush=True)
        print(f"   * 通关层数 (Floor):   {stats['floor']} 层", flush=True)
        print(f"   * 终局状态 (Outcome): {outcome_str}", flush=True)
        print(f"   * 得分 (Score):       {stats['score']}", flush=True)
        print(f"   * 营地决策 (Campfire): {stats['smiths']} 次锻造 (SMITH) / {stats['rests']} 次休息 (REST)", flush=True)
        if stats['upgraded_cards']:
            print(f"   * 锻造升级卡牌:       {', '.join(stats['upgraded_cards'])}", flush=True)
        if stats['relics']:
            print(f"   * 获得遗物列表:       {', '.join(stats['relics'][:8])}{'...' if len(stats['relics']) > 8 else ''}", flush=True)
        if stats['cards_picked']:
            print(f"   * 抓取卡牌数量:       共 {len(stats['cards_picked'])} 张 ({', '.join(stats['cards_picked'][:6])}...)", flush=True)
        print("-" * 70, flush=True)
        return stats
    else:
        print("[!] 未检测到新增 .run 文件 (可能玩家中途手动关闭或进程异常退出)。", flush=True)
        return {"floor": 0, "victory": False, "killed_by": "EarlyExit", "smiths": 0, "rests": 0}


def main():
    print("=" * 70, flush=True)
    print("           SLAYNEXT 3.0: 桌面可视化 2 局实机观战", flush=True)
    print("=" * 70, flush=True)
    ensure_search_server()

    results = []
    total_runs = 2

    for r in range(1, total_runs + 1):
        stats = run_one_game(r, total_runs)
        results.append(stats)
        if r < total_runs:
            print(f"\n[*] 第 {r} 局观战结束。将在 5 秒后自动开启第 {r+1} 局...", flush=True)
            for s in range(5, 0, -1):
                print(f"    -> 倒计时 {s} 秒...", end="\r", flush=True)
                time.sleep(1.0)
            print()

    print("\n" + "=" * 70, flush=True)
    print("                     两局观战总结报告", flush=True)
    print("=" * 70, flush=True)
    for i, res in enumerate(results, 1):
        outcome = "VICTORY" if res.get("victory") else f"Floor {res.get('floor')} ({res.get('killed_by')})"
        smith_ratio = (res.get('smiths', 0) / max(1, res.get('smiths', 0) + res.get('rests', 0))) * 100
        print(f"Run #{i}: {outcome} | 营地: {res.get('smiths',0)} 锻造 / {res.get('rests',0)} 休息 (锻造率: {smith_ratio:.1f}%) | 升级: {len(res.get('upgraded_cards', []))} 张")

    avg_f = sum(r.get('floor', 0) for r in results) / len(results)
    tot_s = sum(r.get('smiths', 0) for r in results)
    tot_r = sum(r.get('rests', 0) for r in results)
    print("-" * 70)
    print(f"两局平均层数: {avg_f:.1f} 层 | 累计锻造: {tot_s} 次 | 累计休息: {tot_r} 次")
    print("=" * 70)
    print("[*] 观战完毕！感谢亲眼见证 SlayNext 的成长与突破！\n")


if __name__ == "__main__":
    main()
