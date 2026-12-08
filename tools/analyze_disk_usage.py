import os
import json
from pathlib import Path

ROOT = Path("c:/made_in_AI/slay")

def get_dir_size(path: Path):
    total = 0
    file_count = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                    file_count += 1
                except Exception:
                    pass
    except Exception:
        pass
    return total, file_count

def format_size(bytes_val):
    if bytes_val >= 1024**3:
        return f"{bytes_val / (1024**3):.2f} GB"
    elif bytes_val >= 1024**2:
        return f"{bytes_val / (1024**2):.2f} MB"
    elif bytes_val >= 1024:
        return f"{bytes_val / 1024:.2f} KB"
    return f"{bytes_val} B"

def main():
    print("=" * 80)
    print("SLAYNEXT DISK SPACE AUDIT")
    print("=" * 80)

    # 1. Top-level directory summary
    top_dirs = []
    top_files_size = 0
    for item in ROOT.iterdir():
        if item.is_dir():
            sz, count = get_dir_size(item)
            top_dirs.append((item.name, sz, count))
        else:
            top_files_size += item.stat().st_size

    top_dirs.sort(key=lambda x: x[1], reverse=True)
    print("\n--- 1. Top Level Directories ---")
    for name, sz, count in top_dirs:
        print(f"  {name:<20} {format_size(sz):>12}  ({count:>6} files)")
    print(f"  [Root loose files]   {format_size(top_files_size):>12}")

    # 2. Rust Engine target
    rust_target = ROOT / "slay_next" / "rust_engine" / "target"
    if rust_target.exists():
        t_sz, t_cnt = get_dir_size(rust_target)
        print("\n--- 2. Rust Engine target/ Directory ---")
        print(f"  slay_next/rust_engine/target: {format_size(t_sz)} ({t_cnt} files)")
        for sub in rust_target.iterdir():
            if sub.is_dir():
                s_sz, s_cnt = get_dir_size(sub)
                print(f"    - {sub.name:<18} {format_size(s_sz):>10} ({s_cnt} files)")

    # 3. Checkpoints
    ckpts_dir = ROOT / "checkpoints"
    if ckpts_dir.exists():
        print("\n--- 3. Checkpoints Directory Breakdown ---")
        ckpt_subdirs = []
        for sub in ckpts_dir.iterdir():
            if sub.is_dir():
                sz, cnt = get_dir_size(sub)
                ckpt_subdirs.append((sub.name, sz, cnt))
        ckpt_subdirs.sort(key=lambda x: x[1], reverse=True)
        for name, sz, cnt in ckpt_subdirs:
            print(f"    - {name:<35} {format_size(sz):>10} ({cnt} files)")

    # 4. Mod Directory
    mod_dir = ROOT / "mod"
    if mod_dir.exists():
        print("\n--- 4. Mod Directory Breakdown ---")
        for sub in mod_dir.iterdir():
            if sub.is_dir():
                sz, cnt = get_dir_size(sub)
                print(f"    - mod/{sub.name:<20} {format_size(sz):>10} ({cnt} files)")

    # 5. Scratch Directory Categorization
    scratch_dir = ROOT / "scratch"
    if scratch_dir.exists():
        print("\n--- 5. Scratch Directory Analysis ---")
        scratch_subs = []
        for sub in scratch_dir.iterdir():
            if sub.is_dir():
                sz, cnt = get_dir_size(sub)
                scratch_subs.append((sub.name, sz, cnt))
        scratch_subs.sort(key=lambda x: x[1], reverse=True)

        # Categorize
        smoke_subs = []
        perf_sweep_subs = []
        ab_subs = []
        other_subs = []

        for name, sz, cnt in scratch_subs:
            lower = name.lower()
            if "smoke" in lower or lower.startswith("sm_") or lower.startswith("sm2_") or lower.startswith("probe"):
                smoke_subs.append((name, sz, cnt))
            elif "perf" in lower or "sweep" in lower or "prof" in lower or "speed" in lower or "cal_probe" in lower:
                perf_sweep_subs.append((name, sz, cnt))
            elif "ab_" in lower or "psab" in lower or "mbab" in lower:
                ab_subs.append((name, sz, cnt))
            else:
                other_subs.append((name, sz, cnt))

        print(f"  Total subdirs in scratch: {len(scratch_subs)}")
        print(f"  Category A: Smoke & Probe tests (Count: {len(smoke_subs)}, Total: {format_size(sum(x[1] for x in smoke_subs))})")
        print(f"  Category B: Perf, Sweep & Profile benchmarks (Count: {len(perf_sweep_subs)}, Total: {format_size(sum(x[1] for x in perf_sweep_subs))})")
        print(f"  Category C: A/B comparison arms (Count: {len(ab_subs)}, Total: {format_size(sum(x[1] for x in ab_subs))})")
        print(f"  Category D: Other experiment dirs (Count: {len(other_subs)}, Total: {format_size(sum(x[1] for x in other_subs))})")

        print("\n  Top 15 largest in scratch:")
        for name, sz, cnt in scratch_subs[:15]:
            print(f"    {name:<30} {format_size(sz):>10} ({cnt} files)")

    # 6. Check MANIFEST.json references
    manifest_path = ROOT / "data" / "MANIFEST.json"
    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            print("\n--- 6. Data & Checkpoint Manifest Insights ---")
            active_paths = [entry.get("path") for entry in manifest_data.get("files", []) if isinstance(entry, dict)]
            print(f"  Total manifest-tracked files: {len(active_paths)}")
        except Exception as e:
            print(f"  Error reading manifest: {e}")

if __name__ == "__main__":
    main()
