import os
from pathlib import Path

ROOT = Path(".")
scratch_dir = ROOT / "scratch"
scratch_subdirs = {p.name for p in scratch_dir.iterdir() if p.is_dir()}

IGNORE_DIRS = {"scratch", ".venv", ".git", "_sts_instances", "decompiled", "target", "__pycache__", ".idea", ".vscode"}
TARGET_EXTS = {".py", ".ps1", ".sh", ".bat", ".md", ".json"}

files_to_scan = []
for root, dirs, files in os.walk(ROOT):
    dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
    for f in files:
        if any(f.endswith(ext) for ext in TARGET_EXTS):
            files_to_scan.append(Path(root) / f)

print(f"Scanned files count: {len(files_to_scan)}")

code_hits = {name: set() for name in scratch_subdirs}
for p in files_to_scan:
    try:
        content = p.read_text(encoding="utf-8", errors="ignore")
        for name in scratch_subdirs:
            if (f"scratch/{name}" in content or 
                f"scratch\\{name}" in content or 
                f'scratch", "{name}' in content or
                f"ladder_{name}" in content):
                code_hits[name].add(str(p))
    except Exception:
        pass

referenced = {k: v for k, v in code_hits.items() if len(v) > 0}
unreferenced = {k for k, v in code_hits.items() if len(v) == 0}

print(f"Total scratch subdirs: {len(scratch_subdirs)}")
print(f"Referenced by scripts/docs: {len(referenced)}")

total_unref_size = 0
for name in unreferenced:
    sub = scratch_dir / name
    sz = sum(f.stat().st_size for f in sub.rglob("*") if f.is_file())
    total_unref_size += sz

print(f"Unreferenced subdirs: {len(unreferenced)} subdirs, Total size: {total_unref_size / (1024**3):.2f} GB")

print("\nReferenced details:")
for k in sorted(referenced.keys()):
    sub = scratch_dir / k
    sz = sum(f.stat().st_size for f in sub.rglob("*") if f.is_file())
    print(f"  [REF] {k:<25} ({sz / (1024**2):.1f} MB) -> {len(referenced[k])} files")
