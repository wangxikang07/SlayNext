"""Verify active code constants match Rust, Java, and active documentation headers."""
from __future__ import annotations

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_onnx_contract import UNIFIED_PUBLIC_INPUT_SPECS  # noqa: E402
from slay_next.engine_version import SIM_VERSION  # noqa: E402
from slay_next.models.unified_net import UnifiedConfig  # noqa: E402
from slay_next.training.unified_ppo import UNIFIED_WIRE_BYTES  # noqa: E402


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _extract_section(text: str, start_marker: str, end_marker: str | None = None) -> str:
    start = text.index(start_marker)
    if end_marker is None:
        return text[start:]
    end = text.index(end_marker, start + len(start_marker))
    return text[start:end]


def test_rust_and_java_constants_match_python_truth() -> None:
    vocab_size = int(UnifiedConfig().vocab_size)
    lib_rs = _read("slay_next/rust_engine/src/lib.rs")
    preview_rs = _read("slay_next/rust_engine/src/preview.rs")
    java_enc = _read("mod/src/main/java/com/stsai/UnifiedEncoder.java")

    m_sim = re.search(r'pub const SIM_VERSION:\s*&str\s*=\s*"([^"]+)"', lib_rs)
    assert m_sim and m_sim.group(1) == SIM_VERSION

    m_wire_rs = re.search(r"pub const UNIFIED_WIRE_BYTES:\s*usize\s*=\s*(\d+);", preview_rs)
    assert m_wire_rs and int(m_wire_rs.group(1)) == UNIFIED_WIRE_BYTES

    m_vocab_rs = re.search(r"pub const UNIFIED_VOCAB_SIZE:\s*usize\s*=\s*(\d+);", preview_rs)
    assert m_vocab_rs and int(m_vocab_rs.group(1)) == vocab_size

    m_wire_java = re.search(r"public static final int UNIFIED_WIRE_BYTES\s*=\s*(\d+);", java_enc)
    assert m_wire_java and int(m_wire_java.group(1)) == UNIFIED_WIRE_BYTES

    m_vocab_java = re.search(r"public static final int UNIFIED_VOCAB_SIZE\s*=\s*(\d+);", java_enc)
    assert m_vocab_java and int(m_vocab_java.group(1)) == vocab_size


def test_active_doc_headers_match_code_constants() -> None:
    vocab_size = int(UnifiedConfig().vocab_size)
    n_onnx = len(UNIFIED_PUBLIC_INPUT_SPECS)
    wire_str = str(UNIFIED_WIRE_BYTES)
    wire_comma = f"{UNIFIED_WIRE_BYTES:,}"

    # 1. AGENTS.md (§1 & §2.4-2.5)
    agents = _read("AGENTS.md")
    agents_s1 = _extract_section(agents, "## 1. 项目定位与三端铁律", "## 2. 用户立法与核心工程纪律")
    assert f'SIM_VERSION = "{SIM_VERSION}"' in agents_s1
    assert f"UNIFIED_WIRE_BYTES = {wire_str}" in agents_s1
    assert f"VOCAB_SIZE = {vocab_size}" in agents_s1
    assert f"严格 {n_onnx} 公开输入" in agents_s1

    agents_s2 = _extract_section(agents, "## 2. 用户立法与核心工程纪律", "## 3. 关键踩坑与避险手册")
    assert f"当前纪元：`{SIM_VERSION}`" in agents_s2
    assert f"{n_onnx} 个公开输入" in agents_s2

    # 2. GEMINI.md (§1 & §2.4-2.5)
    gemini = _read("GEMINI.md")
    gemini_s1 = _extract_section(gemini, "## 1. 项目定位与三端铁律", "## 2. 用户立法与核心工程纪律")
    assert f'SIM_VERSION = "{SIM_VERSION}"' in gemini_s1
    assert f"UNIFIED_WIRE_BYTES = {wire_str}" in gemini_s1
    assert f"VOCAB_SIZE = {vocab_size}" in gemini_s1
    assert f"严格 {n_onnx} 公开输入" in gemini_s1

    gemini_s2 = _extract_section(gemini, "## 2. 用户立法与核心工程纪律", "## 3. 关键踩坑与避险手册")
    assert f"当前纪元：`{SIM_VERSION}`" in gemini_s2
    assert f"校验 {n_onnx} 公开输入" in gemini_s2

    # 3. docs/STATE.md (active §1-§2 block, avoiding historical sections)
    state = _read("docs/STATE.md")
    state_top = _extract_section(state, "## 1. 纪元与引擎状态", "## 3.")
    assert f"**当前纪元 (SIM_VERSION)**：`{SIM_VERSION}`" in state_top
    assert wire_comma in state_top or wire_str in state_top
    assert f"VOCAB_SIZE={vocab_size}" in state_top
    assert f"{n_onnx} 个公开输入" in state_top

    # 4. docs/HANDOFF.md (§0 snapshot + §3.1 deploy instructions)
    handoff = _read("docs/HANDOFF.md")
    handoff_s0 = _extract_section(handoff, "## 0. 三十秒现状快照", "## 1. 当前基准坐标系")
    assert f'SIM_VERSION = "{SIM_VERSION}"' in handoff_s0
    assert f"UNIFIED_WIRE_BYTES = {wire_str}" in handoff_s0
    assert f"VOCAB_SIZE = {vocab_size}" in handoff_s0
    assert f"{n_onnx} 公开" in handoff_s0

    handoff_s3 = _extract_section(handoff, "### 3.1 Windows & WSL2 常用命令", "### 3.2 权威文档指针")
    assert f"严格 {n_onnx} 公开输入" in handoff_s3
