#!/usr/bin/env bash
# Idempotent WSL2 Ubuntu 24.04 provisioning script for SlayNext Linux + Triton training.
# Modes:
#   --apt-only   : Run as root (wsl -u root) to install 5 base system packages via Tsinghua mirror.
#   --user-only  : Run as normal user to install rustup + ~/.venvs/slay (PyTorch CUDA + Triton).
#   --skip-build : Skip Rust engine build at end of full run.
set -euo pipefail

MODE="all"
SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --apt-only) MODE="apt" ;;
        --user-only) MODE="user" ;;
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

WIN_REPO="${WIN_REPO:-/mnt/c/made_in_AI/slay}"
WSL_REPO="${WSL_REPO:-$HOME/slay}"
VENV_DIR="${VENV_DIR:-$HOME/.venvs/slay}"

sanitize_proxy() {
    if [ -n "${http_proxy:-}${https_proxy:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}" ]; then
        if ! curl -fsS --max-time 5 https://pypi.org/simple/ >/dev/null 2>&1; then
            echo "[WSL-SETUP] Unreachable proxy detected; clearing proxy env and using direct mirrors."
            unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
        fi
    fi
}

run_apt() {
    export DEBIAN_FRONTEND=noninteractive
    sanitize_proxy
    if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then
        sed -i \
            -e 's|http://archive.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' \
            -e 's|http://security.ubuntu.com/ubuntu|https://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' \
            /etc/apt/sources.list.d/ubuntu.sources
    fi
    apt-get update
    apt-get install -y --no-install-recommends \
        build-essential python3-venv python3-dev git curl ca-certificates
    gcc --version | head -n 1
    python3 --version
    echo "[WSL-SETUP] APT_OK"
}

install_rustup_fast() {
    export PATH="$HOME/.cargo/bin:$PATH"
    if command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1; then
        echo "[WSL-SETUP] Rust already installed: $(rustc --version)"
        return 0
    fi
    # Probe fast Chinese mirrors first (USTC -> TUNA -> rsproxy -> official)
    local MIRROR_DIST=""
    local MIRROR_ROOT=""
    local INIT_URL=""
    if curl -fsSI --max-time 6 https://mirrors.ustc.edu.cn/rust-static/rustup/dist/x86_64-unknown-linux-gnu/rustup-init >/dev/null 2>&1; then
        MIRROR_DIST="https://mirrors.ustc.edu.cn/rust-static"
        MIRROR_ROOT="https://mirrors.ustc.edu.cn/rust-static/rustup"
        INIT_URL="https://mirrors.ustc.edu.cn/rust-static/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"
    elif curl -fsSI --max-time 6 https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup/dist/x86_64-unknown-linux-gnu/rustup-init >/dev/null 2>&1; then
        MIRROR_DIST="https://mirrors.tuna.tsinghua.edu.cn/rustup"
        MIRROR_ROOT="https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup"
        INIT_URL="https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"
    else
        MIRROR_DIST="https://rsproxy.cn"
        MIRROR_ROOT="https://rsproxy.cn/rustup"
        INIT_URL="https://rsproxy.cn/rustup/dist/x86_64-unknown-linux-gnu/rustup-init"
    fi
    echo "[WSL-SETUP] Downloading rustup-init from $INIT_URL ..."
    export RUSTUP_DIST_SERVER="$MIRROR_DIST"
    export RUSTUP_UPDATE_ROOT="$MIRROR_ROOT"
    curl -fL --retry 3 --connect-timeout 15 -o /tmp/rustup-init "$INIT_URL"
    chmod +x /tmp/rustup-init
    /tmp/rustup-init -y --default-toolchain stable --profile minimal --no-modify-path
    rm -f /tmp/rustup-init
    export PATH="$HOME/.cargo/bin:$PATH"
}

configure_cargo_mirror() {
    mkdir -p "$HOME/.cargo"
    if curl -fsSI --max-time 5 https://mirrors.ustc.edu.cn/crates.io-index/config.json >/dev/null 2>&1; then
        cat > "$HOME/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = "ustc"

[source.ustc]
registry = "sparse+https://mirrors.ustc.edu.cn/crates.io-index/"
EOF
    elif curl -fsSI --max-time 5 https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/config.json >/dev/null 2>&1; then
        cat > "$HOME/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = "tuna"

[source.tuna]
registry = "sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/"
EOF
    else
        cat > "$HOME/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = "rsproxy-sparse"

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"
EOF
    fi
}

run_user() {
    sanitize_proxy
    install_rustup_fast
    configure_cargo_mirror
    echo "[WSL-SETUP] $(rustc --version) | $(cargo --version)"

    if [ ! -x "$VENV_DIR/bin/python" ]; then
        echo "[WSL-SETUP] Creating virtualenv at $VENV_DIR..."
        python3 -m venv "$VENV_DIR"
    fi
    PIP="$VENV_DIR/bin/pip"
    PY="$VENV_DIR/bin/python"
    "$PIP" config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
    "$PIP" install -q --upgrade pip wheel setuptools

    if ! "$PY" -c "import torch, triton; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        echo "[WSL-SETUP] Installing PyTorch CUDA + Triton..."
        "$PIP" install --progress-bar off torch --index-url https://download.pytorch.org/whl/cu124
    fi
    "$PIP" install -q numpy onnx onnxruntime pytest

    "$PY" -c "import torch, triton; print('[WSL-VERIFY] torch=' + torch.__version__ + ' triton=' + triton.__version__ + ' cuda=' + str(torch.cuda.is_available()) + ' gpu=' + str(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)); assert torch.cuda.is_available()"

    if [ "$SKIP_BUILD" = "0" ] && [ -d "$WSL_REPO/slay_next/rust_engine" ]; then
        echo "[WSL-SETUP] Building Linux sts_rust_engine.so in $WSL_REPO..."
        cd "$WSL_REPO"
        "$PY" scripts/build_engine.py
    fi
    echo "[WSL-SETUP] USER_OK"
}

if [ "$MODE" = "apt" ]; then
    run_apt
elif [ "$MODE" = "user" ]; then
    run_user
else
    run_apt
    run_user
fi
