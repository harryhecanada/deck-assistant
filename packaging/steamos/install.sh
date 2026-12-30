#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PREFIX="${PREFIX:-/usr}"
SYSCONFDIR="${SYSCONFDIR:-/etc}"

if [[ "${EUID}" -ne 0 ]]; then
    echo "Run as root (e.g. sudo $0)" >&2
    exit 1
fi

install -Dm644 \
    "${SCRIPT_DIR}/wayland-sessions/deck-assistant-session.desktop" \
    "${PREFIX}/share/wayland-sessions/deck-assistant-session.desktop"

install -Dm755 \
    "${SCRIPT_DIR}/bin/start-deck-assistant-session" \
    "${PREFIX}/bin/start-deck-assistant-session"

install -Dm644 \
    "${SCRIPT_DIR}/systemd/user/deck-assistant-session.target" \
    "${PREFIX}/lib/systemd/user/deck-assistant-session.target"

install -Dm644 \
    "${SCRIPT_DIR}/systemd/user/deck-assistant-session.service" \
    "${PREFIX}/lib/systemd/user/deck-assistant-session.service"

install -Dm644 \
    "${SCRIPT_DIR}/systemd/user/deck-assistant-voice.service" \
    "${PREFIX}/lib/systemd/user/deck-assistant-voice.service"

install -Dm644 \
    "${SCRIPT_DIR}/applications/deck-assistant-mode.desktop" \
    "${PREFIX}/share/applications/deck-assistant-mode.desktop"

if [[ ! -f "${SYSCONFDIR}/deck-assistant/config.toml" ]]; then
    install -Dm644 \
        "${REPO_ROOT}/config/default.toml" \
        "${SYSCONFDIR}/deck-assistant/config.toml"
fi

if [[ -x "${REPO_ROOT}/target/release/deck-assistantd" ]]; then
    install -Dm755 "${REPO_ROOT}/target/release/deck-assistantd" "${PREFIX}/bin/deck-assistantd"
fi
if [[ -x "${REPO_ROOT}/target/release/deck-assistant" ]]; then
    install -Dm755 "${REPO_ROOT}/target/release/deck-assistant" "${PREFIX}/bin/deck-assistant"
fi

echo "Installed deck-assistant session units and desktop entries."
