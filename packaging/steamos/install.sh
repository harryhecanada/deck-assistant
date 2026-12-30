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

for unit in \
    deck-assistant-session.target \
    deck-assistant-session.service \
    deck-assistant-voice.service \
    deck-mic-pipeline.service; do
    install -Dm644 \
        "${SCRIPT_DIR}/systemd/user/${unit}" \
        "${PREFIX}/lib/systemd/user/${unit}"
done

install -Dm644 \
    "${SCRIPT_DIR}/applications/deck-assistant-mode.desktop" \
    "${PREFIX}/share/applications/deck-assistant-mode.desktop"

if [[ ! -f "${SYSCONFDIR}/deck-assistant/config.toml" ]]; then
    install -Dm644 \
        "${REPO_ROOT}/config/default.toml" \
        "${SYSCONFDIR}/deck-assistant/config.toml"
fi

install -d -m755 "${PREFIX}/share/deck-assistant/ui"
UI_SOURCE_DIR="${UI_DIR:-${REPO_ROOT}/../deck-assistant-ui/public}"
if [[ -f "${UI_SOURCE_DIR}/index.html" ]]; then
    cp -a "${UI_SOURCE_DIR}/." "${PREFIX}/share/deck-assistant/ui/"
fi

for bin in deck-assistantd deck-assistant deck-mic; do
    if [[ -x "${REPO_ROOT}/target/release/${bin}" ]]; then
        install -Dm755 "${REPO_ROOT}/target/release/${bin}" "${PREFIX}/bin/${bin}"
    elif [[ -n "${SUDO_USER:-}" && -x "/home/${SUDO_USER}/.local/bin/${bin}" ]]; then
        install -Dm755 "/home/${SUDO_USER}/.local/bin/${bin}" "${PREFIX}/bin/${bin}"
    fi
done

echo "Installed deck-assistant session units, binaries, and desktop entries."
