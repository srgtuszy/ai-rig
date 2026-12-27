#!/usr/bin/env bash
set -euo pipefail

# Installs persistent AI-Rig OS tuning (GRUB TTM 54 GiB, sysctl, limits, systemd service).
# Safe to run repeatedly; backs up /etc/default/grub once to /etc/default/grub.ai-rig.bak.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${EUID}" -ne 0 ]]; then
    echo "ERROR: Run with sudo: sudo $0" >&2
    exit 1
fi

echo "=== 1. Updating GRUB for TTM 54 GiB pinned buffer limit ==="
if [[ ! -f /etc/default/grub.ai-rig.bak ]]; then
    cp -a /etc/default/grub /etc/default/grub.ai-rig.bak
    echo "Backed up /etc/default/grub -> /etc/default/grub.ai-rig.bak"
fi

python3 - <<'PY'
from pathlib import Path
import re

grub_path = Path("/etc/default/grub")
text = grub_path.read_text(encoding="utf-8")

def update_cmdline(m: re.Match[str]) -> str:
    tokens = m.group(1).split()
    tokens = [
        t for t in tokens
        if not t.startswith("amdgpu.gttsize=")
        and not t.startswith("ttm.pages_limit=")
        and not t.startswith("ttm.page_pool_size=")
        and not t.startswith("pcie_aspm.policy=")
        and not t.startswith("nvme_core.default_ps_max_latency_us=")
    ]
    tokens.extend([
        "ttm.pages_limit=14155776",
        "ttm.page_pool_size=14155776",
        "pcie_aspm.policy=performance",
        "nvme_core.default_ps_max_latency_us=2000",
    ])
    return f'GRUB_CMDLINE_LINUX_DEFAULT="{" ".join(tokens)}"'

new_text, count = re.subn(r'^GRUB_CMDLINE_LINUX_DEFAULT="(.*)"$', update_cmdline, text, flags=re.MULTILINE)
if count != 1:
    raise RuntimeError("Could not uniquely match GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub")

grub_path.write_text(new_text, encoding="utf-8")
print("Updated GRUB_CMDLINE_LINUX_DEFAULT successfully.")
PY

update-grub

echo "=== 2. Installing sysctl, limits, and systemd service ==="
install -m 0644 "${SCRIPT_DIR}/99-ai-rig.sysctl.conf" /etc/sysctl.d/99-ai-rig.sysctl.conf
install -m 0644 "${SCRIPT_DIR}/99-ai-rig.limits.conf" /etc/security/limits.d/99-ai-rig.limits.conf
install -m 0755 "${SCRIPT_DIR}/rig-tune.sh" /usr/local/sbin/ai-rig-tune
install -m 0644 "${SCRIPT_DIR}/ai-rig-tune.service" /etc/systemd/system/ai-rig-tune.service

sysctl --system >/dev/null
systemctl daemon-reload
systemctl enable ai-rig-tune.service

echo "=== 3. Applying runtime tuning now ==="
/usr/local/sbin/ai-rig-tune --apply

echo "=== 4. Optional swap flush if swap used > 0 ==="
if swapon --show --noheadings | grep -q .; then
    swapoff -a && swapon -a || echo "WARN: could not flush swap cleanly (insufficient free RAM?)"
fi

echo "=== 5. Verification audit ==="
/usr/local/sbin/ai-rig-tune --check || true

CURR_TTM="$(cat /sys/module/ttm/parameters/pages_limit 2>/dev/null || echo 0)"
if [[ "$CURR_TTM" =~ ^[0-9]+$ ]] && (( CURR_TTM < 13000000 )); then
    echo ""
    echo "NOTE: /sys/module/ttm/parameters/pages_limit is still ${CURR_TTM}."
    echo "      Reboot when convenient so the new 54 GiB TTM kernel parameter takes effect."
fi
