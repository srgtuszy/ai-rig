#!/usr/bin/env bash
set -euo pipefail

# AI-Rig host hardware & kernel tuner for Zen 4 / AVX-512 + AMD RDNA4 (gfx1201).
# Modes:
#   --check     Read-only audit of all 11 tuning domains (no root required)
#   --dry-run   Print exact sysfs/sysctl/IRQ changes without modifying system
#   --apply     Apply all runtime tunings (requires root)

MODE="${1:---check}"
IRQ_TARGET_CPU="${AIRIG_GPU_IRQ_CPU:-8}" # SMT sibling of Core 0 (keeps physical cores 1-7 clean)
TTM_MIN_PAGES="${AIRIG_TTM_MIN_PAGES:-13000000}" # ~50 GiB threshold (target: 14155776 = 54 GiB)
GPU_DPM_MODE="${AIRIG_GPU_DPM_MODE:-auto}" # RDNA4 boost: auto (default, unlocks 3.1-3.27 GHz SMU boost & ~10W idle) | high | profile_peak | manual

usage() {
    echo "Usage: $0 [--check | --dry-run | --apply]" >&2
    exit 2
}

case "$MODE" in
    --check|--dry-run|--apply) ;;
    -h|--help) usage ;;
    *) usage ;;
esac

if [[ "$MODE" == "--apply" && "${EUID}" -ne 0 ]]; then
    echo "ERROR: --apply requires root privileges." >&2
    exit 1
fi

PASS_CNT=0
WARN_CNT=0

report_status() {
    local status="$1"
    local name="$2"
    local detail="$3"
    printf "[%-4s] %-32s %s\n" "$status" "$name" "$detail"
    if [[ "$status" == "PASS" ]]; then
        PASS_CNT=$((PASS_CNT + 1))
    else
        WARN_CNT=$((WARN_CNT + 1))
    fi
}

write_sysfs() {
    local path="$1"
    local val="$2"
    if [[ ! -e "$path" ]]; then
        echo "  [skip] missing: $path"
        return 0
    fi
    if [[ "$MODE" == "--dry-run" ]]; then
        local cur
        cur="$(tr '\n' ' ' < "$path" 2>/dev/null || echo 'suspended/busy')"
        echo "  [dry-run] echo '$val' > $path (currently: ${cur})"
    elif [[ "$MODE" == "--apply" ]]; then
        printf '%s' "$val" > "$path"
    fi
}

# Discover discrete AMD GPUs (vendor 0x1002, skipping Raphael iGPU 0x164e and connector subdirs)
discover_discrete_gpus() {
    local card_dir card_name vendor device bdf
    for card_dir in /sys/class/drm/card[0-9]*/device; do
        card_name="$(basename "$(dirname "$card_dir")")"
        [[ "$card_name" =~ ^card[0-9]+$ ]] || continue
        [[ -f "$card_dir/vendor" && -f "$card_dir/device" ]] || continue
        vendor="$(tr -d '[:space:]' < "$card_dir/vendor" 2>/dev/null || true)"
        device="$(tr -d '[:space:]' < "$card_dir/device" 2>/dev/null || true)"
        if [[ "$vendor" == "0x1002" && "$device" != "0x164e" && -n "$device" ]]; then
            bdf="$(awk -F= '/^PCI_SLOT_NAME=/{print $2}' "$card_dir/uevent" 2>/dev/null || basename "$(readlink -f "$card_dir")")"
            echo "${card_dir}|${device}|${bdf}"
        fi
    done
}

# 1. TTM GTT/Pinned Pages Limit
check_ttm() {
    local pages_limit="N/A"
    local gib="0.00"
    if [[ -r /sys/module/ttm/parameters/pages_limit ]]; then
        pages_limit="$(tr -d '[:space:]' < /sys/module/ttm/parameters/pages_limit)"
        gib="$(awk -v p="$pages_limit" 'BEGIN { printf "%.2f", (p * 4096.0) / (1024*1024*1024) }')"
    fi
    if [[ "$pages_limit" =~ ^[0-9]+$ ]] && (( pages_limit >= TTM_MIN_PAGES )); then
        report_status "PASS" "1. TTM pages_limit" "${pages_limit} pages (${gib} GiB)"
    else
        report_status "WARN" "1. TTM pages_limit" "${pages_limit} pages (${gib} GiB) < 50 GiB; run install-root.sh & reboot for 54 GiB"
    fi
}

# 2. CPU Governor, amd-pstate-epp & Global Boost
handle_cpu() {
    local gov epp boost_val all_ok=1 gov_seen="" epp_seen=""
    local boost_file="/sys/devices/system/cpu/cpufreq/boost"
    if [[ "$MODE" == "--check" ]]; then
        for pol in /sys/devices/system/cpu/cpu*/cpufreq; do
            [[ -d "$pol" ]] || continue
            gov="$(cat "$pol/scaling_governor" 2>/dev/null || echo 'N/A')"
            epp="$(cat "$pol/energy_performance_preference" 2>/dev/null || echo 'N/A')"
            gov_seen="$gov"
            epp_seen="$epp"
            if [[ "$gov" != "performance" ]] || ([[ "$epp" != "N/A" && "$epp" != "performance" ]]); then
                all_ok=0
            fi
        done
        boost_val="$(cat "$boost_file" 2>/dev/null || echo 'N/A')"
        if [[ "$all_ok" -eq 1 && "$boost_val" == "1" ]]; then
            report_status "PASS" "2. CPU amd-pstate-epp" "governor=${gov_seen}, epp=${epp_seen}, boost=${boost_val}"
        else
            report_status "WARN" "2. CPU amd-pstate-epp" "governor=${gov_seen}, epp=${epp_seen}, boost=${boost_val} (target: performance/performance/1)"
        fi
    else
        echo "=== CPU Governor, amd-pstate-epp & Boost ==="
        for pol in /sys/devices/system/cpu/cpu*/cpufreq; do
            [[ -d "$pol" ]] || continue
            write_sysfs "$pol/scaling_governor" "performance"
            [[ -e "$pol/energy_performance_preference" ]] && write_sysfs "$pol/energy_performance_preference" "performance"
        done
        [[ -e "$boost_file" ]] && write_sysfs "$boost_file" "1"
    fi
}

# 3. Multi-GPU RDNA4 COMPUTE Profile + Runtime PM + Power Cap + amd-smi Check
handle_gpus() {
    local entries entry card_dir dev_id bdf dpm active_prof pm_ctrl pm_state cap_file
    mapfile -t entries < <(discover_discrete_gpus)
    if [[ "${#entries[@]}" -eq 0 ]]; then
        if [[ "$MODE" == "--check" ]]; then
            report_status "WARN" "3. Discrete AMD GPUs" "No discrete AMD GPUs (non-0x164e) detected"
        else
            echo "WARNING: No discrete AMD GPUs detected."
        fi
        return 0
    fi

    if [[ "$MODE" == "--check" ]]; then
        local idx=0
        # Wake temporarily if needed to inspect sysfs power profile cleanly
        if command -v amd-smi >/dev/null 2>&1; then
            amd-smi static --gpu all --clock >/dev/null 2>&1 || true
        fi
        for entry in "${entries[@]}"; do
            IFS='|' read -r card_dir dev_id bdf <<< "$entry"
            pm_ctrl="$(tr -d '[:space:]' < "$card_dir/power/control" 2>/dev/null || echo 'N/A')"
            pm_state="$(tr -d '[:space:]' < "$card_dir/power/runtime_status" 2>/dev/null || echo 'N/A')"
            dpm="$(tr -d '[:space:]' < "$card_dir/power_dpm_force_performance_level" 2>/dev/null || echo 'suspended')"
            active_prof="$(awk '/\*/{print $1, $2}' "$card_dir/pp_power_profile_mode" 2>/dev/null | tr -d '*:\n' | xargs || echo 'suspended')"
            [[ -n "$active_prof" ]] || active_prof="unknown"
            sclk_cur="$(awk '/\*/{print $2}' "$card_dir/pp_dpm_sclk" 2>/dev/null | head -n 1 || echo 'N/A')"
            mclk_cur="$(awk '/\*/{print $1, $2}' "$card_dir/pp_dpm_mclk" 2>/dev/null | head -n 1 | tr -d ':' || echo 'N/A')"
            mclk_max_idx="$(awk '/^[0-9]+:/{gsub(":", "", $1); idx=$1} END{print idx}' "$card_dir/pp_dpm_mclk" 2>/dev/null || true)"
            mclk_cur_idx="$(awk '/\*/{gsub(":", "", $1); print $1}' "$card_dir/pp_dpm_mclk" 2>/dev/null | head -n 1 || true)"
            if [[ "$pm_ctrl" == "on" && ("$dpm" == "auto" || "$dpm" == "high" || "$dpm" == "profile_peak") ]]; then
                report_status "PASS" "3.${idx} GPU ${bdf} (${dev_id})" "pm=${pm_ctrl}/${pm_state}, dpm=${dpm}, profile=${active_prof}, sclk=${sclk_cur}, mclk=${mclk_cur}"
            elif [[ "$pm_ctrl" == "on" && "$dpm" == "manual" && "$active_prof" == *"COMPUTE"* && -n "$mclk_max_idx" && "$mclk_cur_idx" == "$mclk_max_idx" ]]; then
                report_status "PASS" "3.${idx} GPU ${bdf} (${dev_id})" "pm=${pm_ctrl}/${pm_state}, dpm=${dpm}, profile=${active_prof}, sclk=${sclk_cur}, mclk=${mclk_cur}"
            else
                report_status "WARN" "3.${idx} GPU ${bdf} (${dev_id})" "pm=${pm_ctrl}/${pm_state}, dpm=${dpm}, profile=${active_prof}, sclk=${sclk_cur}, mclk=${mclk_cur} (target: pm=on, dpm=auto for full RDNA4 dynamic 3.1+ GHz SMU boost)"
            fi
            idx=$((idx + 1))
        done
        if command -v amd-smi >/dev/null 2>&1; then
            report_status "PASS" "4. Telemetry tool (amd-smi)" "$(command -v amd-smi)"
        else
            report_status "WARN" "4. Telemetry tool (amd-smi)" "amd-smi not found in PATH"
        fi
    else
        echo "=== Discrete AMD GPU Compute Profiles (${#entries[@]} card(s), dpm=${GPU_DPM_MODE}) ==="
        for entry in "${entries[@]}"; do
            IFS='|' read -r card_dir dev_id bdf <<< "$entry"
            echo "Configuring GPU ${bdf} (${dev_id}) at ${card_dir}..."
            # Wake GPU and prevent runtime D3 suspend before reading/writing DPM sysfs
            write_sysfs "$card_dir/power/control" "on"
            if [[ "$MODE" == "--apply" ]]; then
                sleep 0.2
            fi
            if [[ "$GPU_DPM_MODE" == "auto" ]]; then
                # On RDNA4 (gfx1201), `high` and `profile_peak` clamp MAX_CLK to the P-state table
                # ceiling (2,350 MHz) and burn ~138 W at idle. Leaving `auto` with `power/control=on`
                # blocks D3 runtime suspend while allowing full SMU dynamic boost to 3,100-3,272 MHz
                # up to the 300 W PPT cap (and ~10 W idle).
                write_sysfs "$card_dir/power_dpm_force_performance_level" "auto"
            elif [[ "$GPU_DPM_MODE" == "high" || "$GPU_DPM_MODE" == "profile_peak" ]]; then
                # On RDNA4 (gfx1201), `manual` + `pp_power_profile_mode=5` still lets SMU SCLK idle
                # around 1.6-1.8 GHz for 4-6 s before boosting. Setting `COMPUTE` and then locking
                # `power_dpm_force_performance_level=high` (or `profile_peak`) pins full boost clocks.
                if [[ -e "$card_dir/pp_power_profile_mode" ]]; then
                    write_sysfs "$card_dir/power_dpm_force_performance_level" "manual"
                    if [[ "$MODE" == "--dry-run" ]]; then
                        write_sysfs "$card_dir/pp_power_profile_mode" "5"
                    else
                        printf '5' > "$card_dir/pp_power_profile_mode" 2>/dev/null || true
                    fi
                fi
                write_sysfs "$card_dir/power_dpm_force_performance_level" "$GPU_DPM_MODE"
            elif [[ -e "$card_dir/pp_power_profile_mode" ]]; then
                write_sysfs "$card_dir/power_dpm_force_performance_level" "manual"
                if [[ "$MODE" == "--dry-run" ]]; then
                    write_sysfs "$card_dir/pp_power_profile_mode" "5"
                else
                    if printf '5' > "$card_dir/pp_power_profile_mode" 2>/dev/null; then
                        for dpm_file in pp_dpm_sclk pp_dpm_mclk pp_dpm_fclk; do
                            if [[ -e "$card_dir/$dpm_file" ]]; then
                                max_idx="$(awk '/^[0-9]+:/{gsub(":", "", $1); idx=$1} END{print idx}' "$card_dir/$dpm_file" 2>/dev/null || true)"
                                if [[ -n "$max_idx" ]]; then
                                    if ! printf '%s' "$max_idx" > "$card_dir/$dpm_file" 2>/dev/null; then
                                        echo "  [fallback] $dpm_file=$max_idx rejected under manual; setting DPM=high"
                                        printf 'high' > "$card_dir/power_dpm_force_performance_level" 2>/dev/null || true
                                        break
                                    fi
                                fi
                            fi
                        done
                    else
                        echo "  [fallback] pp_power_profile_mode=5 rejected; setting DPM=high"
                        printf 'high' > "$card_dir/power_dpm_force_performance_level"
                    fi
                fi
            else
                write_sysfs "$card_dir/power_dpm_force_performance_level" "high"
            fi
            if [[ -n "${AIRIG_GPU_PPT_UW:-}" ]]; then
                for cap_file in "$card_dir"/hwmon/hwmon*/power1_cap; do
                    [[ -e "$cap_file" ]] && write_sysfs "$cap_file" "$AIRIG_GPU_PPT_UW"
                done
            fi
        done
        if [[ "$MODE" == "--apply" ]] && command -v amd-smi >/dev/null 2>&1; then
            amd-smi static --gpu all --limit 2>/dev/null | head -n 30 || amd-smi 2>/dev/null || true
        fi
    fi
}

# 4. Discrete GPU IRQ Isolation (Keep Physical Worker Cores 1-7 Clean)
handle_irqs() {
    local entries entry card_dir dev_id bdf irq_num aff
    mapfile -t entries < <(discover_discrete_gpus)
    if [[ "$MODE" == "--check" ]]; then
        local found=0
        for entry in "${entries[@]}"; do
            IFS='|' read -r card_dir dev_id bdf <<< "$entry"
            while read -r irq_num; do
                found=1
                aff="$(tr -d '[:space:]' < "/proc/irq/${irq_num}/smp_affinity_list" 2>/dev/null || echo 'N/A')"
                if [[ "$aff" == "$IRQ_TARGET_CPU" ]]; then
                    report_status "PASS" "5. GPU IRQ ${irq_num} (${bdf})" "pinned to CPU ${aff}"
                else
                    report_status "WARN" "5. GPU IRQ ${irq_num} (${bdf})" "smp_affinity_list=${aff} (preempts worker cores; target CPU ${IRQ_TARGET_CPU})"
                fi
            done < <(awk -v pat="$bdf" '$0 ~ pat { gsub(":", "", $1); print $1 }' /proc/interrupts)
        done
        if [[ "$found" -eq 0 ]]; then
            report_status "WARN" "5. GPU IRQ isolation" "No discrete amdgpu IRQ matched in /proc/interrupts"
        fi
    else
        echo "=== Pinning Discrete GPU IRQs -> CPU ${IRQ_TARGET_CPU} ==="
        for entry in "${entries[@]}"; do
            IFS='|' read -r card_dir dev_id bdf <<< "$entry"
            while read -r irq_num; do
                write_sysfs "/proc/irq/${irq_num}/smp_affinity_list" "$IRQ_TARGET_CPU"
            done < <(awk -v pat="$bdf" '$0 ~ pat { gsub(":", "", $1); print $1 }' /proc/interrupts)
        done
    fi
}

# 5. Memory, Hugepages, VM, Scheduler, Limits & NVMe Queue
handle_vm_nvme() {
    local thp_en thp_def nr_hp swap_used swappiness compact autogroup nvme_sched memlock_lim rtprio_lim
    if [[ "$MODE" == "--check" ]]; then
        nr_hp="$(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo 'N/A')"
        thp_en="$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo 'N/A')"
        thp_def="$(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null || echo 'N/A')"
        if [[ "$nr_hp" == "0" && "$thp_en" == *"[madvise]"* && ("$thp_def" == *"[defer]"* || "$thp_def" == *"[defer+madvise]"*) ]]; then
            report_status "PASS" "6. Hugepages & THP" "nr_hugepages=${nr_hp}, thp=${thp_en}, defrag=${thp_def}"
        else
            report_status "WARN" "6. Hugepages & THP" "nr_hugepages=${nr_hp}, thp=${thp_en}, defrag=${thp_def}"
        fi

        swappiness="$(sysctl -n vm.swappiness 2>/dev/null || echo 'N/A')"
        compact="$(sysctl -n vm.compaction_proactiveness 2>/dev/null || echo 'N/A')"
        autogroup="$(sysctl -n kernel.sched_autogroup_enabled 2>/dev/null || echo 'N/A')"
        swap_used="$(free -m | awk '/^Swap:/{print $3}')"
        if [[ "$swappiness" -le 5 && "$compact" == "0" && "$autogroup" == "0" && "${swap_used:-0}" -lt 500 ]]; then
            report_status "PASS" "7. VM & Scheduler sysctl" "swappiness=${swappiness}, compact=${compact}, autogroup=${autogroup}, swap=${swap_used}MiB"
        else
            report_status "WARN" "7. VM & Scheduler sysctl" "swappiness=${swappiness}, compact=${compact}, autogroup=${autogroup}, swap=${swap_used}MiB"
        fi

        memlock_lim="$(ulimit -l)"
        rtprio_lim="$(ulimit -r)"
        if [[ ("$memlock_lim" == "unlimited" || "$memlock_lim" -ge 50000000) && ("$rtprio_lim" == "unlimited" || "$rtprio_lim" -ge 90) ]]; then
            report_status "PASS" "8. RLIMITs (memlock/rtprio)" "memlock=${memlock_lim}, rtprio=${rtprio_lim}"
        else
            report_status "WARN" "8. RLIMITs (memlock/rtprio)" "memlock=${memlock_lim}, rtprio=${rtprio_lim} (target: unlimited / >=90)"
        fi

        local nvme_ok=1 nvme_desc=""
        for sched in /sys/block/nvme*/queue/scheduler; do
            [[ -e "$sched" ]] || continue
            nvme_sched="$(cat "$sched" 2>/dev/null || echo 'N/A')"
            nvme_desc="${nvme_desc} $(basename "$(dirname "$(dirname "$sched")")")=${nvme_sched}"
            [[ "$nvme_sched" == *"[none]"* ]] || nvme_ok=0
        done
        if [[ "$nvme_ok" -eq 1 ]]; then
            report_status "PASS" "9. NVMe I/O scheduler" "${nvme_desc# }"
        else
            report_status "WARN" "9. NVMe I/O scheduler" "${nvme_desc# }"
        fi

        local iostats_ok=1 pm_ok=1 nvme_ll_desc="" dev_name io_val pm_val
        for iof in /sys/block/nvme*/queue/iostats; do
            [[ -e "$iof" ]] || continue
            dev_name="$(basename "$(dirname "$(dirname "$iof")")")"
            io_val="$(tr -d '[:space:]' < "$iof" 2>/dev/null || echo 'N/A')"
            [[ "$io_val" == "0" ]] || iostats_ok=0
            nvme_ll_desc="${nvme_ll_desc} ${dev_name}:iostats=${io_val}"
        done
        for pmf in /sys/class/nvme/nvme*/device/power/control; do
            [[ -e "$pmf" ]] || continue
            dev_name="$(basename "$(dirname "$(dirname "$(dirname "$pmf")")")")"
            pm_val="$(tr -d '[:space:]' < "$pmf" 2>/dev/null || echo 'N/A')"
            [[ "$pm_val" == "on" ]] || pm_ok=0
            nvme_ll_desc="${nvme_ll_desc} ${dev_name}:pm=${pm_val}"
        done
        if [[ "$iostats_ok" -eq 1 && "$pm_ok" -eq 1 ]]; then
            report_status "PASS" "10. NVMe low-latency queue/PM" "${nvme_ll_desc# }"
        else
            report_status "WARN" "10. NVMe low-latency queue/PM" "${nvme_ll_desc# } (target: iostats=0, pm=on)"
        fi

        local aspm_file="/sys/module/pcie_aspm/parameters/policy"
        if [[ -r "$aspm_file" ]]; then
            local aspm_val
            aspm_val="$(tr '\n' ' ' < "$aspm_file" 2>/dev/null | xargs || echo 'N/A')"
            if [[ "$aspm_val" == *"[performance]"* ]]; then
                report_status "PASS" "11. PCIe ASPM policy" "${aspm_val}"
            else
                report_status "WARN" "11. PCIe ASPM policy" "${aspm_val} (target: [performance])"
            fi
        fi
    else
        echo "=== VM, THP, Hugepages, NVMe Low-Latency Queues & PCIe ASPM ==="
        write_sysfs "/proc/sys/vm/nr_hugepages" "0"
        write_sysfs "/sys/kernel/mm/transparent_hugepage/enabled" "madvise"
        write_sysfs "/sys/kernel/mm/transparent_hugepage/defrag" "defer"
        if [[ "$MODE" == "--apply" ]]; then
            sysctl -w vm.swappiness=1 vm.compaction_proactiveness=0 kernel.sched_autogroup_enabled=0 \
                vm.dirty_ratio=10 vm.dirty_background_ratio=5 vm.vfs_cache_pressure=50 vm.min_free_kbytes=65536 >/dev/null
        else
            echo "  [dry-run] sysctl -w vm.swappiness=1 vm.compaction_proactiveness=0 kernel.sched_autogroup_enabled=0 vm.dirty_ratio=10 vm.dirty_background_ratio=5 vm.vfs_cache_pressure=50 vm.min_free_kbytes=65536"
        fi
        for sched in /sys/block/nvme*/queue/scheduler; do
            [[ -e "$sched" ]] && write_sysfs "$sched" "none"
        done
        for iof in /sys/block/nvme*/queue/iostats; do
            [[ -e "$iof" ]] && write_sysfs "$iof" "0"
        done
        for pmf in /sys/class/nvme/nvme*/device/power/control; do
            [[ -e "$pmf" ]] && write_sysfs "$pmf" "on"
        done
        if [[ -e /sys/module/pcie_aspm/parameters/policy ]]; then
            if [[ "$MODE" == "--dry-run" ]]; then
                write_sysfs "/sys/module/pcie_aspm/parameters/policy" "performance"
            else
                if ! printf 'performance' > /sys/module/pcie_aspm/parameters/policy 2>/dev/null; then
                    echo "  [note] pcie_aspm policy is kernel-locked at runtime; run sys/install-root.sh & reboot for pcie_aspm.policy=performance"
                fi
            fi
        fi
    fi
}

if [[ "$MODE" == "--check" ]]; then
    echo "=== AI-Rig Host Tuning Audit ($(hostname -s 2>/dev/null || echo localhost)) ==="
    check_ttm
    handle_cpu
    handle_gpus
    handle_irqs
    handle_vm_nvme
    echo "=== Summary: ${PASS_CNT} PASS, ${WARN_CNT} WARN ==="
else
    handle_cpu
    handle_gpus
    handle_irqs
    handle_vm_nvme
    echo "Done ($MODE)."
fi
