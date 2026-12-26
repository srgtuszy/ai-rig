#!/usr/bin/env python3
"""Resumable, SHA-256-verified Google Colab H100 CLI orchestrator (`~/.local/bin/colab --auth adc`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

COLAB_BIN = str(Path.home() / ".local/bin/colab")


class SessionLostError(RuntimeError):
    """Raised when the remote Colab runtime lease expires or is reclaimed."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while buf := f.read(8 * 1024 * 1024):
            h.update(buf)
    return h.hexdigest()


def run_colab(
    args: list[str],
    check: bool = True,
    capture: bool = False,
    proc_timeout: float | None = 600.0,
) -> subprocess.CompletedProcess:
    cmd = [COLAB_BIN, "--auth", "adc", *args]
    print(f"[colab-cli] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=capture,
        check=check,
        timeout=proc_timeout,
    )


def exec_remote_python(session: str, code: str, timeout: float = 60.0, retries: int = 5) -> str:
    proc_timeout = (timeout + 25.0) if timeout > 0 else None
    try:
        ssh_res = subprocess.run(
            [COLAB_BIN, "--auth", "adc", "ssh", "-s", session, "--", "python3 -u -"],
            input=code,
            text=True,
            capture_output=False,
            check=False,
            timeout=proc_timeout,
        )
        if ssh_res.returncode == 0:
            return ""
    except subprocess.TimeoutExpired:
        pass

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp_path = Path(tf.name)
    try:
        timeouts_in_row = 0
        for attempt in range(1, retries + 1):
            try:
                res = subprocess.run(
                    [COLAB_BIN, "--auth", "adc", "exec", "-s", session, "--timeout", str(timeout), "-f", str(tmp_path)],
                    stdin=subprocess.DEVNULL,
                    text=True,
                    capture_output=False,
                    check=False,
                    timeout=proc_timeout,
                )
                if res.returncode == 0:
                    return ""
                timeouts_in_row = 0
                err_desc = f"rc={res.returncode}"
            except subprocess.TimeoutExpired:
                timeouts_in_row += 1
                err_desc = f"TimeoutExpired({proc_timeout}s)"
                if timeouts_in_row >= 2:
                    print(f"  [colab-exec] resetting wedged IPython kernel on '{session}'...", flush=True)
                    run_colab(["restart-kernel", "-s", session], check=False, proc_timeout=60.0)
                    timeouts_in_row = 0
            if attempt == retries:
                raise RuntimeError(f"colab exec failed after {retries} attempts ({err_desc})")
            print(f"  [colab-exec retry {attempt}/{retries}] {err_desc}, sleeping 3s...", flush=True)
            time.sleep(3.0)
        return ""
    finally:
        tmp_path.unlink(missing_ok=True)


def exec_remote_python_capture(session: str, code: str, timeout: float = 45.0, retries: int = 5) -> str:
    proc_timeout = (timeout + 25.0) if timeout > 0 else None
    try:
        ssh_res = subprocess.run(
            [COLAB_BIN, "--auth", "adc", "ssh", "-s", session, "--", "python3 -u -"],
            input=code,
            text=True,
            capture_output=True,
            check=False,
            timeout=proc_timeout,
        )
        if ssh_res.returncode == 0:
            return ssh_res.stdout
    except subprocess.TimeoutExpired:
        pass

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp_path = Path(tf.name)
    try:
        timeouts_in_row = 0
        for attempt in range(1, retries + 1):
            try:
                res = subprocess.run(
                    [COLAB_BIN, "--auth", "adc", "exec", "-s", session, "--timeout", str(timeout), "-f", str(tmp_path)],
                    stdin=subprocess.DEVNULL,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=proc_timeout,
                )
                if res.returncode == 0:
                    return res.stdout
                timeouts_in_row = 0
                err_desc = f"rc={res.returncode}: {(res.stderr or '').strip()[:160]}"
            except subprocess.TimeoutExpired:
                timeouts_in_row += 1
                err_desc = f"TimeoutExpired({proc_timeout}s)"
                if timeouts_in_row >= 2:
                    print(f"  [colab-exec-capture] resetting wedged IPython kernel on '{session}'...", flush=True)
                    run_colab(["restart-kernel", "-s", session], check=False, proc_timeout=60.0)
                    timeouts_in_row = 0
            if attempt == retries:
                raise RuntimeError(f"colab exec capture failed after {retries} attempts ({err_desc})")
            print(f"  [colab-exec-capture retry {attempt}/{retries}] {err_desc}, sleeping 3s...", flush=True)
            time.sleep(3.0)
        return ""
    finally:
        tmp_path.unlink(missing_ok=True)


def run_detached_remote_job(
    session: str,
    cmd_args: list[str],
    remote_work_dir: str,
    job_tag: str,
    mirror_deltas_dir: tuple[str, Path] | None = None,
) -> None:
    """Launch a GPU training script as a detached background process on the Colab VM and tail its log
    with automatic WebSocket reconnection so transient connection drops never kill GPU training.
    """
    launch_code = f"""
import json, os, shlex, subprocess, sys
wdir = {remote_work_dir!r}
os.makedirs(wdir, exist_ok=True)
log_p = os.path.join(wdir, {job_tag + '.log'!r})
pid_p = os.path.join(wdir, {job_tag + '.pid'!r})
rc_p  = os.path.join(wdir, {job_tag + '.rc'!r})

alive = False
if os.path.exists(pid_p) and not os.path.exists(rc_p):
    try:
        old_pid = int(open(pid_p).read().strip())
        os.kill(old_pid, 0)
        alive = True
        print(f"ATTACHED_EXISTING_PID:{{old_pid}}")
    except Exception:
        alive = False

if not alive:
    for p in (log_p, pid_p, rc_p):
        try: os.unlink(p)
        except OSError: pass
    cmd_str = " ".join(shlex.quote(str(x)) for x in {cmd_args!r})
    shell_cmd = f"export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=1; {{cmd_str}} > {{shlex.quote(log_p)}} 2>&1; echo $? > {{shlex.quote(rc_p)}}"
    proc = subprocess.Popen(
        ["/bin/bash", "-c", shell_cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        start_new_session=True,
    )
    with open(pid_p, "w") as pf:
        pf.write(str(proc.pid))
    print(f"LAUNCHED_NEW_PID:{{proc.pid}}")
"""
    out = exec_remote_python_capture(session, launch_code, timeout=60.0)
    print(f"[colab-cli] Detached remote job '{job_tag}': {out.strip()}", flush=True)

    offset = 0
    r_log = f"{remote_work_dir}/{job_tag}.log"
    r_rc = f"{remote_work_dir}/{job_tag}.rc"
    busy_code = f"import os, time\nwhile not os.path.exists({r_rc!r}):\n    print('hb', int(time.time()), flush=True)\n    time.sleep(15)\n"
    keepalive_proc: subprocess.Popen | None = None
    next_mirror_layer = 0

    def _try_mirror_completed_layers(final_sweep: bool = False) -> None:
        nonlocal next_mirror_layer
        if mirror_deltas_dir is None:
            return
        r_ddir, l_ddir = mirror_deltas_dir
        l_ddir.mkdir(parents=True, exist_ok=True)
        while next_mirror_layer < 40:
            fn = f"layer_{next_mirror_layer:02d}_delta.safetensors"
            lp = l_ddir / fn
            if lp.exists() and lp.stat().st_size > 200_000_000:
                next_mirror_layer += 1
                continue
            # Only download layer `il` once layer `il+1` exists or job finished (`final_sweep`) so we never read a partial file!
            if not final_sweep and next_mirror_layer + 1 < 40:
                probe_next = l_ddir / f".probe_{next_mirror_layer+1:02d}"
                # Check log text or probe existence cleanly via `offset` check: look for `[Layer L{il:02d}/39 ` in streamed log!
                break
            tmp_lp = l_ddir / f".{fn}.tmp"
            tmp_lp.unlink(missing_ok=True)
            dl_d = subprocess.run(
                [COLAB_BIN, "--auth", "adc", "download", "-s", session, f"{r_ddir}/{fn}", str(tmp_lp)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=120.0,
            )
            if dl_d.returncode == 0 and tmp_lp.exists() and tmp_lp.stat().st_size > 200_000_000:
                tmp_lp.replace(lp)
                print(f"  [live-mirrored] {fn} ({lp.stat().st_size / 1048576:.1f} MiB)", flush=True)
                next_mirror_layer += 1
            else:
                tmp_lp.unlink(missing_ok=True)
                break

    completed_layers_in_log: set[int] = set()
    consec_dl_errs = 0
    try:
        with tempfile.TemporaryDirectory() as poll_td:
            busy_py = Path(poll_td) / "keepalive_busy.py"
            busy_py.write_text(busy_code)

            def _ensure_busy_kernel() -> None:
                nonlocal keepalive_proc
                if keepalive_proc is None or keepalive_proc.poll() is not None:
                    keepalive_proc = subprocess.Popen(
                        [COLAB_BIN, "--auth", "adc", "exec", "-s", session, "--timeout", "0", "-f", str(busy_py)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )

            l_log = Path(poll_td) / "job.log"
            l_rc = Path(poll_td) / "job.rc"
            while True:
                _ensure_busy_kernel()
                l_log.unlink(missing_ok=True)
                l_rc.unlink(missing_ok=True)
                try:
                    dl_log = subprocess.run(
                        [COLAB_BIN, "--auth", "adc", "download", "-s", session, r_log, str(l_log)],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        check=False,
                        timeout=35.0,
                    )
                    if dl_log.returncode == 0:
                        consec_dl_errs = 0
                    else:
                        consec_dl_errs += 1
                        out_err = ((dl_log.stdout or b"") + b"\n" + (dl_log.stderr or b"")).decode("utf-8", errors="replace")
                        low = out_err.lower()
                        if ("not found" in low and f"session '{session}'" in low) or "http 404" in low or "endpoint not found" in low:
                            raise SessionLostError(f"Colab session '{session}' terminated: {out_err.strip()}")
                        if consec_dl_errs >= 4:
                            st_chk = run_colab(["sessions"], check=False, capture=True, proc_timeout=45.0)
                            if session not in (st_chk.stdout or ""):
                                raise SessionLostError(f"Colab session '{session}' disappeared from active assignments.")
                            consec_dl_errs = 0
                except subprocess.TimeoutExpired:
                    consec_dl_errs += 1

                n_new = 0
                if l_log.exists():
                    data = l_log.read_bytes()
                    txt_all = data.decode("utf-8", errors="replace")
                    if len(data) > offset:
                        chunk = data[offset:]
                        n_new = len(chunk)
                        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                        sys.stdout.flush()
                        offset = len(data)
                    if mirror_deltas_dir is not None:
                        import re
                        for m in re.finditer(r"\[Layer L(\d+)/39 (?:DONE|FAST-FORWARDED)", txt_all):
                            completed_layers_in_log.add(int(m.group(1)))
                        r_ddir, l_ddir = mirror_deltas_dir
                        l_ddir.mkdir(parents=True, exist_ok=True)
                        for il in sorted(completed_layers_in_log):
                            fn = f"layer_{il:02d}_delta.safetensors"
                            lp = l_ddir / fn
                            if lp.exists() and lp.stat().st_size > 200_000_000:
                                continue
                            tmp_lp = l_ddir / f".{fn}.tmp"
                            tmp_lp.unlink(missing_ok=True)
                            try:
                                dl_d = subprocess.run(
                                    [COLAB_BIN, "--auth", "adc", "download", "-s", session, f"{r_ddir}/{fn}", str(tmp_lp)],
                                    stdin=subprocess.DEVNULL,
                                    capture_output=True,
                                    check=False,
                                    timeout=120.0,
                                )
                                if dl_d.returncode == 0 and tmp_lp.exists() and tmp_lp.stat().st_size > 200_000_000:
                                    tmp_lp.replace(lp)
                                    print(f"  [live-mirrored] {fn} ({lp.stat().st_size / 1048576:.1f} MiB)", flush=True)
                                else:
                                    tmp_lp.unlink(missing_ok=True)
                            except subprocess.TimeoutExpired:
                                tmp_lp.unlink(missing_ok=True)

                try:
                    subprocess.run(
                        [COLAB_BIN, "--auth", "adc", "download", "-s", session, r_rc, str(l_rc)],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        check=False,
                        timeout=25.0,
                    )
                except subprocess.TimeoutExpired:
                    pass

                if l_rc.exists():
                    txt = l_rc.read_text(errors="replace").strip()
                    if txt:
                        if n_new > 0:
                            continue  # drain any trailing log bytes written right before exit
                        rc_val = int(txt)
                        if rc_val != 0:
                            raise RuntimeError(f"Remote job '{job_tag}' exited with non-zero code {rc_val}")
                        _try_mirror_completed_layers(final_sweep=True)
                        print(f"[colab-cli] Remote job '{job_tag}' completed cleanly (rc=0).", flush=True)
                        return
                time.sleep(12.0)
    finally:
        if keepalive_proc is not None and keepalive_proc.poll() is None:
            keepalive_proc.terminate()
            try:
                keepalive_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                keepalive_proc.kill()


def ensure_session(session: str, gpu: str = "A100") -> None:
    st = run_colab(["sessions"], check=False, capture=True)
    if session not in (st.stdout or ""):
        candidates = [
            ["--gpu", gpu, "--high-mem"],
            ["--gpu", gpu],
            ["--gpu", "A100", "--high-mem"],
            ["--gpu", "A100"],
            ["--gpu", "L4"],
            ["--gpu", "T4", "--high-mem"],
            ["--gpu", "T4"],
        ]
        unique_cands: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        for flags in candidates:
            key = tuple(flags)
            if key not in seen:
                seen.add(key)
                unique_cands.append(flags)

        created = False
        backoffs = [20.0, 30.0, 45.0, 60.0, 60.0, 0.0]
        for round_idx, wait_s in enumerate(backoffs, start=1):
            st_now = run_colab(["sessions"], check=False, capture=True)
            if session in (st_now.stdout or ""):
                created = True
                break
            for flags in unique_cands:
                print(
                    f"[colab-cli] [round {round_idx}/{len(backoffs)}] Trying session '{session}' with {' '.join(flags)}...",
                    flush=True,
                )
                try:
                    res = run_colab(["new", "-s", session, *flags], check=False, proc_timeout=90.0)
                    if res.returncode == 0:
                        created = True
                        break
                except subprocess.TimeoutExpired:
                    print(f"[colab-cli] Allocation timed out after 90s for {' '.join(flags)}", flush=True)
            if created:
                break
            if wait_s > 0:
                print(
                    f"[colab-cli] Backend capacity/teardown cooldown; sleeping {wait_s:.0f}s before retry round {round_idx + 1}...",
                    flush=True,
                )
                time.sleep(wait_s)
        if not created:
            raise RuntimeError(f"Failed to allocate Colab GPU session '{session}'")
    else:
        print(f"[colab-cli] Reusing existing session '{session}'.", flush=True)

    probe_code = """
import importlib.util, os, shutil, subprocess, sys, torch
os.makedirs('/content/forge/scripts', exist_ok=True)
os.makedirs('/content/forge/taps', exist_ok=True)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0), 'VRAM_GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
tot, used, free = shutil.disk_usage('/content')
print(f'Disk /content: total={tot/1e9:.1f}GB used={used/1e9:.1f}GB free={free/1e9:.1f}GB')
missing = [p for p in ('safetensors', 'huggingface_hub', 'hf_transfer') if importlib.util.find_spec(p) is None]
if missing:
    print('Installing missing packages:', missing)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
"""
    exec_remote_python(session, probe_code, timeout=180.0)


def fetch_remote_shas(session: str, remote_paths: list[str]) -> dict[str, str]:
    code = f"""
import hashlib, json, os
out = {{}}
for p in {remote_paths!r}:
    if os.path.isfile(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while b := f.read(8 * 1024 * 1024):
                h.update(b)
        out[p] = h.hexdigest()
print("BATCH_SHAS:" + json.dumps(out))
"""
    txt = exec_remote_python_capture(session, code, timeout=90.0)
    idx = txt.find("BATCH_SHAS:")
    if idx < 0:
        return {}
    return json.loads(txt[idx + len("BATCH_SHAS:") :].splitlines()[0])


def upload_file_ssh_or_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> None:
    """Primary: raw binary `colab ssh` stream (`0%` base64 overhead, atomic `.tmp` rename).
    Fallback: 16 MiB chunked `colab upload` parts reassembled on the VM if SSH is unavailable/429.
    """
    rdir = str(Path(remote_path).parent)
    rtmp = f"{remote_path}.tmp_ssh"
    remote_cmd = f"mkdir -p {rdir!r} && gzip -dc > {rtmp!r} && mv -f {rtmp!r} {remote_path!r}"
    try:
        gz_proc = subprocess.Popen(
            ["gzip", "-1", "-c", str(local_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert gz_proc.stdout is not None
        res = subprocess.run(
            [COLAB_BIN, "--auth", "adc", "ssh", "-s", session, "--", remote_cmd],
            stdin=gz_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=600.0,
            check=False,
        )
        gz_proc.stdout.close()
        gz_rc = gz_proc.wait(timeout=30.0)
        if res.returncode == 0 and gz_rc == 0:
            return
        err_s = res.stderr.decode("utf-8", errors="replace").strip()[:160]
        print(f"  [ssh-upload fallback] rc={res.returncode} ({err_s}), falling back to 16 MiB chunks...", flush=True)
    except subprocess.TimeoutExpired:
        print("  [ssh-upload timeout] falling back to 16 MiB chunks...", flush=True)

    # 16 MiB chunked fallback via `colab upload`
    size = local_path.stat().st_size
    if size <= chunk_bytes:
        run_colab(["upload", "-s", session, str(local_path), remote_path], check=True, proc_timeout=300.0)
        return
    part_remotes: list[str] = []
    with tempfile.TemporaryDirectory() as td, open(local_path, "rb") as lf:
        idx = 0
        while buf := lf.read(chunk_bytes):
            lp_part = Path(td) / f"part_{idx:03d}.bin"
            lp_part.write_bytes(buf)
            rp_part = f"{remote_path}.part_{idx:03d}"
            run_colab(["upload", "-s", session, str(lp_part), rp_part], check=True, proc_timeout=300.0)
            part_remotes.append(rp_part)
            idx += 1
    join_code = f"""
import os
dst = {remote_path!r}
parts = {part_remotes!r}
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst + ".tmp", "wb") as out_f:
    for p in parts:
        with open(p, "rb") as pf:
            while b := pf.read(4 * 1024 * 1024):
                out_f.write(b)
        os.unlink(p)
os.replace(dst + ".tmp", dst)
"""
    exec_remote_python(session, join_code, timeout=90.0)


def upload_batch_verified(
    session: str,
    items: list[tuple[Path, str, str | None]],
    retries: int = 3,
) -> None:
    targets: list[tuple[Path, str, str]] = [
        (lp, rp, exp or sha256_file(lp)) for lp, rp, exp in items
    ]
    rpaths = [rp for _, rp, _ in targets]
    for attempt in range(1, retries + 1):
        got = fetch_remote_shas(session, rpaths)
        todo = [(lp, rp, exp) for lp, rp, exp in targets if got.get(rp) != exp]
        if not todo:
            print(f"[colab-cli] Verified all {len(targets)} remote files on Colab (SHA-256 ok).", flush=True)
            return
        for lp, rp, _ in todo:
            t0 = time.time()
            mb = lp.stat().st_size / 1048576.0
            print(f"  [uploading {attempt}/{retries}] {lp.name} ({mb:.1f} MiB) -> {rp}", flush=True)
            try:
                upload_file_ssh_or_chunked(session, lp, rp)
                dt = max(time.time() - t0, 1e-3)
                print(f"    uploaded {lp.name} in {dt:.1f}s ({mb/dt:.1f} MiB/s)", flush=True)
            except Exception as exc:
                print(f"  [upload-err] {lp.name}: {exc}", flush=True)
    got_final = fetch_remote_shas(session, rpaths)
    bad = [lp.name for lp, rp, exp in targets if got_final.get(rp) != exp]
    if bad:
        raise RuntimeError(f"Failed to upload & verify files after {retries} attempts: {bad}")
    print(f"[colab-cli] Verified all {len(targets)} remote files on Colab (SHA-256 ok).", flush=True)


def download_verified(session: str, remote_path: str, local_path: Path, expected_sha: str | None = None, retries: int = 4) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if expected_sha and local_path.exists() and sha256_file(local_path) == expected_sha:
        print(f"  [download-cached] {local_path.name} ({expected_sha[:12]})", flush=True)
        return
    tmp_local = local_path.with_suffix(local_path.suffix + ".tmp_dl")
    for attempt in range(1, retries + 1):
        print(f"  [downloading {attempt}/{retries}] {remote_path} -> {local_path}", flush=True)
        t0 = time.time()
        ok_ssh = False
        try:
            with open(tmp_local, "wb") as out_f:
                res = subprocess.run(
                    [COLAB_BIN, "--auth", "adc", "ssh", "-s", session, "--", f"cat {remote_path!r}"],
                    stdin=subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=subprocess.PIPE,
                    timeout=900.0,
                    check=False,
                )
            if res.returncode == 0 and tmp_local.exists() and tmp_local.stat().st_size > 0:
                tmp_local.replace(local_path)
                ok_ssh = True
            else:
                tmp_local.unlink(missing_ok=True)
        except subprocess.TimeoutExpired:
            tmp_local.unlink(missing_ok=True)

        if not ok_ssh:
            try:
                run_colab(["download", "-s", session, remote_path, str(local_path)], check=False, proc_timeout=600.0)
            except subprocess.TimeoutExpired:
                print(f"  [download-timeout] {local_path.name}, retrying...", flush=True)
                local_path.unlink(missing_ok=True)
                continue

        if local_path.exists():
            mb = local_path.stat().st_size / 1048576.0
            dt = max(time.time() - t0, 1e-3)
            if expected_sha is None:
                print(f"  [downloaded] {local_path.name} ({mb:.1f} MiB in {dt:.1f}s)", flush=True)
                return
            got = sha256_file(local_path)
            if got == expected_sha:
                print(f"  [verified] {local_path.name} ({got[:12]}, {mb:.1f} MiB in {dt:.1f}s)", flush=True)
                return
            print(f"  [checksum-mismatch] {local_path.name}: got {got}, expected {expected_sha}", flush=True)
            local_path.unlink(missing_ok=True)
        time.sleep(2.0)
    raise RuntimeError(f"Failed to download & verify {remote_path} -> {local_path}")


def upload_code_and_taps(
    session: str,
    repo_root: Path,
    taps_dir: Path,
    tap_kind: str,
    upload_arex: bool = False,
) -> None:
    items: list[tuple[Path, str, str | None]] = []
    scripts_dir = repo_root / "scripts/colab"
    for sname in ("gguf_io.py", "dsv41_pytorch.py", "train_dspark_h100.py", "train_phase_b_window_h100.py", "train_rl_lora_h100.py"):
        sp = scripts_dir / sname
        if sp.is_file():
            items.append((sp, f"/content/forge/scripts/{sname}", None))

    if upload_arex:
        arex_p = repo_root / "config/expert_rank_deepseek41_coding.bin"
        items.append((arex_p, "/content/forge/expert_rank_deepseek41_coding.bin", None))

    mf_path = taps_dir / "manifest.json"
    items.append((mf_path, "/content/forge/taps/manifest.json", None))
    mf = json.loads(mf_path.read_text())
    for rec in mf["shards"]:
        if rec["kind"] != tap_kind:
            continue
        lp = taps_dir / rec["filename"]
        items.append((lp, f"/content/forge/taps/{rec['filename']}", rec["sha256"]))

    upload_batch_verified(session, items)


def run_dspark_job(args: argparse.Namespace) -> None:
    ensure_session(args.session, args.gpu)
    upload_code_and_taps(args.session, args.repo_root, args.taps_dir, tap_kind="dspark", upload_arex=False)

    cmd_list = [
        "python3",
        "-u",
        "/content/forge/scripts/train_dspark_h100.py",
        "--taps-dir",
        "/content/forge/taps",
        "--work-dir",
        "/content/dspark_forge",
        "--keep-experts",
        str(args.keep_experts),
        "--epochs",
        str(args.epochs),
        "--stage2-epochs",
        str(args.stage2_epochs),
        "--stage3-epochs",
        str(args.stage3_epochs),
    ]
    if args.out_name:
        cmd_list.extend(["--out-name", args.out_name])

    run_detached_remote_job(
        args.session,
        cmd_list,
        "/content/dspark_forge",
        "dspark_train",
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    download_verified(args.session, "/content/dspark_forge/export_chunks/export_manifest.json", out_dir / "export_manifest.json")
    download_verified(args.session, "/content/dspark_forge/export_chunks/train_report.json", out_dir / "train_report.json")

    exp_mf = json.loads((out_dir / "export_manifest.json").read_text())
    part_paths: list[Path] = []
    for pinfo in exp_mf["parts"]:
        pp = out_dir / pinfo["filename"]
        download_verified(
            args.session,
            f"/content/dspark_forge/export_chunks/{pinfo['filename']}",
            pp,
            expected_sha=pinfo["sha256"],
        )
        part_paths.append(pp)

    final_gguf = out_dir / exp_mf["gguf_name"]
    print(f"[colab-cli] Reassembling {final_gguf} ({exp_mf['total_bytes'] / 1073741824:.2f} GiB)...", flush=True)
    with open(final_gguf, "wb") as out_f:
        for pp in part_paths:
            with open(pp, "rb") as pf:
                while buf := pf.read(16 * 1024 * 1024):
                    out_f.write(buf)
    got_sha = sha256_file(final_gguf)
    if got_sha != exp_mf["sha256"]:
        raise RuntimeError(f"Reassembled GGUF SHA-256 mismatch: {got_sha} != {exp_mf['sha256']}")
    for pp in part_paths:
        pp.unlink(missing_ok=True)
    print(f"[colab-cli] Verified reassembled DSpark GGUF: {final_gguf} (sha256={got_sha[:16]})", flush=True)


def run_phase_b_job(args: argparse.Namespace, mode: str) -> None:
    tap_kind = "pilot" if mode == "pilot" else "full40"
    remote_sub = "pilot_deltas" if mode == "pilot" else "full40_deltas"
    max_leases = 8 if mode == "full40" else 1

    for lease_idx in range(1, max_leases + 1):
        try:
            ensure_session(args.session, args.gpu)
            clean_code = f"""
import glob, os, shutil
shutil.rmtree('/content/dspark_forge', ignore_errors=True)
if {mode!r} == 'pilot':
    shutil.rmtree('/content/phase_b_forge/{remote_sub}', ignore_errors=True)
else:
    shutil.rmtree('/content/phase_b_forge/pilot_deltas', ignore_errors=True)
    for pat in ('/content/forge/taps/pilot_batch_*.safetensors', '/content/forge/taps/dspark_batch_*.safetensors', '/content/phase_b_forge/pilot_*'):
        for fp in glob.glob(pat):
            try: os.unlink(fp)
            except OSError: pass
for ext in ('.log', '.pid', '.rc'):
    p = f'/content/phase_b_forge/phase_b_{mode}{{ext}}'
    if os.path.exists(p):
        os.unlink(p)
"""
            exec_remote_python(args.session, clean_code, timeout=60.0)
            upload_code_and_taps(args.session, args.repo_root, args.taps_dir, tap_kind=tap_kind, upload_arex=True)

            if mode == "full40" and args.out_dir.is_dir():
                existing_deltas = []
                for il in range(40):
                    lp = args.out_dir / f"layer_{il:02d}_delta.safetensors"
                    if lp.is_file() and lp.stat().st_size > 200_000_000:
                        existing_deltas.append((lp, f"/content/phase_b_forge/full40_deltas/{lp.name}", None))
                    else:
                        break
                if existing_deltas:
                    print(
                        f"[colab-cli] [lease {lease_idx}/{max_leases}] Uploading {len(existing_deltas)} completed local layer deltas (L00..L{len(existing_deltas)-1:02d}) for fast-forward...",
                        flush=True,
                    )
                    upload_batch_verified(args.session, existing_deltas)

            run_detached_remote_job(
                args.session,
                [
                    "python3",
                    "-u",
                    "/content/forge/scripts/train_phase_b_window_h100.py",
                    "--mode",
                    mode,
                    "--taps-dir",
                    "/content/forge/taps",
                    "--arex-ranks",
                    "/content/forge/expert_rank_deepseek41_coding.bin",
                    "--work-dir",
                    "/content/phase_b_forge",
                    "--hot-experts",
                    str(args.hot_experts),
                    "--epochs",
                    str(args.epochs),
                    "--lr",
                    str(args.lr),
                    "--lambda-tier",
                    str(args.lambda_tier),
                    "--max-delta-kl",
                    str(args.max_delta_kl),
                ],
                "/content/phase_b_forge",
                f"phase_b_{mode}",
                mirror_deltas_dir=("/content/phase_b_forge/full40_deltas", args.out_dir) if mode == "full40" else None,
            )

            out_dir = args.out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            rep_local = out_dir / "window_report.json"
            download_verified(args.session, f"/content/phase_b_forge/{remote_sub}/window_report.json", rep_local)
            rep = json.loads(rep_local.read_text())
            for dinfo in rep["deltas"]:
                download_verified(
                    args.session,
                    f"/content/phase_b_forge/{remote_sub}/{dinfo['filename']}",
                    out_dir / dinfo["filename"],
                    expected_sha=dinfo["sha256"],
                )
            print(f"[colab-cli] Verified all {len(rep['deltas'])} Phase B delta files in {out_dir}", flush=True)
            return
        except SessionLostError as exc:
            if lease_idx == max_leases:
                raise
            n_done = sum(
                1
                for il in range(40)
                if (args.out_dir / f"layer_{il:02d}_delta.safetensors").is_file()
                and (args.out_dir / f"layer_{il:02d}_delta.safetensors").stat().st_size > 200_000_000
            )
            print(
                f"[colab-cli] Lease {lease_idx} ended ({exc}); {n_done}/40 layers safely mirrored locally! Auto-resuming on fresh VM...",
                flush=True,
            )
            time.sleep(5.0)


def run_rl_lora_job(args: argparse.Namespace) -> None:
    ensure_session(args.session, args.gpu)
    upload_code_and_taps(args.session, args.repo_root, args.taps_dir, tap_kind="rl_pilot", upload_arex=True)

    cmd_list = [
        "python3",
        "-u",
        "/content/forge/scripts/train_rl_lora_h100.py",
        "--mode",
        args.rl_mode,
        "--taps-dir",
        "/content/forge/taps",
        "--arex-ranks",
        "/content/forge/expert_rank_deepseek41_coding.bin",
        "--work-dir",
        "/content/rl_lora_work",
        "--out-adapter",
        "/content/rl_lora_work/adapter_model.safetensors",
        "--adapter-name",
        args.out_name or ("dsv41-openfrontier-sft-dpo" if args.rl_mode == "sft-dpo" else "dsv41-pi-tool-rl"),
        "--rank",
        str(args.lora_rank),
        "--alpha",
        str(args.lora_alpha),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--beta-kl",
        str(args.beta_kl),
        "--beta-dpo",
        str(args.beta_dpo),
        "--dpo-nll-weight",
        str(args.dpo_nll_weight),
        "--sft-weight",
        str(args.sft_weight),
        "--dpo-weight",
        str(args.dpo_weight),
        "--think-weight",
        str(args.think_weight),
        "--replay-kl-weight",
        str(args.replay_kl_weight),
        "--seqs-per-step",
        str(args.seqs_per_step),
        "--max-val-kl",
        str(args.max_delta_kl),
    ]
    if args.init_adapter and args.init_adapter.is_file():
        remote_init = "/content/rl_lora_work/init_adapter.safetensors"
        upload_batch_verified(args.session, [(args.init_adapter, remote_init, None)])
        cmd_list.extend(["--init-adapter", remote_init])
    if args.train_lm_head:
        cmd_list.append("--train-lm-head")

    run_detached_remote_job(
        args.session,
        cmd_list,
        "/content/rl_lora_work",
        "rl_lora_train",
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_local = out_dir / "rl_report.json"
    download_verified(args.session, "/content/rl_lora_work/rl_report.json", rep_local)
    rep = json.loads(rep_local.read_text())
    adapter_local = out_dir / "adapter_model.safetensors"
    download_verified(
        args.session,
        "/content/rl_lora_work/adapter_model.safetensors",
        adapter_local,
        expected_sha=rep["sha256"],
    )
    print(f"[colab-cli] Verified RL LoRA safetensors adapter: {adapter_local} (sha256={rep['sha256'][:16]})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["dspark", "pilot", "full40", "rl-lora", "stop"])
    ap.add_argument("--session", type=str, default="airig-dsv41-h100")
    ap.add_argument("--gpu", type=str, default="H100")
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    ap.add_argument("--taps-dir", type=Path, default=Path.home() / "models/deepseek-v4.1-flash-1214/forge_h100_work/taps_32k")
    ap.add_argument("--out-dir", type=Path, required=False, default=Path.home() / "models/deepseek-v4.1-flash-1214/forge_h100_work/out")
    ap.add_argument("--keep-experts", type=int, default=36)
    ap.add_argument("--hot-experts", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--stage2-epochs", type=int, default=10)
    ap.add_argument("--stage3-epochs", type=int, default=2)
    ap.add_argument("--out-name", type=str, default="")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lambda-tier", type=float, default=0.06)
    ap.add_argument("--max-delta-kl", type=float, default=0.015)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--rl-mode", choices=["grpo", "sft-dpo"], default="grpo")
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--beta-dpo", type=float, default=0.15)
    ap.add_argument("--dpo-nll-weight", type=float, default=0.10)
    ap.add_argument("--sft-weight", type=float, default=1.0)
    ap.add_argument("--dpo-weight", type=float, default=1.0)
    ap.add_argument("--think-weight", type=float, default=0.35)
    ap.add_argument("--replay-kl-weight", type=float, default=1.0)
    ap.add_argument("--seqs-per-step", type=int, default=2)
    ap.add_argument("--init-adapter", type=Path, default=None)
    ap.add_argument("--train-lm-head", action="store_true")
    ap.add_argument("--stop-after", action="store_true")
    args = ap.parse_args()

    if args.job == "stop":
        run_colab(["stop", "-s", args.session], check=False)
        return

    if args.job == "dspark":
        run_dspark_job(args)
    elif args.job == "pilot":
        run_phase_b_job(args, "pilot")
    elif args.job == "full40":
        run_phase_b_job(args, "full40")
    elif args.job == "rl-lora":
        run_rl_lora_job(args)

    if args.stop_after:
        print(f"[colab-cli] Stopping session '{args.session}' to conserve compute units...", flush=True)
        run_colab(["stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
