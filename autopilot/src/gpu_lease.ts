import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

export interface GpuLeaseTicket {
	ticketId: string;
	holderPid: number;
	acquiredAtMs: number;
	purpose: string;
	lockPath: string;
	release: () => void;
}

const DEFAULT_GPU_LOCK_PATH = path.join(os.tmpdir(), "airig-gpu0.lease.json");

function isPidAlive(pid: number): boolean {
	if (!Number.isFinite(pid) || pid <= 0) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
}

/**
 * Exclusive atomic GPU-0 lease (`EvoKernel` `hiker-gpud` hardware-lease pattern).
 * Guarantees task authoring and metal benchmarking never collide on the single 32 GiB R9700.
 */
export async function acquireGpuLease(
	purpose: string,
	options?: { lockPath?: string; timeoutMs?: number },
): Promise<GpuLeaseTicket> {
	const lockPath = options?.lockPath ?? DEFAULT_GPU_LOCK_PATH;
	const timeoutMs = options?.timeoutMs ?? 60_000;
	const deadline = Date.now() + timeoutMs;
	const ticketId = `gpu0-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;

	while (Date.now() < deadline) {
		try {
			const fd = fs.openSync(lockPath, fs.constants.O_CREAT | fs.constants.O_EXCL | fs.constants.O_WRONLY, 0o600);
			const payload = JSON.stringify({
				ticketId,
				holderPid: process.pid,
				acquiredAtMs: Date.now(),
				purpose,
			});
			fs.writeFileSync(fd, payload, "utf8");
			fs.closeSync(fd);

			let released = false;
			return {
				ticketId,
				holderPid: process.pid,
				acquiredAtMs: Date.now(),
				purpose,
				lockPath,
				release: () => {
					if (released) return;
					released = true;
					try {
						const cur = JSON.parse(fs.readFileSync(lockPath, "utf8"));
						if (cur.ticketId === ticketId) {
							fs.rmSync(lockPath, { force: true });
						}
					} catch {
						try {
							fs.rmSync(lockPath, { force: true });
						} catch {
							// ignore
						}
					}
				},
			};
		} catch (err: any) {
			if (err?.code === "EEXIST") {
				try {
					const existing = JSON.parse(fs.readFileSync(lockPath, "utf8"));
					if (!isPidAlive(Number(existing.holderPid))) {
						fs.rmSync(lockPath, { force: true });
						continue;
					}
				} catch {
					// race on read, retry shortly
				}
				await new Promise((r) => setTimeout(r, 250));
				continue;
			}
			throw err;
		}
	}
	throw new Error(`Timed out waiting for exclusive GPU-0 hardware lease (${lockPath})`);
}

export function queryAmdSmiVramUsedMb(): { usedVramMb: number; edgeTempC: number; vramTempC: number } {
	// Fast sysfs read first (<0.1ms), fallback to amd-smi if needed
	try {
		const drm = "/sys/class/drm";
		let bestCard: string | null = null;
		let bestTotal = 0;
		for (const ent of fs.readdirSync(drm)) {
			if (!/^card\d+$/.test(ent)) continue;
			const dev = path.join(drm, ent, "device");
			const vendor = fs.existsSync(path.join(dev, "vendor"))
				? fs.readFileSync(path.join(dev, "vendor"), "utf8").trim()
				: "";
			if (vendor.toLowerCase() !== "0x1002") continue;
			const tot = fs.existsSync(path.join(dev, "mem_info_vram_total"))
				? Number(fs.readFileSync(path.join(dev, "mem_info_vram_total"), "utf8").trim())
				: 0;
			if (tot > bestTotal) {
				bestTotal = tot;
				bestCard = dev;
			}
		}
		if (bestCard) {
			const usedBytes = Number(fs.readFileSync(path.join(bestCard, "mem_info_vram_used"), "utf8").trim());
			let edgeTempC = 0;
			let vramTempC = 0;
			const hmRoot = path.join(bestCard, "hwmon");
			if (fs.existsSync(hmRoot)) {
				const hm = fs.readdirSync(hmRoot)[0];
				if (hm) {
					const hmDir = path.join(hmRoot, hm);
					if (fs.existsSync(path.join(hmDir, "temp1_input"))) {
						edgeTempC = Number(fs.readFileSync(path.join(hmDir, "temp1_input"), "utf8").trim()) / 1000;
					}
					if (fs.existsSync(path.join(hmDir, "temp3_input"))) {
						vramTempC = Number(fs.readFileSync(path.join(hmDir, "temp3_input"), "utf8").trim()) / 1000;
					}
				}
			}
			return {
				usedVramMb: Math.round(usedBytes / (1024 * 1024)),
				edgeTempC,
				vramTempC,
			};
		}
	} catch {
		// fallback to amd-smi
	}

	const res = spawnSync("amd-smi", ["metric", "-g", "0", "--json"], {
		encoding: "utf8",
		timeout: 5_000,
	});
	if (res.status === 0 && res.stdout) {
		try {
			const parsed = JSON.parse(res.stdout);
			const g0 = parsed?.gpu_data?.[0];
			const used = Number(g0?.mem_usage?.used_vram?.value ?? 0);
			const edge = Number(g0?.temperature?.edge?.value ?? 0);
			const memT = Number(g0?.temperature?.mem?.value ?? 0);
			return { usedVramMb: used, edgeTempC: edge, vramTempC: memT };
		} catch {
			// ignore
		}
	}
	return { usedVramMb: 0, edgeTempC: 0, vramTempC: 0 };
}
