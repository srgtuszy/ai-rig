import * as fs from "node:fs";
import * as path from "node:path";

export interface NodeHardwareSample {
	timestamp_ms: number;
	gpu: {
		card_name: string;
		busy_pct: number;
		vram_used_mb: number;
		vram_total_mb: number;
		gtt_used_mb: number;
		gtt_total_mb: number;
		sclk_mhz: number;
		mclk_mhz: number;
		power_w: number;
		edge_temp_c: number;
		vram_temp_c: number;
	};
	cores: Array<{
		core_id: number;
		busy_pct: number;
		irq_pct: number;
		iowait_pct: number;
	}>;
	mem: {
		mem_total_mb: number;
		mem_available_mb: number;
		swap_used_mb: number;
		proc_rss_mb: number;
		proc_swap_kb: number;
	};
	nvme: Array<{
		dev: string;
		read_mb_s: number;
		write_mb_s: number;
		read_iops: number;
		in_flight: number;
	}>;
}

function readNum(filePath: string): number {
	try {
		return Number(fs.readFileSync(filePath, "utf8").trim()) || 0;
	} catch {
		return 0;
	}
}

export class ControlPlaneSysfsSampler {
	private gpuDir: string | null = null;
	private hwmonDir: string | null = null;
	private cardName = "AMD Radeon AI PRO R9700";
	private prevCpu: Array<{ total: number; idle: number; iowait: number; irq: number }> = [];
	private prevDisk: Map<string, { reads: number; rsec: number; wsec: number }> = new Map();
	private prevTs = Date.now();

	constructor() {
		this.discoverGpu();
		this.sample();
	}

	private discoverGpu(): void {
		const drm = "/sys/class/drm";
		if (!fs.existsSync(drm)) return;
		let bestVram = 0;
		for (const ent of fs.readdirSync(drm)) {
			if (!/^card\d+$/.test(ent)) continue;
			const dev = path.join(drm, ent, "device");
			try {
				const vendor = fs.readFileSync(path.join(dev, "vendor"), "utf8").trim().toLowerCase();
				if (vendor !== "0x1002") continue;
				const vram = readNum(path.join(dev, "mem_info_vram_total"));
				if (vram > bestVram) {
					bestVram = vram;
					this.gpuDir = dev;
					const hmRoot = path.join(dev, "hwmon");
					if (fs.existsSync(hmRoot)) {
						const hm = fs.readdirSync(hmRoot)[0];
						if (hm) this.hwmonDir = path.join(hmRoot, hm);
					}
				}
			} catch {
				// ignore
			}
		}
	}

	public sample(): NodeHardwareSample {
		const now = Date.now();
		const dtS = Math.max(0.05, (now - this.prevTs) / 1000);
		this.prevTs = now;

		const gpu = {
			card_name: this.cardName,
			busy_pct: this.gpuDir ? readNum(path.join(this.gpuDir, "gpu_busy_percent")) : 0,
			vram_used_mb: this.gpuDir ? Math.round(readNum(path.join(this.gpuDir, "mem_info_vram_used")) / 1048576) : 0,
			vram_total_mb: this.gpuDir ? Math.round(readNum(path.join(this.gpuDir, "mem_info_vram_total")) / 1048576) : 32624,
			gtt_used_mb: this.gpuDir ? Math.round(readNum(path.join(this.gpuDir, "mem_info_gtt_used")) / 1048576) : 0,
			gtt_total_mb: this.gpuDir ? Math.round(readNum(path.join(this.gpuDir, "mem_info_gtt_total")) / 1048576) : 55296,
			sclk_mhz: this.hwmonDir ? Math.round(readNum(path.join(this.hwmonDir, "freq1_input")) / 1e6) : 0,
			mclk_mhz: this.hwmonDir ? Math.round(readNum(path.join(this.hwmonDir, "freq2_input")) / 1e6) : 0,
			power_w: this.hwmonDir
				? Number(((readNum(path.join(this.hwmonDir, "power1_average")) || readNum(path.join(this.hwmonDir, "power1_input"))) / 1e6).toFixed(1))
				: 0,
			edge_temp_c: this.hwmonDir ? Number((readNum(path.join(this.hwmonDir, "temp1_input")) / 1000).toFixed(1)) : 0,
			vram_temp_c: this.hwmonDir ? Number((readNum(path.join(this.hwmonDir, "temp3_input")) / 1000).toFixed(1)) : 0,
		};

		const cores: NodeHardwareSample["cores"] = [];
		try {
			const statLines = fs.readFileSync("/proc/stat", "utf8").split("\n");
			const nextCpu: typeof this.prevCpu = [];
			for (const line of statLines) {
				const m = line.match(/^cpu(\d+)\s+(.+)/);
				if (!m) continue;
				const cid = Number(m[1]);
				const cols = m[2].trim().split(/\s+/).map(Number);
				const user = cols[0] || 0;
				const nice = cols[1] || 0;
				const sys = cols[2] || 0;
				const idle = cols[3] || 0;
				const iowait = cols[4] || 0;
				const irq = (cols[5] || 0) + (cols[6] || 0);
				const steal = cols[7] || 0;
				const total = user + nice + sys + idle + iowait + irq + steal;
				const prev = this.prevCpu[cid];
				nextCpu[cid] = { total, idle, iowait, irq };
				if (!prev || total <= prev.total) {
					cores.push({ core_id: cid, busy_pct: 0, irq_pct: 0, iowait_pct: 0 });
				} else {
					const dt = total - prev.total;
					const didle = idle - prev.idle;
					const diow = Math.max(0, iowait - prev.iowait);
					const dirq = Math.max(0, irq - prev.irq);
					const dbusy = Math.max(0, dt - didle - diow);
					cores.push({
						core_id: cid,
						busy_pct: Number(((dbusy / dt) * 100).toFixed(1)),
						irq_pct: Number(((dirq / dt) * 100).toFixed(1)),
						iowait_pct: Number(((diow / dt) * 100).toFixed(1)),
					});
				}
			}
			this.prevCpu = nextCpu;
		} catch {
			// ignore
		}

		const mem = {
			mem_total_mb: 64891,
			mem_available_mb: 0,
			swap_used_mb: 0,
			proc_rss_mb: 0,
			proc_swap_kb: 0,
		};
		try {
			const mi = fs.readFileSync("/proc/meminfo", "utf8");
			let swapTot = 0;
			let swapFree = 0;
			for (const line of mi.split("\n")) {
				if (line.startsWith("MemTotal:")) mem.mem_total_mb = Math.round((Number(line.split(/\s+/)[1]) || 0) / 1024);
				else if (line.startsWith("MemAvailable:")) {
					mem.mem_available_mb = Math.round((Number(line.split(/\s+/)[1]) || 0) / 1024);
				} else if (line.startsWith("SwapTotal:")) swapTot = Number(line.split(/\s+/)[1]) || 0;
				else if (line.startsWith("SwapFree:")) swapFree = Number(line.split(/\s+/)[1]) || 0;
			}
			mem.swap_used_mb = Math.round(Math.max(0, swapTot - swapFree) / 1024);
		} catch {
			// ignore
		}

		const nvme: NodeHardwareSample["nvme"] = [];
		try {
			const ds = fs.readFileSync("/proc/diskstats", "utf8").split("\n");
			for (const line of ds) {
				const cols = line.trim().split(/\s+/);
				if (cols.length < 14) continue;
				const dev = cols[2];
				if (!/^nvme\d+n\d+$/.test(dev)) continue;
				const reads = Number(cols[3]) || 0;
				const rsec = Number(cols[5]) || 0;
				const wsec = Number(cols[9]) || 0;
				const inflight = Number(cols[11]) || 0;
				const prev = this.prevDisk.get(dev);
				this.prevDisk.set(dev, { reads, rsec, wsec });
				nvme.push({
					dev,
					read_mb_s: prev ? Number((((Math.max(0, rsec - prev.rsec) * 512) / 1048576) / dtS).toFixed(1)) : 0,
					write_mb_s: prev ? Number((((Math.max(0, wsec - prev.wsec) * 512) / 1048576) / dtS).toFixed(1)) : 0,
					read_iops: prev ? Math.round(Math.max(0, reads - prev.reads) / dtS) : 0,
					in_flight: inflight,
				});
			}
		} catch {
			// ignore
		}

		return { timestamp_ms: now, gpu, cores, mem, nvme };
	}
}
