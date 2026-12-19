use airig_trace::{CoreUtilization, mono_now_ns, trace_enabled};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type JobFn<'a> = &'a (dyn Fn(usize) + Sync);

const SPIN_ITERS: usize = 30_000_000;

#[repr(align(64))]
struct AlignedWorkerTelemetry {
    cpu_id: usize,
    busy_ns: AtomicU64,
    spin_idle_ns: AtomicU64,
    barrier_skew_ns: AtomicU64,
    parked_ns: AtomicU64,
    items_done: AtomicU64,
}

impl AlignedWorkerTelemetry {
    fn new(cpu_id: usize) -> Self {
        Self {
            cpu_id,
            busy_ns: AtomicU64::new(0),
            spin_idle_ns: AtomicU64::new(0),
            barrier_skew_ns: AtomicU64::new(0),
            parked_ns: AtomicU64::new(0),
            items_done: AtomicU64::new(0),
        }
    }
}

struct Shared {
    epoch: AtomicUsize,
    total_items: AtomicUsize,
    job_ptr: AtomicUsize,
    job_meta: AtomicUsize,
    next_item: AtomicUsize,
    finished_workers: AtomicUsize,
    parked_workers: AtomicUsize,
    shutdown: AtomicBool,
    park_lock: Mutex<()>,
    cv: Condvar,
    n_workers: usize,
    // Slot 0 = Host Core 0 participant; slots 1..=n_workers = pinned workers.
    worker_telem: Vec<AlignedWorkerTelemetry>,
}

/// Persistent lock-free spin-then-park worker pool pinned to physical Zen 4 cores (`1..=7`),
/// while the calling host thread (`core 0`) participates directly for full 8-core utilization.
pub struct PinnedPool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    pinned_cores: Vec<usize>,
    any_pinned: Arc<AtomicBool>,
}

impl PinnedPool {
    pub fn new(cores: &[usize]) -> Self {
        let cores_vec: Vec<usize> = if cores.is_empty() {
            vec![1, 2, 3, 4, 5, 6, 7]
        } else {
            cores.to_vec()
        };
        let n_workers = cores_vec.len();
        let any_pinned = Arc::new(AtomicBool::new(false));
        let mut worker_telem = Vec::with_capacity(n_workers + 1);
        worker_telem.push(AlignedWorkerTelemetry::new(0));
        for &cid in &cores_vec {
            worker_telem.push(AlignedWorkerTelemetry::new(cid));
        }
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            total_items: AtomicUsize::new(0),
            job_ptr: AtomicUsize::new(0),
            job_meta: AtomicUsize::new(0),
            next_item: AtomicUsize::new(0),
            finished_workers: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            park_lock: Mutex::new(()),
            cv: Condvar::new(),
            n_workers,
            worker_telem,
        });

        let mut threads = Vec::with_capacity(n_workers);
        for (worker_idx, &cpu_id) in cores_vec.iter().enumerate() {
            let s = Arc::clone(&shared);
            let pinned_flag = Arc::clone(&any_pinned);
            let handle = thread::Builder::new()
                .name(format!("airig-cpu-{cpu_id}"))
                .spawn(move || {
                    if pin_current_thread(cpu_id) {
                        pinned_flag.store(true, Ordering::Relaxed);
                    }
                    worker_loop(s, worker_idx);
                })
                .expect("spawn airig-cpu worker thread");
            threads.push(handle);
        }

        Self {
            shared,
            threads,
            pinned_cores: cores_vec,
            any_pinned,
        }
    }

    pub fn default_ryzen7700() -> Self {
        Self::new(&[1, 2, 3, 4, 5, 6, 7])
    }

    pub fn num_workers(&self) -> usize {
        self.shared.n_workers
    }

    pub fn pinned_cores(&self) -> &[usize] {
        &self.pinned_cores
    }

    pub fn any_pinned(&self) -> bool {
        self.any_pinned.load(Ordering::Relaxed)
    }

    pub fn snapshot_core_counters(&self) -> Vec<CoreUtilization> {
        self.shared
            .worker_telem
            .iter()
            .map(|w| CoreUtilization {
                core_id: w.cpu_id as u8,
                busy_ns: w.busy_ns.load(Ordering::Relaxed),
                spin_idle_ns: w.spin_idle_ns.load(Ordering::Relaxed),
                barrier_skew_ns: w.barrier_skew_ns.load(Ordering::Relaxed),
                parked_ns: w.parked_ns.load(Ordering::Relaxed),
                items_done: w.items_done.load(Ordering::Relaxed),
                est_bytes_read: 0,
            })
            .collect()
    }

    /// Execute `f(item_idx)` across all `total_items` using pinned worker threads PLUS the calling core.
    pub fn dispatch<F>(&self, total_items: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        if total_items == 1 || self.shared.n_workers == 0 {
            let prof = trace_enabled();
            let t0 = if prof { mono_now_ns() } else { 0 };
            for i in 0..total_items {
                f(i);
            }
            if prof {
                let hw = &self.shared.worker_telem[0];
                hw.busy_ns
                    .fetch_add(mono_now_ns().saturating_sub(t0), Ordering::Relaxed);
                hw.items_done
                    .fetch_add(total_items as u64, Ordering::Relaxed);
            }
            return;
        }

        let job: JobFn<'_> = &f;
        let (ptr, meta): (usize, usize) = unsafe { std::mem::transmute(job) };

        self.shared.total_items.store(total_items, Ordering::Relaxed);
        self.shared.job_ptr.store(ptr, Ordering::Relaxed);
        self.shared.job_meta.store(meta, Ordering::Relaxed);
        self.shared.next_item.store(0, Ordering::Relaxed);
        self.shared.finished_workers.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);

        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.park_lock.lock().unwrap();
            self.shared.cv.notify_all();
        }

        // Host thread participates directly so all 8 Zen 4 physical cores compute together.
        let prof = trace_enabled();
        let t_host_work = if prof { mono_now_ns() } else { 0 };
        let mut host_items = 0u64;
        loop {
            let idx = self.shared.next_item.fetch_add(1, Ordering::Relaxed);
            if idx >= total_items {
                break;
            }
            f(idx);
            host_items += 1;
        }
        let t_host_done = if prof { mono_now_ns() } else { 0 };

        while self.shared.finished_workers.load(Ordering::Acquire) < self.shared.n_workers {
            std::hint::spin_loop();
        }
        if prof {
            let t_join_done = mono_now_ns();
            let hw = &self.shared.worker_telem[0];
            hw.busy_ns
                .fetch_add(t_host_done.saturating_sub(t_host_work), Ordering::Relaxed);
            hw.barrier_skew_ns
                .fetch_add(t_join_done.saturating_sub(t_host_done), Ordering::Relaxed);
            if host_items > 0 {
                hw.items_done.fetch_add(host_items, Ordering::Relaxed);
            }
        }

        self.shared.total_items.store(0, Ordering::Relaxed);
        self.shared.job_ptr.store(0, Ordering::Relaxed);
        self.shared.job_meta.store(0, Ordering::Relaxed);
    }

    /// Launch `worker_fn(item_idx)` across the pinned worker threads while `Core 0` concurrently
    /// executes `host_fn()`, then steal any leftover items on `Core 0` and join all workers.
    /// `host_fn` must NOT re-enter `dispatch` or `run_while_host`.
    pub fn run_while_host<W, H, R>(&self, total_items: usize, worker_fn: W, host_fn: H) -> R
    where
        W: Fn(usize) + Sync,
        H: FnOnce() -> R,
    {
        if total_items == 0 || self.shared.n_workers == 0 {
            let res = host_fn();
            for i in 0..total_items {
                worker_fn(i);
            }
            return res;
        }

        struct JoinGuard<'a, F: Fn(usize) + Sync> {
            shared: &'a Shared,
            worker_fn: &'a F,
        }
        impl<F: Fn(usize) + Sync> Drop for JoinGuard<'_, F> {
            fn drop(&mut self) {
                let prof = trace_enabled();
                let t_steal = if prof { mono_now_ns() } else { 0 };
                let mut stolen = 0u64;
                let total = self.shared.total_items.load(Ordering::Relaxed);
                loop {
                    let idx = self.shared.next_item.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    (self.worker_fn)(idx);
                    stolen += 1;
                }
                let t_steal_done = if prof { mono_now_ns() } else { 0 };
                while self.shared.finished_workers.load(Ordering::Acquire) < self.shared.n_workers {
                    std::hint::spin_loop();
                }
                if prof {
                    let t_join_done = mono_now_ns();
                    let hw = &self.shared.worker_telem[0];
                    hw.busy_ns
                        .fetch_add(t_steal_done.saturating_sub(t_steal), Ordering::Relaxed);
                    hw.barrier_skew_ns
                        .fetch_add(t_join_done.saturating_sub(t_steal_done), Ordering::Relaxed);
                    if stolen > 0 {
                        hw.items_done.fetch_add(stolen, Ordering::Relaxed);
                    }
                }
                self.shared.total_items.store(0, Ordering::Relaxed);
                self.shared.job_ptr.store(0, Ordering::Relaxed);
                self.shared.job_meta.store(0, Ordering::Relaxed);
            }
        }

        let job: JobFn<'_> = &worker_fn;
        let (ptr, meta): (usize, usize) = unsafe { std::mem::transmute(job) };

        self.shared.total_items.store(total_items, Ordering::Relaxed);
        self.shared.job_ptr.store(ptr, Ordering::Relaxed);
        self.shared.job_meta.store(meta, Ordering::Relaxed);
        self.shared.next_item.store(0, Ordering::Relaxed);
        self.shared.finished_workers.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);

        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.park_lock.lock().unwrap();
            self.shared.cv.notify_all();
        }

        let _join = JoinGuard {
            shared: &self.shared,
            worker_fn: &worker_fn,
        };
        let res = host_fn();
        drop(_join);
        res
    }
}

impl Drop for PinnedPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        {
            let _guard = self.shared.park_lock.lock().unwrap();
            self.shared.cv.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(shared: Arc<Shared>, worker_idx: usize) {
    let mut seen_epoch = 0usize;
    let telem_slot = worker_idx + 1;
    loop {
        let mut spins = 0usize;
        let prof_wait = trace_enabled();
        let mut t_spin_start = if prof_wait { mono_now_ns() } else { 0 };
        loop {
            let cur_epoch = shared.epoch.load(Ordering::Acquire);
            if cur_epoch != seen_epoch {
                if prof_wait && t_spin_start > 0 {
                    let now = mono_now_ns();
                    shared.worker_telem[telem_slot]
                        .spin_idle_ns
                        .fetch_add(now.saturating_sub(t_spin_start), Ordering::Relaxed);
                }
                seen_epoch = cur_epoch;
                break;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins >= SPIN_ITERS {
                if prof_wait && t_spin_start > 0 {
                    let now = mono_now_ns();
                    shared.worker_telem[telem_slot]
                        .spin_idle_ns
                        .fetch_add(now.saturating_sub(t_spin_start), Ordering::Relaxed);
                }
                let t_park_start = if prof_wait { mono_now_ns() } else { 0 };
                shared.parked_workers.fetch_add(1, Ordering::SeqCst);
                let mut guard = shared.park_lock.lock().unwrap();
                while shared.epoch.load(Ordering::SeqCst) == seen_epoch
                    && !shared.shutdown.load(Ordering::SeqCst)
                {
                    guard = shared.cv.wait(guard).unwrap();
                }
                drop(guard);
                shared.parked_workers.fetch_sub(1, Ordering::SeqCst);
                if prof_wait && t_park_start > 0 {
                    let now = mono_now_ns();
                    shared.worker_telem[telem_slot]
                        .parked_ns
                        .fetch_add(now.saturating_sub(t_park_start), Ordering::Relaxed);
                    t_spin_start = now;
                }
                spins = 0;
            } else {
                std::hint::spin_loop();
            }
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

        let prof = trace_enabled();
        let t_work_start = if prof { mono_now_ns() } else { 0 };
        let mut local_items = 0u64;
        let total_items = shared.total_items.load(Ordering::Relaxed);
        let ptr = shared.job_ptr.load(Ordering::Relaxed);
        let meta = shared.job_meta.load(Ordering::Relaxed);
        if total_items > 0 && ptr != 0 {
            let f: JobFn<'_> = unsafe { std::mem::transmute((ptr, meta)) };
            loop {
                let idx = shared.next_item.fetch_add(1, Ordering::Relaxed);
                if idx >= total_items {
                    break;
                }
                f(idx);
                local_items += 1;
            }
        }
        if prof {
            let t_work_end = mono_now_ns();
            let wt = &shared.worker_telem[telem_slot];
            wt.busy_ns
                .fetch_add(t_work_end.saturating_sub(t_work_start), Ordering::Relaxed);
            if local_items > 0 {
                wt.items_done.fetch_add(local_items, Ordering::Relaxed);
            }
        }

        shared.finished_workers.fetch_add(1, Ordering::Release);
    }
}

/// Pin the engine host dispatch thread strictly to logical CPU 0 during small-batch decode
/// (leaving CPU 8 for GPU MSI IRQ and physical cores 1..=7 for `PinnedPool` AVX-512 workers).
pub fn pin_host_dispatch_thread() -> bool {
    pin_current_thread(0)
}

/// Restore full logical CPU affinity (`0..16`) during large-chunk prefill so `ColdMoeGpu` `host_fn`
/// packing does not contend with Core 0's SMT sibling (`CPU 8` GPU MSI IRQ).
pub fn unpin_host_dispatch_thread() -> bool {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for c in 0..16 {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

fn pin_current_thread(cpu_id: usize) -> bool {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if cpu_id < libc::CPU_SETSIZE as usize {
            libc::CPU_SET(cpu_id, &mut set);
            if cpu_id > 0 && cpu_id < 8 && cpu_id + 8 < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu_id + 8, &mut set);
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        } else {
            false
        }
    }
}
