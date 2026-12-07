use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type JobFn<'a> = &'a (dyn Fn(usize) + Sync);

const SPIN_ITERS: usize = 30_000_000;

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

    /// Execute `f(item_idx)` across all `total_items` using pinned worker threads PLUS the calling core.
    pub fn dispatch<F>(&self, total_items: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        if total_items == 1 || self.shared.n_workers == 0 {
            for i in 0..total_items {
                f(i);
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
        loop {
            let idx = self.shared.next_item.fetch_add(1, Ordering::Relaxed);
            if idx >= total_items {
                break;
            }
            f(idx);
        }

        while self.shared.finished_workers.load(Ordering::Acquire) < self.shared.n_workers {
            std::hint::spin_loop();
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
                let total = self.shared.total_items.load(Ordering::Relaxed);
                loop {
                    let idx = self.shared.next_item.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    (self.worker_fn)(idx);
                }
                while self.shared.finished_workers.load(Ordering::Acquire) < self.shared.n_workers {
                    std::hint::spin_loop();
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

fn worker_loop(shared: Arc<Shared>, _worker_idx: usize) {
    let mut seen_epoch = 0usize;
    loop {
        let mut spins = 0usize;
        loop {
            let cur_epoch = shared.epoch.load(Ordering::Acquire);
            if cur_epoch != seen_epoch {
                seen_epoch = cur_epoch;
                break;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins >= SPIN_ITERS {
                shared.parked_workers.fetch_add(1, Ordering::SeqCst);
                let mut guard = shared.park_lock.lock().unwrap();
                while shared.epoch.load(Ordering::SeqCst) == seen_epoch
                    && !shared.shutdown.load(Ordering::SeqCst)
                {
                    guard = shared.cv.wait(guard).unwrap();
                }
                drop(guard);
                shared.parked_workers.fetch_sub(1, Ordering::SeqCst);
                spins = 0;
            } else {
                std::hint::spin_loop();
            }
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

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
