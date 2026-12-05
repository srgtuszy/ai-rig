use airig_hip::{HipContext, HipStream};
use airig_scheduler::SwarmStatePool;

#[test]
fn test_cow_radix_kv_and_gdn_fork_sub_ms() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();

    // Full Qwen4Exp dimension shape: 12 attn layers, 2 KV heads, 256 dim, 36 GDN layers (48*128*128 + 3*10240)
    let mut pool = SwarmStatePool::alloc(
        512,
        16,
        12,
        2,
        256,
        36,
        48 * 128 * 128,
        3 * 10240,
        9 * 10240,
        4,
    )
    .expect("alloc state pool on R9700");
    println!(
        "SwarmStatePool (512 pages x 16 tok, 4 GDN slots) VRAM = {:.1} MiB",
        pool.total_vram_bytes() as f64 / (1024.0 * 1024.0)
    );

    pool.create_session("leader", &stream).unwrap();
    let tokens: Vec<u32> = (100..120).collect(); // 20 tokens -> 1 full page + 4 tail tokens
    let (pids, poffs, start) = pool.prepare_append("leader", &tokens, &stream).unwrap();
    assert_eq!(start, 0);
    assert_eq!(pids.len(), 20);
    assert_eq!(poffs[16], 0);
    assert_eq!(pool.used_pages(), 2);

    // Warm fork once + measure second fork latency on R9700!
    let us1 = pool.fork_session("leader", "worker-a", &stream).unwrap();
    let us2 = pool.fork_session("leader", "worker-b", &stream).unwrap();
    println!("CoW KV + GDN/PLE fork latency on R9700: fork1={us1} us, fork2={us2} us");
    assert!(us2 < 2000, "Fork exceeded expected sub-ms target: {us2} us");

    // Mutate worker-a -> CoW triggers copy of shared partial tail page only (pages: 2 -> 3 total!)
    let (w_pids, _, w_start) = pool.prepare_append("worker-a", &[999, 1000], &stream).unwrap();
    assert_eq!(w_start, 20);
    assert_eq!(w_pids.len(), 2);
    assert_eq!(pool.used_pages(), 3, "Tail page CoW did not isolate worker page");
    assert_ne!(
        pool.get_session("leader").unwrap().kv_pages[1],
        pool.get_session("worker-a").unwrap().kv_pages[1]
    );
    assert_eq!(
        pool.get_session("leader").unwrap().kv_pages[0],
        pool.get_session("worker-a").unwrap().kv_pages[0]
    );

    // Test rollback_tail releasing tail page cleanly (`22` -> `15` drops page 1)
    pool.rollback_tail("worker-a", 7);
    assert_eq!(pool.get_session("worker-a").unwrap().tokens.len(), 15);
    assert_eq!(pool.get_session("worker-a").unwrap().kv_pages.len(), 1);
    assert_eq!(pool.used_pages(), 2);

    // Test MTP KV CoW append + fork + truncate_mtp_kv
    let (mp0, moff0, ms0) = pool.prepare_mtp_append("leader", 20, &stream).unwrap();
    assert_eq!((ms0, mp0.len(), moff0[16]), (0, 20, 0));
    pool.fork_session("leader", "worker-mtp", &stream).unwrap();
    let (mp1, _, ms1) = pool.prepare_mtp_append("worker-mtp", 2, &stream).unwrap();
    assert_eq!((ms1, mp1.len()), (20, 2));
    assert_ne!(
        pool.get_session("leader").unwrap().mtp_kv_pages[1],
        pool.get_session("worker-mtp").unwrap().mtp_kv_pages[1]
    );
    pool.truncate_mtp_kv("worker-mtp", 15);
    assert_eq!(pool.get_session("worker-mtp").unwrap().mtp_seq_len, 15);
    assert_eq!(pool.get_session("worker-mtp").unwrap().mtp_kv_pages.len(), 1);

    let _ = ctx;
}
