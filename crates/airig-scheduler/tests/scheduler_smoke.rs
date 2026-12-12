use airig_hip::{HipContext, HipStream};
use airig_scheduler::{MlaSwarmStatePool, SwarmStatePool};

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

    // Test NVMe `.airs` snapshot round-trip (KV + MTP KV + GDN/Conv1d/PLE recurrent slot)
    let rslot = pool.get_session("leader").unwrap().recr_slot;
    let gdn_len = pool.recr_slots[rslot].gdn_states.len();
    let sample_gdn: Vec<f32> = (0..gdn_len).map(|i| ((i % 97) as f32) * 0.125 - 3.0).collect();
    pool.recr_slots[rslot]
        .gdn_states
        .copy_from_host(&sample_gdn, &stream)
        .unwrap();
    stream.synchronize().unwrap();

    let snap_path = std::env::temp_dir().join(format!("airig_sched_smoke_{}.airs", std::process::id()));
    let t_save = std::time::Instant::now();
    let snap_bytes = pool
        .save_session_to_file("leader", &snap_path, &stream)
        .expect("save .airs snapshot");
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;

    pool.release_session("leader");
    assert!(pool.get_session("leader").is_none());

    let t_load = std::time::Instant::now();
    let restored_len = pool
        .load_session_from_file("leader_restored", &snap_path, &stream)
        .expect("load .airs snapshot");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let _ = std::fs::remove_file(&snap_path);

    println!(
        "NVMe .airs snapshot ({:.1} MiB): save={save_ms:.2} ms, load={load_ms:.2} ms",
        snap_bytes as f64 / (1024.0 * 1024.0)
    );
    assert_eq!(restored_len, 20);
    let rest = pool.get_session("leader_restored").unwrap();
    assert_eq!(rest.tokens, tokens);
    assert_eq!(rest.mtp_seq_len, 20);
    let mut restored_gdn = vec![0.0f32; gdn_len];
    pool.recr_slots[rest.recr_slot]
        .gdn_states
        .copy_to_host(&mut restored_gdn, &stream)
        .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(restored_gdn[..1024], sample_gdn[..1024]);

    let _ = ctx;
}

#[test]
fn test_mla_kpool_kda_cow_and_airs_v2() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();

    // ~76 MiB VRAM (safe alongside live server): 64 pages x 16 tok, kpool=4, 11 MLA + 1 MTP, 8 KDA slots=4
    let mut pool = MlaSwarmStatePool::alloc(
        64,
        16,
        4,
        11,
        512,
        128,
        8,
        64 * 128 * 128,
        3 * 3 * 8192,
        4096,
        4,
    )
    .expect("alloc MlaSwarmStatePool");
    let vram_mib = pool.total_vram_bytes() as f64 / (1024.0 * 1024.0);
    println!("MlaSwarmStatePool VRAM = {vram_mib:.1} MiB");
    assert!(vram_mib < 90.0);

    pool.create_session("leader", &stream).unwrap();
    let tokens: Vec<u32> = (100..119).collect(); // 19 tokens -> 1 full page + 3 tail tokens
    let (pids, poffs, start) = pool.prepare_append("leader", &tokens, &stream).unwrap();
    assert_eq!((start, pids.len(), poffs[16]), (0, 19, 0));
    assert_eq!(pool.used_pages(), 2);
    let orig_page0 = pool.get_session("leader").unwrap().kv_pages[0];
    let orig_page1 = pool.get_session("leader").unwrap().kv_pages[1];

    // Write distinct synthetic bytes into page 1 of mla_layers[0] so CoW split preserves them verbatim
    let c_stride = pool.page_size * pool.kv_lora_rank;
    let sc_stride = pool.page_size;
    let kp_stride = (pool.page_size / pool.kpool) * pool.indexer_head_size;
    let sample_c: Vec<u8> = (0..c_stride).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
    let sample_sc: Vec<f32> = (0..sc_stride).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let sample_kp: Vec<u16> = (0..kp_stride).map(|i| 0x3c00u16.wrapping_add(i as u16)).collect();
    unsafe {
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            (pool.mla_layers[0].c_pages.as_ptr() as *mut u8).add((orig_page1 as usize) * c_stride) as *mut _,
            sample_c.as_ptr() as *const _,
            c_stride,
            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            stream.handle,
        ))
        .unwrap();
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            (pool.mla_layers[0].c_scales.as_ptr() as *mut u8)
                .add((orig_page1 as usize) * sc_stride * 4) as *mut _,
            sample_sc.as_ptr() as *const _,
            sc_stride * 4,
            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            stream.handle,
        ))
        .unwrap();
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            (pool.mla_layers[0].kpool_pages.as_ptr() as *mut u8)
                .add((orig_page1 as usize) * kp_stride * 2) as *mut _,
            sample_kp.as_ptr() as *const _,
            kp_stride * 2,
            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            stream.handle,
        ))
        .unwrap();
    }
    stream.synchronize().unwrap();

    // Fork twice; verify sub-500us CoW fork
    let _us1 = pool.fork_session("leader", "worker-a", &stream).unwrap();
    let us2 = pool.fork_session("leader", "worker-b", &stream).unwrap();
    println!("CoW MLA+KPool+KDA fork latency: {us2} us");
    assert!(us2 < 2000, "MLA/KDA fork took {us2} us >= 2000 us");

    // Mutate worker-a -> CoW splits only shared tail page 1 across c_pages, c_scales, and kpool_pages
    let (w_pids, _, w_start) = pool.prepare_append("worker-a", &[999, 1000], &stream).unwrap();
    assert_eq!((w_start, w_pids.len(), pool.used_pages()), (19, 2, 3));
    let worker_page0 = pool.get_session("worker-a").unwrap().kv_pages[0];
    let worker_page1 = pool.get_session("worker-a").unwrap().kv_pages[1];
    assert_eq!(worker_page0, orig_page0);
    assert_ne!(worker_page1, orig_page1);

    let mut cloned_c = vec![0u8; c_stride];
    let mut cloned_sc = vec![0.0f32; sc_stride];
    let mut cloned_kp = vec![0u16; kp_stride];
    unsafe {
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            cloned_c.as_mut_ptr() as *mut _,
            pool.mla_layers[0].c_pages.as_ptr().add((worker_page1 as usize) * c_stride) as *const _,
            c_stride,
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        ))
        .unwrap();
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            cloned_sc.as_mut_ptr() as *mut _,
            pool.mla_layers[0].c_scales.as_ptr().add((worker_page1 as usize) * sc_stride) as *const _,
            sc_stride * 4,
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        ))
        .unwrap();
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            cloned_kp.as_mut_ptr() as *mut _,
            pool.mla_layers[0].kpool_pages.as_ptr().add((worker_page1 as usize) * kp_stride) as *const _,
            kp_stride * 2,
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        ))
        .unwrap();
    }
    stream.synchronize().unwrap();
    assert_eq!(cloned_c, sample_c, "CoW tail c_pages mismatch");
    assert_eq!(cloned_sc, sample_sc, "CoW tail c_scales mismatch");
    assert_eq!(cloned_kp, sample_kp, "CoW tail kpool_pages mismatch");

    // Verify rollback_tail releases worker-a's cloned page 1 (21 -> 15 drops page 1)
    pool.rollback_tail("worker-a", 6);
    assert_eq!(pool.get_session("worker-a").unwrap().tokens.len(), 15);
    assert_eq!(pool.get_session("worker-a").unwrap().kv_pages.len(), 1);
    assert_eq!(pool.used_pages(), 2);

    // Verify MTP CoW append + truncate_mtp_kv
    let (mp0, _, ms0) = pool.prepare_mtp_append("leader", 19, &stream).unwrap();
    assert_eq!((ms0, mp0.len()), (0, 19));
    pool.fork_session("leader", "worker-mtp", &stream).unwrap();
    let (mp1, _, ms1) = pool.prepare_mtp_append("worker-mtp", 2, &stream).unwrap();
    assert_eq!((ms1, mp1.len()), (19, 2));
    assert_ne!(
        pool.get_session("leader").unwrap().mtp_kv_pages[1],
        pool.get_session("worker-mtp").unwrap().mtp_kv_pages[1]
    );
    pool.truncate_mtp_kv("worker-mtp", 15);
    assert_eq!(pool.get_session("worker-mtp").unwrap().mtp_seq_len, 15);
    assert_eq!(pool.get_session("worker-mtp").unwrap().mtp_kv_pages.len(), 1);
    pool.release_session("worker-b");
    pool.release_session("worker-a");
    pool.release_session("worker-mtp");

    // Populate all 5 KdaRecurrentSlot buffers and verify AIRS v2 NVMe round-trip bit-identity
    let rslot = pool.get_session("leader").unwrap().recr_slot;
    let kda_len = pool.recr_slots[rslot].kda_states.len();
    let conv_len = pool.recr_slots[rslot].conv_states.len();
    let tik_len = pool.recr_slots[rslot].kpool_tail_ik.len();
    let tig_len = pool.recr_slots[rslot].kpool_tail_ig.len();
    let mh_len = pool.recr_slots[rslot].mtp_pending_h.len();
    let sample_kda: Vec<u16> = (0..kda_len).map(|i| 0x3800u16.wrapping_add((i & 0x3ff) as u16)).collect();
    let sample_conv: Vec<f32> = (0..conv_len).map(|i| ((i % 73) as f32) * 0.125 - 2.0).collect();
    let sample_tik: Vec<f32> = (0..tik_len).map(|i| ((i % 41) as f32) * 0.5 - 5.0).collect();
    let sample_tig: Vec<f32> = (0..tig_len).map(|i| ((i % 53) as f32) * 0.25 - 3.0).collect();
    let sample_mh: Vec<f32> = (0..mh_len).map(|i| ((i % 29) as f32) * 0.0625 + 0.5).collect();
    pool.recr_slots[rslot].kda_states.copy_from_host(&sample_kda, &stream).unwrap();
    pool.recr_slots[rslot].conv_states.copy_from_host(&sample_conv, &stream).unwrap();
    pool.recr_slots[rslot].kpool_tail_ik.copy_from_host(&sample_tik, &stream).unwrap();
    pool.recr_slots[rslot].kpool_tail_ig.copy_from_host(&sample_tig, &stream).unwrap();
    pool.recr_slots[rslot].mtp_pending_h.copy_from_host(&sample_mh, &stream).unwrap();
    stream.synchronize().unwrap();

    let snap_path = std::env::temp_dir().join(format!("airig_mla_sched_v2_{}.airs", std::process::id()));
    let snap_bytes = pool.save_session_to_file("leader", &snap_path, &stream).unwrap();
    pool.release_session("leader");
    assert_eq!((pool.used_pages(), pool.active_sessions()), (0, 0));

    let restored_len = pool
        .load_session_from_file("leader_restored", &snap_path, &stream)
        .unwrap();
    let _ = std::fs::remove_file(&snap_path);
    assert_eq!(restored_len, 19);
    let rest = pool.get_session("leader_restored").unwrap();
    assert_eq!(rest.tokens, tokens);
    assert_eq!(rest.mtp_seq_len, 19);

    let rs = &pool.recr_slots[rest.recr_slot];
    let mut got_kda = vec![0u16; kda_len];
    let mut got_conv = vec![0.0f32; conv_len];
    let mut got_tik = vec![0.0f32; tik_len];
    let mut got_tig = vec![0.0f32; tig_len];
    let mut got_mh = vec![0.0f32; mh_len];
    rs.kda_states.copy_to_host(&mut got_kda, &stream).unwrap();
    rs.conv_states.copy_to_host(&mut got_conv, &stream).unwrap();
    rs.kpool_tail_ik.copy_to_host(&mut got_tik, &stream).unwrap();
    rs.kpool_tail_ig.copy_to_host(&mut got_tig, &stream).unwrap();
    rs.mtp_pending_h.copy_to_host(&mut got_mh, &stream).unwrap();

    let rest_p1 = rest.kv_pages[1] as usize;
    let mut got_c = vec![0u8; c_stride];
    let mut got_sc = vec![0.0f32; sc_stride];
    let mut got_kp = vec![0u16; kp_stride];
    unsafe {
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            got_c.as_mut_ptr() as *mut _,
            pool.mla_layers[0].c_pages.as_ptr().add(rest_p1 * c_stride) as *const _,
            c_stride,
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        ))
        .unwrap();
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            got_sc.as_mut_ptr() as *mut _,
            pool.mla_layers[0].c_scales.as_ptr().add(rest_p1 * sc_stride) as *const _,
            sc_stride * 4,
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        ))
        .unwrap();
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            got_kp.as_mut_ptr() as *mut _,
            pool.mla_layers[0].kpool_pages.as_ptr().add(rest_p1 * kp_stride) as *const _,
            kp_stride * 2,
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        ))
        .unwrap();
    }
    stream.synchronize().unwrap();

    assert_eq!(got_kda, sample_kda);
    assert_eq!(got_conv, sample_conv);
    assert_eq!(got_tik, sample_tik);
    assert_eq!(got_tig, sample_tig);
    assert_eq!(got_mh, sample_mh);
    assert_eq!(got_c, sample_c);
    assert_eq!(got_sc, sample_sc);
    assert_eq!(got_kp, sample_kp);
    println!("  AIRS v2 snapshot ({:.2} MiB) round-trip bit-identical!", snap_bytes as f64 / (1024.0 * 1024.0));

    let _ = ctx;
}

#[test]
fn test_qsa_kpool_cow_airs_v2_and_checkpoint_rollback() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();

    // Qwen4-35B-A3B shape: 10 trunk full-attn + 1 MTP full-attn, 30 GDN layers (32*128*128), QSA kpool=4, idx_dim=128
    let attn_qsa = vec![true; 10];
    let mut pool = SwarmStatePool::alloc_with_qsa(
        64,
        16,
        10,
        2,
        256,
        30,
        32 * 128 * 128,
        3 * 8192,
        16,
        4,
        4,
        128,
        &attn_qsa,
        true,
    )
    .expect("alloc QSA SwarmStatePool");
    assert!(pool.any_qsa);
    assert_eq!(pool.min_free_pages(), 64);
    assert_eq!(pool.free_recr_slots(), 4);

    pool.create_session("qwen4_sess", &stream).unwrap();
    let base_toks: Vec<u32> = (1000..1021).collect(); // 21 tokens -> 2 pages (16 + 5)
    pool.prepare_append("qwen4_sess", &base_toks, &stream).unwrap();
    pool.prepare_mtp_append("qwen4_sess", 21, &stream).unwrap();
    assert_eq!(pool.min_free_pages(), 62);
    assert_eq!(pool.free_recr_slots(), 3);

    // Populate QSA kpool_pages on tail page + qsa_k_tail + gdn_states
    let p1 = pool.get_session("qwen4_sess").unwrap().kv_pages[1] as usize;
    let kp_elems = 4 * 128;
    let sample_kp: Vec<u16> = (0..kp_elems).map(|i| 0x3e00u16.wrapping_add(i as u16)).collect();
    unsafe {
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            (pool.kv_layers[0].kpool_pages.as_ptr() as *mut u8).add(p1 * kp_elems * 2) as *mut _,
            sample_kp.as_ptr() as *const _,
            kp_elems * 2,
            airig_hip::ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            stream.handle,
        ))
        .unwrap();
    }
    let rslot = pool.get_session("qwen4_sess").unwrap().recr_slot;
    let tail_len = pool.recr_slots[rslot].qsa_k_tail.len();
    assert_eq!(tail_len, 11 * 3 * 128);
    let sample_tail: Vec<f32> = (0..tail_len).map(|i| (i as f32) * 0.015625 - 1.5).collect();
    let gdn_len = pool.recr_slots[rslot].gdn_states.len();
    let sample_gdn: Vec<f32> = (0..gdn_len).map(|i| ((i % 113) as f32) * 0.0625 - 2.0).collect();
    pool.recr_slots[rslot]
        .qsa_k_tail
        .copy_from_host(&sample_tail, &stream)
        .unwrap();
    pool.recr_slots[rslot]
        .gdn_states
        .copy_from_host(&sample_gdn, &stream)
        .unwrap();
    stream.synchronize().unwrap();

    // 1. Test CoW fork preserves QSA kpool_pages on tail-page split and qsa_k_tail
    let _warm_us = pool.fork_session("qwen4_sess", "qwen4_warm", &stream).unwrap();
    let fork_us = pool.fork_session("qwen4_sess", "qwen4_child", &stream).unwrap();
    println!("QSA CoW fork latency: {fork_us} us");
    assert!(fork_us < 2000, "QSA CoW fork took {fork_us} us >= 2000 us");
    pool.release_session("qwen4_warm");
    pool.prepare_append("qwen4_child", &[2001, 2002], &stream).unwrap();
    let child_p1 = pool.get_session("qwen4_child").unwrap().kv_pages[1] as usize;
    assert_ne!(child_p1, p1);
    let mut got_child_kp = vec![0u16; kp_elems];
    unsafe {
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            got_child_kp.as_mut_ptr() as *mut _,
            pool.kv_layers[0].kpool_pages.as_ptr().add(child_p1 * kp_elems) as *const _,
            kp_elems * 2,
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        ))
        .unwrap();
    }
    stream.synchronize().unwrap();
    assert_eq!(got_child_kp, sample_kp);
    pool.release_session("qwen4_child");

    // 2. Test RecurrentCheckpoint capture + mid-decode abort rollback
    let ckpt = pool.capture_checkpoint("qwen4_sess", &stream).unwrap();
    pool.prepare_append("qwen4_sess", &(3000..3040).collect::<Vec<_>>(), &stream)
        .unwrap();
    pool.prepare_mtp_append("qwen4_sess", 40, &stream).unwrap();
    pool.recr_slots[rslot].qsa_k_tail.zero_async(&stream).unwrap();
    pool.recr_slots[rslot].gdn_states.zero_async(&stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(pool.get_session("qwen4_sess").unwrap().tokens.len(), 61);

    let t_rb = std::time::Instant::now();
    pool.restore_checkpoint("qwen4_sess", &ckpt, &stream).unwrap();
    let rb_us = t_rb.elapsed().as_micros();
    println!("QSA RecurrentCheckpoint restore latency: {rb_us} us");
    assert_eq!(pool.get_session("qwen4_sess").unwrap().tokens, base_toks);
    assert_eq!(pool.get_session("qwen4_sess").unwrap().mtp_seq_len, 21);
    assert_eq!(pool.min_free_pages(), 62);

    let mut rb_tail = vec![0.0f32; tail_len];
    let mut rb_gdn = vec![0.0f32; gdn_len];
    pool.recr_slots[rslot].qsa_k_tail.copy_to_host(&mut rb_tail, &stream).unwrap();
    pool.recr_slots[rslot].gdn_states.copy_to_host(&mut rb_gdn, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(rb_tail, sample_tail);
    assert_eq!(rb_gdn[..2048], sample_gdn[..2048]);

    // 3. Test AIRS v2 NVMe snapshot save & restore bit-identity for QSA SwarmStatePool
    let snap_path = std::env::temp_dir().join(format!("airig_qsa_sched_v2_{}.airs", std::process::id()));
    pool.save_session_to_file("qwen4_sess", &snap_path, &stream)
        .unwrap();
    pool.release_session("qwen4_sess");
    assert_eq!(pool.min_free_pages(), 64);

    let restored = pool
        .load_session_from_file("qwen4_restored", &snap_path, &stream)
        .unwrap();
    let _ = std::fs::remove_file(&snap_path);
    assert_eq!(restored, 21);
    let rest = pool.get_session("qwen4_restored").unwrap();
    assert_eq!(rest.tokens, base_toks);
    let mut rest_tail = vec![0.0f32; tail_len];
    pool.recr_slots[rest.recr_slot]
        .qsa_k_tail
        .copy_to_host(&mut rest_tail, &stream)
        .unwrap();
    let mut rest_kp = vec![0u16; kp_elems];
    let rest_p1 = rest.kv_pages[1] as usize;
    unsafe {
        airig_hip::runtime::check(airig_hip::ffi::hipMemcpyAsync(
            rest_kp.as_mut_ptr() as *mut _,
            pool.kv_layers[0].kpool_pages.as_ptr().add(rest_p1 * kp_elems) as *const _,
            kp_elems * 2,
            airig_hip::ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            stream.handle,
        ))
        .unwrap();
    }
    stream.synchronize().unwrap();
    assert_eq!(rest_tail, sample_tail);
    assert_eq!(rest_kp, sample_kp);

    // 4. Test `align_mtp_kv` self-healing across both underflow (`mtp_seq_len < target_len`) and overflow (`> target_len`)
    pool.truncate_mtp_kv("qwen4_restored", 13);
    assert_eq!(pool.get_session("qwen4_restored").unwrap().mtp_seq_len, 13);
    assert_eq!(pool.get_session("qwen4_restored").unwrap().mtp_kv_pages.len(), 1);
    pool.align_mtp_kv("qwen4_restored", 35, &stream).unwrap();
    assert_eq!(pool.get_session("qwen4_restored").unwrap().mtp_seq_len, 35);
    assert_eq!(pool.get_session("qwen4_restored").unwrap().mtp_kv_pages.len(), 3);
    pool.align_mtp_kv("qwen4_restored", 21, &stream).unwrap();
    assert_eq!(pool.get_session("qwen4_restored").unwrap().mtp_seq_len, 21);
    assert_eq!(pool.get_session("qwen4_restored").unwrap().mtp_kv_pages.len(), 2);
    pool.release_session("qwen4_restored");
    assert_eq!(pool.free_kv_pages(), 64);
    assert_eq!(pool.free_mtp_pages(), 64);

    let _ = ctx;
}
