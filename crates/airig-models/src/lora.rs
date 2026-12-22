use crate::common::ModelError;
use airig_gguf::{LoraSafetensors, LoraTensorMeta};
use airig_hip::{DeviceBuffer, HipKernels, HipStream};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

pub struct GpuLoraPair {
    pub a_buf: DeviceBuffer<u8>,
    pub b_buf: DeviceBuffer<u8>,
    pub in_dim: i32,
    pub out_dim: i32,
    pub rank: i32,
    pub scale: f32,
}

impl GpuLoraPair {
    fn upload(
        pack: &LoraSafetensors,
        meta: &LoraTensorMeta,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        let a_bytes = pack.a_bf16_bytes(meta);
        let b_bytes = pack.b_bf16_bytes(meta);
        let a_buf = DeviceBuffer::from_slice(&a_bytes, stream)?;
        let b_buf = DeviceBuffer::from_slice(&b_bytes, stream)?;
        Ok(Self {
            a_buf,
            b_buf,
            in_dim: meta.in_features as i32,
            out_dim: meta.out_features as i32,
            rank: meta.rank as i32,
            scale: meta.scale,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.a_buf.byte_len() + self.b_buf.byte_len()
    }

    #[inline]
    pub fn apply(
        &self,
        k: &HipKernels,
        stream: &HipStream,
        x: *const f32,
        y_inout: *mut f32,
        nt: i32,
    ) -> Result<(), ModelError> {
        k.lora_apply_bf16(
            stream,
            x,
            self.a_buf.as_ptr(),
            self.b_buf.as_ptr(),
            y_inout,
            self.in_dim,
            self.out_dim,
            self.rank,
            nt,
            self.scale,
        )?;
        Ok(())
    }
}

#[derive(Default)]
pub struct LayerLoraSlots {
    /// Post-attention / post-recurrent output projection (`attn_output.weight` or `ssm_out.weight`).
    pub attn_out: Option<GpuLoraPair>,
    /// MoE router projection (`ffn_gate_inp.weight`).
    pub router: Option<GpuLoraPair>,
    /// Shared FFN / Dense FFN down projection (`ffn_down_shexp.weight` or `ffn_down.weight`).
    pub ffn_down: Option<GpuLoraPair>,
    /// Direct FFN residual compensation (`cur_norm -> sub_out`, `ffn_res` / `ffn_res.weight`).
    pub ffn_res: Option<GpuLoraPair>,
}

pub struct GpuLoraAdapter {
    pub name: String,
    pub sha256_hex: String,
    pub hash64: u64,
    pub trigger_tag: Option<String>,
    pub layer_routed_scales: Vec<f32>,
    pub layers: Vec<LayerLoraSlots>,
    pub output_head: Option<GpuLoraPair>,
    pub total_vram_bytes: usize,
}

impl GpuLoraAdapter {
    pub fn load_from_safetensors(
        path: &Path,
        n_layers: usize,
        stream: &HipStream,
    ) -> Result<Self, ModelError> {
        let pack = LoraSafetensors::open(path)?;
        let mut layers: Vec<LayerLoraSlots> = (0..n_layers).map(|_| LayerLoraSlots::default()).collect();
        let mut output_head: Option<GpuLoraPair> = None;
        let mut total_vram_bytes = 0usize;

        for meta in &pack.tensors {
            if meta.target_tensor == "output.weight" {
                let p = GpuLoraPair::upload(&pack, meta, stream)?;
                total_vram_bytes += p.byte_len();
                output_head = Some(p);
                continue;
            }
            if let Some(rest) = meta.target_tensor.strip_prefix("blk.")
                && let Some((il_str, suf)) = rest.split_once('.')
                && let Ok(il) = il_str.parse::<usize>()
                && il < n_layers
            {
                match suf {
                    "attn_output.weight" | "attn_output_b.weight" | "ssm_out.weight" => {
                        let p = GpuLoraPair::upload(&pack, meta, stream)?;
                        total_vram_bytes += p.byte_len();
                        layers[il].attn_out = Some(p);
                    }
                    "ffn_gate_inp.weight" => {
                        let p = GpuLoraPair::upload(&pack, meta, stream)?;
                        total_vram_bytes += p.byte_len();
                        layers[il].router = Some(p);
                    }
                    "ffn_down_shexp.weight" | "ffn_down.weight" => {
                        let p = GpuLoraPair::upload(&pack, meta, stream)?;
                        total_vram_bytes += p.byte_len();
                        layers[il].ffn_down = Some(p);
                    }
                    "ffn_res" | "ffn_res.weight" => {
                        let p = GpuLoraPair::upload(&pack, meta, stream)?;
                        total_vram_bytes += p.byte_len();
                        layers[il].ffn_res = Some(p);
                    }
                    _ => {}
                }
            }
        }
        stream.synchronize()?;

        Ok(Self {
            name: pack.header.name.clone(),
            sha256_hex: pack.sha256_hex,
            hash64: pack.hash64,
            trigger_tag: pack.header.trigger_tag,
            layer_routed_scales: pack.header.layer_routed_scales,
            layers,
            output_head,
            total_vram_bytes,
        })
    }
}

/// Bounded VRAM LRU registry of hot `.safetensors` LoRA adapters (`max_cached` default 4).
pub struct GpuLoraRegistry {
    max_cached: usize,
    adapters: HashMap<String, Arc<GpuLoraAdapter>>,
    lru_order: Vec<String>,
    active: Option<Arc<GpuLoraAdapter>>,
}

impl Default for GpuLoraRegistry {
    fn default() -> Self {
        Self::new(4)
    }
}

impl GpuLoraRegistry {
    pub fn new(max_cached: usize) -> Self {
        Self {
            max_cached: max_cached.max(1),
            adapters: HashMap::new(),
            lru_order: Vec::new(),
            active: None,
        }
    }

    #[inline]
    pub fn active(&self) -> Option<&GpuLoraAdapter> {
        self.active.as_deref()
    }

    #[inline]
    pub fn active_arc(&self) -> Option<Arc<GpuLoraAdapter>> {
        self.active.clone()
    }

    #[inline]
    pub fn active_hash64(&self) -> u64 {
        self.active.as_ref().map_or(0, |a| a.hash64)
    }

    pub fn clear_active(&mut self) {
        self.active = None;
    }

    pub fn load_and_activate(
        &mut self,
        key: &str,
        path: &Path,
        n_layers: usize,
        stream: &HipStream,
    ) -> Result<Arc<GpuLoraAdapter>, ModelError> {
        if let Some(existing) = self.adapters.get(key).cloned() {
            self.touch_lru(key);
            self.active = Some(existing.clone());
            return Ok(existing);
        }
        let loaded = Arc::new(GpuLoraAdapter::load_from_safetensors(path, n_layers, stream)?);
        while self.adapters.len() >= self.max_cached
            && let Some(victim) = self.lru_order.first().cloned()
        {
            self.lru_order.remove(0);
            self.adapters.remove(&victim);
        }
        self.adapters.insert(key.to_owned(), loaded.clone());
        self.lru_order.push(key.to_owned());
        self.active = Some(loaded.clone());
        Ok(loaded)
    }

    pub fn reload_and_activate(
        &mut self,
        key: &str,
        path: &Path,
        n_layers: usize,
        stream: &HipStream,
    ) -> Result<Arc<GpuLoraAdapter>, ModelError> {
        if let Some(pos) = self.lru_order.iter().position(|k| k == key) {
            self.lru_order.remove(pos);
        }
        self.adapters.remove(key);
        self.load_and_activate(key, path, n_layers, stream)
    }

    pub fn activate_loaded(&mut self, key: &str) -> bool {
        if let Some(existing) = self.adapters.get(key).cloned() {
            self.touch_lru(key);
            self.active = Some(existing);
            true
        } else {
            false
        }
    }

    fn touch_lru(&mut self, key: &str) {
        if let Some(pos) = self.lru_order.iter().position(|k| k == key) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push(key.to_owned());
    }
}
