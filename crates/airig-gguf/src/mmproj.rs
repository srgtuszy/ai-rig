use crate::gguf::{GgufError, GgufFile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmprojProjectorType {
    /// `DeepSeek-V4.1-Flash` (`clip.projector_type = "deepseek41v"`):
    /// 32-layer RMSNorm + SwiGLU + 2D Vision RoPE ViT, `3x3` `F.unfold` patch merge,
    /// 2-layer `GELU` (`erf`) aligner MLP (`mm.1`, `mm.2`), and reading-order framing
    /// `[img_start, (row_patches..., image_newline)*H, img_end]`.
    DeepSeek41V,
    /// `Qwen3-VL` / `Qwen3.8` / `Qwen4` (`clip.projector_type = "qwen3vl_merger"`):
    /// 27-layer LayerNorm + GELU + temporal Conv3D (`weight` + `weight.1`) + bilinear `pos_embd`
    /// + `2x2` spatial block order + 2D Vision RoPE ViT, `post_ln`, `2x2` spatial merger
    /// (`mm.0` + `GELU` + `mm.2`), and optional multi-layer DeepStack taps.
    Qwen3VlMerger,
}

impl MmprojProjectorType {
    pub fn from_tag(tag: &str) -> Result<Self, GgufError> {
        match tag.trim() {
            "deepseek41v" => Ok(Self::DeepSeek41V),
            "qwen3vl_merger" => Ok(Self::Qwen3VlMerger),
            other => Err(GgufError::MissingMeta(format!(
                "unsupported clip.projector_type '{other}' (expected deepseek41v or qwen3vl_merger)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::DeepSeek41V => "deepseek41v",
            Self::Qwen3VlMerger => "qwen3vl_merger",
        }
    }
}

#[derive(Debug, Clone)]
pub struct MmprojHyperParams {
    pub name: String,
    pub projector_type: MmprojProjectorType,
    pub projection_dim: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub ln_eps: f32,
    pub rope_theta: f32,
    pub use_silu: bool,
    pub use_gelu: bool,
    pub n_merge: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub image_min_pixels: usize,
    pub image_max_pixels: usize,
    pub max_image_tokens: usize,
    pub is_deepstack_layers: Vec<bool>,
    pub has_temporal_patch_1: bool,
    pub has_position_embd: bool,
    pub pos_embd_grid_side: usize,
}

impl MmprojHyperParams {
    pub fn from_gguf(gf: &GgufFile) -> Result<Self, GgufError> {
        let arch = gf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        if arch != "clip" {
            return Err(GgufError::MissingMeta(format!(
                "general.architecture (expected clip, got {arch})"
            )));
        }
        let has_vis = gf
            .metadata
            .get("clip.has_vision_encoder")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        if !has_vis {
            return Err(GgufError::MissingMeta(
                "clip.has_vision_encoder is false".to_owned(),
            ));
        }

        let req_u32 = |key: &str| -> Result<usize, GgufError> {
            gf.metadata
                .get(key)
                .and_then(|v| v.as_u32())
                .map(|x| x as usize)
                .ok_or_else(|| GgufError::MissingMeta(key.to_owned()))
        };

        let proj_tag = gf
            .metadata
            .get("clip.projector_type")
            .or_else(|| gf.metadata.get("clip.vision.projector_type"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| GgufError::MissingMeta("clip.projector_type".to_owned()))?;
        let projector_type = MmprojProjectorType::from_tag(proj_tag)?;

        let name = gf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or_else(|| projector_type.as_str())
            .to_owned();

        let projection_dim = req_u32("clip.vision.projection_dim")?;
        let image_size = req_u32("clip.vision.image_size")?;
        let patch_size = req_u32("clip.vision.patch_size")?;
        let n_embd = req_u32("clip.vision.embedding_length")?;
        let n_ff = req_u32("clip.vision.feed_forward_length")?;
        let n_layer = req_u32("clip.vision.block_count")?;
        let n_head = req_u32("clip.vision.attention.head_count")?;
        if n_head == 0 || !n_embd.is_multiple_of(n_head) {
            return Err(GgufError::MissingMeta(format!(
                "invalid vision head geometry n_embd={n_embd}, n_head={n_head}"
            )));
        }
        let head_dim = n_embd / n_head;

        let ln_eps = gf
            .metadata
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);
        let rope_theta = gf
            .metadata
            .get("clip.vision.rope_theta")
            .and_then(|v| v.as_f32())
            .unwrap_or(10_000.0);

        let use_silu = gf
            .metadata
            .get("clip.use_silu")
            .and_then(|v| v.as_bool())
            .unwrap_or(matches!(projector_type, MmprojProjectorType::DeepSeek41V));
        let use_gelu = gf
            .metadata
            .get("clip.use_gelu")
            .and_then(|v| v.as_bool())
            .unwrap_or(matches!(projector_type, MmprojProjectorType::Qwen3VlMerger));

        let n_merge = match projector_type {
            MmprojProjectorType::DeepSeek41V => gf
                .metadata
                .get("clip.vision.projector.scale_factor")
                .and_then(|v| v.as_u32())
                .unwrap_or(3) as usize,
            MmprojProjectorType::Qwen3VlMerger => gf
                .metadata
                .get("clip.vision.spatial_merge_size")
                .and_then(|v| v.as_u32())
                .unwrap_or(2) as usize,
        };

        let parse_rgb3 = |key: &str, default: [f32; 3]| -> [f32; 3] {
            if let Some(v) = gf.metadata.get(key).and_then(|m| m.as_f32_vec())
                && v.len() >= 3
            {
                [v[0], v[1], v[2]]
            } else {
                default
            }
        };
        let image_mean = parse_rgb3("clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = parse_rgb3("clip.vision.image_std", [0.5, 0.5, 0.5]);

        let cell_area = patch_size
            .saturating_mul(patch_size)
            .saturating_mul(n_merge)
            .saturating_mul(n_merge)
            .max(1);

        let (max_image_tokens, default_min_px, default_max_px) = match projector_type {
            MmprojProjectorType::DeepSeek41V => {
                let max_tok = 1024usize;
                (max_tok, 295_936usize, max_tok * cell_area)
            }
            MmprojProjectorType::Qwen3VlMerger => {
                // Default Qwen3-VL dynamic budget capped cleanly at 1280 merged tokens
                // (~1.31M pixels, e.g. 1024x1280 -> 32x40 = 1280 tokens, 2560x2048 patches = 5120 ViT patches)
                // while respecting any explicit GGUF min/max metadata.
                let max_tok = 1280usize;
                let min_tok = 64usize;
                (max_tok, min_tok * cell_area, max_tok * cell_area)
            }
        };

        let image_min_pixels = gf
            .metadata
            .get("clip.vision.image_min_pixels")
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .filter(|&x| x > 0)
            .unwrap_or(default_min_px);
        let image_max_pixels = gf
            .metadata
            .get("clip.vision.image_max_pixels")
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .filter(|&x| x > 0)
            .unwrap_or(default_max_px)
            .max(image_min_pixels);

        let mut is_deepstack_layers = gf
            .metadata
            .get("clip.vision.is_deepstack_layers")
            .and_then(|v| v.as_bool_vec())
            .unwrap_or_default();
        is_deepstack_layers.resize(n_layer, false);

        let has_temporal_patch_1 = gf.tensors.iter().any(|t| t.name == "v.patch_embd.weight.1");
        let pos_embd_desc = gf.tensors.iter().find(|t| t.name == "v.position_embd.weight");
        let has_position_embd = pos_embd_desc.is_some();
        let pos_embd_grid_side = pos_embd_desc
            .map(|t| (t.ne1() as f64).sqrt().round() as usize)
            .unwrap_or(0);

        Ok(Self {
            name,
            projector_type,
            projection_dim,
            image_size,
            patch_size,
            n_embd,
            n_ff,
            n_layer,
            n_head,
            head_dim,
            ln_eps,
            rope_theta,
            use_silu,
            use_gelu,
            n_merge,
            image_mean,
            image_std,
            image_min_pixels,
            image_max_pixels,
            max_image_tokens,
            is_deepstack_layers,
            has_temporal_patch_1,
            has_position_embd,
            pos_embd_grid_side,
        })
    }

    #[inline]
    pub fn deepstack_count(&self) -> usize {
        self.is_deepstack_layers.iter().filter(|&&b| b).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parse_local_mmproj_headers_if_present() {
        let dsv41_path = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join("models/deepseek-v4.1-flash-1214/mmproj-BF16.gguf"));
        if let Some(dsv41_path) = dsv41_path.filter(|p| p.is_file()) {
            let gf = GgufFile::open(&dsv41_path).expect("open dsv41 mmproj");
            let hp = MmprojHyperParams::from_gguf(&gf).expect("parse dsv41 mmproj");
            assert_eq!(hp.projector_type, MmprojProjectorType::DeepSeek41V);
            assert_eq!(hp.projection_dim, 5120);
            assert_eq!(hp.n_layer, 32);
            assert_eq!(hp.n_embd, 1024);
            assert_eq!(hp.n_ff, 2816);
            assert_eq!(hp.n_head, 16);
            assert_eq!(hp.head_dim, 64);
            assert_eq!(hp.patch_size, 14);
            assert_eq!(hp.n_merge, 3);
            assert_eq!(hp.image_min_pixels, 295_936);
            assert!(!hp.has_position_embd);
            assert!(!hp.has_temporal_patch_1);
        }

        let qwen38_path = crate::resolve_data_home()
            .join("models/mmproj-Qwen3.8-Flash-Next-BF16.gguf");
        if qwen38_path.is_file() {
            let gf = GgufFile::open(&qwen38_path).expect("open qwen38 mmproj");
            let hp = MmprojHyperParams::from_gguf(&gf).expect("parse qwen38 mmproj");
            assert_eq!(hp.projector_type, MmprojProjectorType::Qwen3VlMerger);
            assert_eq!(hp.projection_dim, 2560);
            assert_eq!(hp.n_layer, 27);
            assert_eq!(hp.n_embd, 1152);
            assert_eq!(hp.n_ff, 4304);
            assert_eq!(hp.n_head, 16);
            assert_eq!(hp.head_dim, 72);
            assert_eq!(hp.patch_size, 16);
            assert_eq!(hp.n_merge, 2);
            assert_eq!(hp.deepstack_count(), 0);
            assert!(hp.has_position_embd);
            assert_eq!(hp.pos_embd_grid_side, 48);
            assert!(hp.has_temporal_patch_1);
        }
    }
}
