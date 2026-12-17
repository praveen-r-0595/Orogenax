use rayon::prelude::*;

pub struct SplatLayerInput<'a> {
    pub mask: &'a [f32],
    pub height_bias: f32,
}

#[derive(Clone, Debug)]
pub struct SplatStackResult {
    /// Strict normalized per-pixel weights `[layer][pixel]`, where sum across layers == 1.0.
    pub normalized_weights: Vec<Vec<f32>>,
    /// Packed RGBA bytes (first 4 layers mapped to R, G, B, A; normalized so sum == 255).
    pub rgba4_packed: Vec<u32>,
    /// Top-2 (ID0, ID1, Weight0, Weight1) packed per pixel for Godot Terrain3D / MegaSplat.
    pub id_weight_packed: Vec<u32>,
}

pub fn synthesize_splat_stack(
    layers: &[SplatLayerInput<'_>],
    heightfield: Option<&[f32]>,
    res: usize,
    height_contrast: f32,
) -> SplatStackResult {
    let n = res * res;
    let active_count = layers.len().clamp(1, 16);
    let contrast = height_contrast.clamp(0.0, 1.0);

    let per_pixel: Vec<([f32; 16], u32, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let h = heightfield.and_then(|hf| hf.get(i).copied()).unwrap_or(0.5);
            let mut w = [0.0f32; 16];
            let mut max_score = 0.0f32;

            for li in 0..active_count {
                let raw = layers[li].mask.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let h_term = if contrast > 1e-4 {
                    (raw + h * 0.45 + layers[li].height_bias - (1.0 - contrast))
                        .max(0.0)
                        / contrast.max(1e-4)
                } else {
                    raw
                };
                let modulated = raw * (1.0 - contrast * 0.5) + (raw * h_term).min(1.5) * (contrast * 0.5);
                w[li] = modulated.max(0.0);
                if w[li] > max_score {
                    max_score = w[li];
                }
            }

            // Height-lerp sharpness emphasizes winning bands before strict normalization.
            if contrast > 1e-4 && max_score > 1e-6 {
                let floor = (max_score - (1.0 - contrast * 0.85)).max(0.0);
                for li in 0..active_count {
                    w[li] = (w[li] - floor).max(0.0);
                }
            }

            let sum: f32 = w[..active_count].iter().sum();
            if sum > 1e-6 {
                let inv = 1.0 / sum;
                for li in 0..active_count {
                    w[li] *= inv;
                }
            } else {
                w[0] = 1.0;
            }

            // Pack first 4 layers strictly into RGBA u32 (sum ~= 255).
            let r = (w[0].clamp(0.0, 1.0) * 255.0).round() as u32;
            let g = (w.get(1).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0).round() as u32;
            let b = (w.get(2).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0).round() as u32;
            let a = (w.get(3).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0).round() as u32;
            let rgba_u32 = (r & 0xff) | ((g & 0xff) << 8) | ((b & 0xff) << 16) | ((a & 0xff) << 24);

            // Top-2 layer ID + relative weight encoding.
            let mut best_id = 0usize;
            let mut second_id = 0usize;
            let mut best_w = -1.0f32;
            let mut second_w = -1.0f32;
            for li in 0..active_count {
                if w[li] > best_w {
                    second_w = best_w;
                    second_id = best_id;
                    best_w = w[li];
                    best_id = li;
                } else if w[li] > second_w {
                    second_w = w[li];
                    second_id = li;
                }
            }
            let pair_sum = (best_w.max(0.0) + second_w.max(0.0)).max(1e-6);
            let w0 = ((best_w.max(0.0) / pair_sum).clamp(0.0, 1.0) * 255.0).round() as u32;
            let w1 = 255u32.saturating_sub(w0);
            let id_w_u32 = (best_id as u32 & 0xff)
                | ((second_id as u32 & 0xff) << 8)
                | ((w0 & 0xff) << 16)
                | ((w1 & 0xff) << 24);

            (w, rgba_u32, id_w_u32)
        })
        .collect();

    let mut normalized_weights = vec![vec![0.0f32; n]; active_count];
    let mut rgba4_packed = Vec::with_capacity(n);
    let mut id_weight_packed = Vec::with_capacity(n);

    for (px, (w, rgba, idw)) in per_pixel.into_iter().enumerate() {
        for li in 0..active_count {
            normalized_weights[li][px] = w[li];
        }
        rgba4_packed.push(rgba);
        id_weight_packed.push(idw);
    }

    SplatStackResult {
        normalized_weights,
        rgba4_packed,
        id_weight_packed,
    }
}
