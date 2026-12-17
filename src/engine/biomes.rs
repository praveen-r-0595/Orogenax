use rayon::prelude::*;

use crate::engine::buffers::FieldFormat;

pub const PHYSMAT_LEGEND: [&str; 8] = [
    "Grass",
    "Dirt",
    "Rock",
    "Sand",
    "Mud",
    "Snow",
    "Gravel",
    "ShallowWater",
];

#[derive(Clone, Debug)]
pub struct BiomeEvalOutput {
    pub biome_id_norm: Vec<f32>,
    pub alpine: Vec<f32>,
    pub forest: Vec<f32>,
    pub meadow: Vec<f32>,
    pub desert: Vec<f32>,
    pub wetland: Vec<f32>,
    pub coastal: Vec<f32>,
    pub color_rgba: Vec<u32>,
}

fn default_satellite_palette() -> [[f32; 3]; 16] {
    [
        [0.09, 0.14, 0.18],
        [0.14, 0.22, 0.16],
        [0.19, 0.29, 0.18],
        [0.26, 0.35, 0.20],
        [0.34, 0.40, 0.22],
        [0.42, 0.42, 0.27],
        [0.47, 0.43, 0.32],
        [0.49, 0.44, 0.37],
        [0.46, 0.43, 0.40],
        [0.44, 0.42, 0.41],
        [0.48, 0.47, 0.46],
        [0.56, 0.56, 0.55],
        [0.66, 0.67, 0.68],
        [0.77, 0.79, 0.81],
        [0.88, 0.90, 0.92],
        [0.95, 0.97, 0.99],
    ]
}

/// Extract a sorted 16-stop luminance palette from a reference satellite/terrain image,
/// or fall back cleanly to an earth-observation palette if `path` is empty/unreadable.
pub fn extract_satellite_palette(path: &str) -> [[f32; 3]; 16] {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return default_satellite_palette();
    }
    let Ok(img) = image::open(trimmed) else {
        return default_satellite_palette();
    };
    let thumb = img.resize_exact(32, 32, image::imageops::FilterType::Triangle);
    let rgb = thumb.to_rgb8();
    let mut samples: Vec<(f32, [f32; 3])> = rgb
        .pixels()
        .map(|px| {
            let r = px[0] as f32 / 255.0;
            let g = px[1] as f32 / 255.0;
            let b = px[2] as f32 / 255.0;
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            (lum, [r, g, b])
        })
        .collect();
    if samples.len() < 16 {
        return default_satellite_palette();
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut pal = [[0.0f32; 3]; 16];
    let step = samples.len() as f32 / 16.0;
    for (i, slot) in pal.iter_mut().enumerate() {
        let lo = (i as f32 * step) as usize;
        let hi = (((i + 1) as f32 * step) as usize).min(samples.len()).max(lo + 1);
        let mut acc = [0.0f32; 3];
        for s in &samples[lo..hi] {
            acc[0] += s.1[0];
            acc[1] += s.1[1];
            acc[2] += s.1[2];
        }
        let inv = 1.0 / (hi - lo) as f32;
        *slot = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
    }
    pal
}

fn pack_rgba_u8(r: f32, g: f32, b: f32, a: f32) -> u32 {
    u32::from_le_bytes([
        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
        (a.clamp(0.0, 1.0) * 255.0).round() as u8,
    ])
}

/// Apply satellite palette lookup modulated by elevation, optional slope, and flow accumulation.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_satellite_color(
    heights: &[f32],
    slope: Option<&[f32]>,
    flow: Option<&[f32]>,
    res: usize,
    palette: &[[f32; 3]; 16],
    contrast: f32,
    saturation: f32,
    slope_tint: f32,
) -> Vec<u32> {
    let total = res * res;
    if total == 0 || heights.len() != total {
        return vec![pack_rgba_u8(0.5, 0.5, 0.5, 1.0); total];
    }
    let _fmt = FieldFormat::RgbaU8Packed;
    (0..total)
        .into_par_iter()
        .map(|i| {
            let h = heights[i].clamp(0.0, 1.0);
            let s_val = slope.and_then(|s| s.get(i).copied()).unwrap_or(0.0).clamp(0.0, 1.0);
            let f_val = flow.and_then(|f| f.get(i).copied()).unwrap_or(0.0).clamp(0.0, 1.0);
            let t_raw = h + s_val * 0.14 * slope_tint - f_val * 0.12;
            let t = (((t_raw - 0.5) * contrast.clamp(0.2, 3.0)) + 0.5).clamp(0.0, 1.0);
            let scaled = t * 15.0;
            let i0 = (scaled.floor() as usize).min(14);
            let f = scaled - i0 as f32;
            let c0 = palette[i0];
            let c1 = palette[i0 + 1];
            let mut r = c0[0] + (c1[0] - c0[0]) * f;
            let mut g = c0[1] + (c1[1] - c0[1]) * f;
            let mut b = c0[2] + (c1[2] - c0[2]) * f;

            // Steep-slope cliff desaturation / rock shift + wet channel darkening
            r = r + (0.38 - r) * s_val * slope_tint * 0.35;
            g = g + (0.36 - g) * s_val * slope_tint * 0.35;
            b = b + (0.34 - b) * s_val * slope_tint * 0.35;
            let wet_dark = 1.0 - f_val * 0.28;
            r *= wet_dark;
            g *= wet_dark;
            b *= wet_dark;

            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let sat = saturation.clamp(0.0, 2.5);
            r = lum + (r - lum) * sat;
            g = lum + (g - lum) * sat;
            b = lum + (b - lum) * sat;
            pack_rgba_u8(r, g, b, 1.0)
        })
        .collect()
}

/// Pack up to 4 scalar masks `[R, G, B, A]` into an RGBA image.
pub fn evaluate_channel_packer(
    r: Option<&[f32]>,
    g: Option<&[f32]>,
    b: Option<&[f32]>,
    a: Option<&[f32]>,
    res: usize,
    def: [f32; 4],
    invert_a: bool,
) -> Vec<u32> {
    let total = res * res;
    (0..total)
        .into_par_iter()
        .map(|i| {
            let rv = r.and_then(|s| s.get(i).copied()).unwrap_or(def[0]);
            let gv = g.and_then(|s| s.get(i).copied()).unwrap_or(def[1]);
            let bv = b.and_then(|s| s.get(i).copied()).unwrap_or(def[2]);
            let av_raw = a.and_then(|s| s.get(i).copied()).unwrap_or(def[3]).clamp(0.0, 1.0);
            let av = if invert_a { 1.0 - av_raw } else { av_raw };
            pack_rgba_u8(rv, gv, bv, av)
        })
        .collect()
}

/// Synthesize discrete PhysMatID (`0=Grass, 1=Dirt, 2=Rock, 3=Sand, 4=Mud, 5=Snow, 6=Gravel, 7=ShallowWater`).
/// Returns `(discrete_u8, normalized_01_for_scalar_field)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_physmat_id(
    heights: &[f32],
    wetness: Option<&[f32]>,
    snow: Option<&[f32]>,
    road: Option<&[f32]>,
    res: usize,
    snow_alt: f32,
    rock_slope_deg: f32,
    sand_alt: f32,
    water_level: f32,
) -> (Vec<u8>, Vec<f32>) {
    let total = res * res;
    if res < 2 || heights.len() != total {
        return (vec![0u8; total], vec![0.0; total]);
    }
    let grad_scale = res as f32 * 0.25;
    let ids: Vec<u8> = (0..total)
        .into_par_iter()
        .map(|idx| {
            let x = idx % res;
            let y = idx / res;
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(res - 1);
            let yd = y.saturating_sub(1);
            let yu = (y + 1).min(res - 1);
            let gx = (heights[y * res + xr] - heights[y * res + xl]) * grad_scale;
            let gy = (heights[yu * res + x] - heights[yd * res + x]) * grad_scale;
            let slope_deg = (gx * gx + gy * gy).sqrt().atan().to_degrees();

            let h = heights[idx];
            let wet = wetness.and_then(|w| w.get(idx).copied()).unwrap_or(0.0);
            let sn = snow.and_then(|s| s.get(idx).copied()).unwrap_or(0.0);
            let rd = road.and_then(|r| r.get(idx).copied()).unwrap_or(0.0);

            if h <= water_level {
                7 // ShallowWater
            } else if rd > 0.45 {
                6 // Gravel road surface
            } else if sn > 0.35 || (h >= snow_alt && slope_deg < rock_slope_deg + 8.0) {
                5 // Snow
            } else if slope_deg >= rock_slope_deg {
                2 // Rock
            } else if wet > 0.65 {
                4 // Mud
            } else if h <= sand_alt {
                3 // Sand
            } else if slope_deg >= rock_slope_deg * 0.65 || wet > 0.38 {
                1 // Dirt
            } else {
                0 // Grass
            }
        })
        .collect();
    let norm: Vec<f32> = ids.iter().map(|&id| id as f32 / 7.0).collect();
    (ids, norm)
}

pub fn physmat_legend_json() -> String {
    let entries: Vec<serde_json::Value> = PHYSMAT_LEGEND
        .iter()
        .enumerate()
        .map(|(id, name)| {
            serde_json::json!({
                "id": id,
                "name": name,
            })
        })
        .collect();
    serde_json::to_string_pretty(&serde_json::json!({
        "format": "u8_index",
        "legend": entries,
    }))
    .unwrap_or_default()
}

/// Whittaker / rule-based 6-biome composer outputting strictly normalized masks (`sum == 1.0`),
/// discrete `BiomeID` normalized to `[0..1]`, and biome color preview.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_biome_composer(
    heights: &[f32],
    temp_in: Option<&[f32]>,
    moist_in: Option<&[f32]>,
    custom_in: Option<&[f32]>,
    res: usize,
    temp_bias: f32,
    moist_bias: f32,
    softness: f32,
    snowline: f32,
    coast_level: f32,
) -> BiomeEvalOutput {
    let total = res * res;
    if res < 2 || heights.len() != total {
        return BiomeEvalOutput {
            biome_id_norm: vec![0.0; total],
            alpine: vec![0.0; total],
            forest: vec![0.0; total],
            meadow: vec![1.0; total],
            desert: vec![0.0; total],
            wetland: vec![0.0; total],
            coastal: vec![0.0; total],
            color_rgba: vec![pack_rgba_u8(0.3, 0.5, 0.3, 1.0); total],
        };
    }

    let sharpness = (1.0 / softness.clamp(0.05, 1.0)).clamp(1.0, 12.0);
    let grad_scale = res as f32 * 0.25;
    const COLORS: [[f32; 3]; 6] = [
        [0.84, 0.87, 0.90], // 0: Alpine
        [0.14, 0.32, 0.16], // 1: Forest
        [0.32, 0.52, 0.24], // 2: Meadow
        [0.76, 0.62, 0.38], // 3: Desert
        [0.18, 0.36, 0.30], // 4: Wetland
        [0.74, 0.70, 0.50], // 5: Coastal
    ];

    let rows: Vec<_> = (0..total)
        .into_par_iter()
        .map(|idx| {
            let x = idx % res;
            let y = idx / res;
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(res - 1);
            let yd = y.saturating_sub(1);
            let yu = (y + 1).min(res - 1);
            let gx = (heights[y * res + xr] - heights[y * res + xl]) * grad_scale;
            let gy = (heights[yu * res + x] - heights[yd * res + x]) * grad_scale;
            let slope_norm = ((gx * gx + gy * gy).sqrt().atan().to_degrees() / 90.0).clamp(0.0, 1.0);

            let h = heights[idx];
            // Temperature decreases with altitude (lapse rate) + bias
            let temp = temp_in
                .and_then(|t| t.get(idx).copied())
                .unwrap_or_else(|| (1.0 - h * 0.95).clamp(0.0, 1.0));
            let t = (temp + temp_bias).clamp(0.0, 1.0);

            let moist = moist_in
                .and_then(|m| m.get(idx).copied())
                .unwrap_or_else(|| (0.55 - (h - 0.3).abs() * 0.5).clamp(0.0, 1.0));
            let c_boost = custom_in.and_then(|c| c.get(idx).copied()).unwrap_or(0.0);
            let m = (moist + moist_bias + c_boost * 0.2).clamp(0.0, 1.0);

            let score = |dist2: f32| (-dist2 * sharpness * 2.5).exp().max(1e-5);
            let s_alpine = score((h - snowline).min(0.0).powi(2) * 3.0 + (t - 0.15).powi(2))
                + (h >= snowline) as u8 as f32 * 0.8;
            let s_forest = score((t - 0.52).powi(2) + (m - 0.68).powi(2) + (slope_norm - 0.22).powi(2));
            let s_meadow = score((t - 0.58).powi(2) + (m - 0.48).powi(2) + slope_norm * slope_norm);
            let s_desert = score((t - 0.85).powi(2) + (m - 0.12).powi(2));
            let s_wetland = score((m - 0.90).powi(2) + (h - (coast_level + 0.08)).powi(2) + slope_norm * 2.0);
            let s_coastal = score((h - coast_level).powi(2) * 8.0) + (h <= coast_level + 0.04) as u8 as f32 * 1.2;

            let mut w = [s_alpine, s_forest, s_meadow, s_desert, s_wetland, s_coastal];
            let sum: f32 = w.iter().sum::<f32>().max(1e-6);
            for wi in &mut w {
                *wi /= sum;
            }
            let (best_id, _) = w
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap_or((0, &1.0));

            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for (k, &wk) in w.iter().enumerate() {
                r += COLORS[k][0] * wk;
                g += COLORS[k][1] * wk;
                b += COLORS[k][2] * wk;
            }
            (best_id as f32 / 5.0, w, pack_rgba_u8(r, g, b, 1.0))
        })
        .collect();

    let mut out = BiomeEvalOutput {
        biome_id_norm: Vec::with_capacity(total),
        alpine: Vec::with_capacity(total),
        forest: Vec::with_capacity(total),
        meadow: Vec::with_capacity(total),
        desert: Vec::with_capacity(total),
        wetland: Vec::with_capacity(total),
        coastal: Vec::with_capacity(total),
        color_rgba: Vec::with_capacity(total),
    };
    for (bid, w, col) in rows {
        out.biome_id_norm.push(bid);
        out.alpine.push(w[0]);
        out.forest.push(w[1]);
        out.meadow.push(w[2]);
        out.desert.push(w[3]);
        out.wetland.push(w[4]);
        out.coastal.push(w[5]);
        out.color_rgba.push(col);
    }
    out
}
