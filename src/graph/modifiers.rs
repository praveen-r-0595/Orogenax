use std::hash::{Hash, Hasher};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModifierCategory {
    Tone,
    Shape,
    Filter,
    Spatial,
}

impl ModifierCategory {
    pub const ALL: &'static [ModifierCategory] = &[
        ModifierCategory::Tone,
        ModifierCategory::Shape,
        ModifierCategory::Filter,
        ModifierCategory::Spatial,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Tone => "Tone & Range",
            Self::Shape => "Shape & Sculpture",
            Self::Filter => "Filter & Surface",
            Self::Spatial => "Spatial",
        }
    }

    pub fn accent_color(self) -> [u8; 3] {
        match self {
            Self::Tone => [96, 165, 250],    // steel blue
            Self::Shape => [251, 191, 36],   // warm amber
            Self::Filter => [52, 211, 153],  // emerald
            Self::Spatial => [192, 132, 252], // soft violet
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum InlineModifier {
    Clamp {
        min: f32,
        max: f32,
    },
    Invert,
    BiasGain {
        bias: f32,
        gain: f32,
    },
    AutoLevel,
    Terrace {
        steps: u32,
        sharpness: f32,
    },
    Smooth {
        radius: u32,
    },
    Sharpen {
        strength: f32,
    },
    Flip {
        flip_x: bool,
        flip_y: bool,
    },
    DropToFloor,
    Curve {
        gamma: f32,
        strength: f32,
    },
    Levels {
        in_min: f32,
        in_max: f32,
        gamma: f32,
        out_min: f32,
        out_max: f32,
    },
    SplineCurve {
        points: Vec<[f32; 2]>,
    },
    Equalize {
        strength: f32,
    },
    Contrast {
        contrast: f32,
        pivot: f32,
    },
    HeightScale {
        scale: f32,
        offset: f32,
    },
    Fold {
        threshold: f32,
        strength: f32,
    },
    Inflate {
        strength: f32,
        radius: u32,
    },
    Abs {
        pivot: f32,
        invert: bool,
    },
    Quantize {
        levels: u32,
        blend: f32,
    },
    MicroDetail {
        amplitude: f32,
        frequency: f32,
        seed: u32,
    },
    EdgeFalloff {
        width: f32,
        power: f32,
        radial: bool,
    },
}

impl InlineModifier {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Clamp { .. } => "Clamp",
            Self::Invert => "Invert",
            Self::BiasGain { .. } => "Bias / Gain",
            Self::AutoLevel => "Auto-Level",
            Self::Terrace { .. } => "Terrace",
            Self::Smooth { .. } => "Smooth",
            Self::Sharpen { .. } => "Sharpen",
            Self::Flip { .. } => "Flip",
            Self::DropToFloor => "Drop to Floor",
            Self::Curve { .. } => "Curve Gamma",
            Self::Levels { .. } => "Levels",
            Self::SplineCurve { .. } => "Spline Curve",
            Self::Equalize { .. } => "Equalize",
            Self::Contrast { .. } => "Contrast",
            Self::HeightScale { .. } => "Scale / Offset",
            Self::Fold { .. } => "Fold",
            Self::Inflate { .. } => "Inflate / Pinch",
            Self::Abs { .. } => "Abs / Ridge",
            Self::Quantize { .. } => "Quantize",
            Self::MicroDetail { .. } => "Micro Detail",
            Self::EdgeFalloff { .. } => "Edge Falloff",
        }
    }

    pub fn category(&self) -> ModifierCategory {
        match self {
            Self::Levels { .. }
            | Self::AutoLevel
            | Self::Clamp { .. }
            | Self::Equalize { .. }
            | Self::Contrast { .. }
            | Self::HeightScale { .. }
            | Self::DropToFloor
            | Self::Invert => ModifierCategory::Tone,
            Self::SplineCurve { .. }
            | Self::Curve { .. }
            | Self::BiasGain { .. }
            | Self::Terrace { .. }
            | Self::Quantize { .. }
            | Self::Fold { .. }
            | Self::Abs { .. } => ModifierCategory::Shape,
            Self::Smooth { .. }
            | Self::Sharpen { .. }
            | Self::Inflate { .. }
            | Self::MicroDetail { .. } => ModifierCategory::Filter,
            Self::EdgeFalloff { .. } | Self::Flip { .. } => ModifierCategory::Spatial,
        }
    }

    pub fn has_params(&self) -> bool {
        !matches!(self, Self::Invert | Self::AutoLevel | Self::DropToFloor)
    }

    pub fn description(&self) -> &'static str {
        match self {
            Self::Levels { .. } => "Remap input black/white points, midtone gamma, and output range",
            Self::AutoLevel => "Stretch the field's min..max dynamically to 0..1",
            Self::Clamp { .. } => "Hard-clamp elevations into [min, max]",
            Self::Equalize { .. } => "Histogram equalization for balanced elevation distribution",
            Self::Contrast { .. } => "Adjust contrast around an elevation pivot",
            Self::HeightScale { .. } => "Multiply height and add vertical offset",
            Self::DropToFloor => "Shift lowest elevation down to 0.0",
            Self::Invert => "Flip heights vertically (1.0 - h)",
            Self::SplineCurve { .. } => "Interactive multi-point monotone cubic spline remapping",
            Self::Curve { .. } => "Power-law gamma curve blended with original height",
            Self::BiasGain { .. } => "Schlick bias and gain shaping",
            Self::Terrace { .. } => "Step slopes into sharp plateaus and ledges",
            Self::Quantize { .. } => "Posterize elevations into discrete contour steps",
            Self::Fold { .. } => "Reflect peaks above a threshold downward",
            Self::Abs { .. } => "Mirror height around pivot to form sharp ridges or valleys",
            Self::Smooth { .. } => "Fast separable box blur smoothing",
            Self::Sharpen { .. } => "Unsharp-mask ridge enhancement",
            Self::Inflate { .. } => "Expand (+) or pinch/erode (-) crests morphologically",
            Self::MicroDetail { .. } => "Add fine procedural surface micro-relief noise",
            Self::EdgeFalloff { .. } => "Fade edges down to zero radially or as a border frame",
            Self::Flip { .. } => "Mirror the field horizontally and/or vertically",
        }
    }

    pub fn catalog() -> Vec<(&'static str, ModifierCategory, InlineModifier)> {
        vec![
            // Tone & Range
            (
                "Levels",
                ModifierCategory::Tone,
                Self::Levels {
                    in_min: 0.0,
                    in_max: 1.0,
                    gamma: 1.0,
                    out_min: 0.0,
                    out_max: 1.0,
                },
            ),
            ("Auto-Level", ModifierCategory::Tone, Self::AutoLevel),
            (
                "Clamp",
                ModifierCategory::Tone,
                Self::Clamp { min: 0.0, max: 1.0 },
            ),
            (
                "Equalize",
                ModifierCategory::Tone,
                Self::Equalize { strength: 0.75 },
            ),
            (
                "Contrast",
                ModifierCategory::Tone,
                Self::Contrast {
                    contrast: 1.35,
                    pivot: 0.5,
                },
            ),
            (
                "Scale / Offset",
                ModifierCategory::Tone,
                Self::HeightScale {
                    scale: 1.0,
                    offset: 0.0,
                },
            ),
            ("Drop to Floor", ModifierCategory::Tone, Self::DropToFloor),
            ("Invert", ModifierCategory::Tone, Self::Invert),
            // Shape & Sculpture
            (
                "Spline Curve",
                ModifierCategory::Shape,
                Self::SplineCurve {
                    points: vec![[0.0, 0.0], [0.32, 0.22], [0.68, 0.78], [1.0, 1.0]],
                },
            ),
            (
                "Curve Gamma",
                ModifierCategory::Shape,
                Self::Curve {
                    gamma: 1.25,
                    strength: 1.0,
                },
            ),
            (
                "Bias / Gain",
                ModifierCategory::Shape,
                Self::BiasGain {
                    bias: 0.5,
                    gain: 0.5,
                },
            ),
            (
                "Terrace",
                ModifierCategory::Shape,
                Self::Terrace {
                    steps: 8,
                    sharpness: 0.65,
                },
            ),
            (
                "Quantize",
                ModifierCategory::Shape,
                Self::Quantize {
                    levels: 12,
                    blend: 1.0,
                },
            ),
            (
                "Fold",
                ModifierCategory::Shape,
                Self::Fold {
                    threshold: 0.65,
                    strength: 1.0,
                },
            ),
            (
                "Abs / Ridge",
                ModifierCategory::Shape,
                Self::Abs {
                    pivot: 0.5,
                    invert: true,
                },
            ),
            // Filter & Surface
            (
                "Smooth",
                ModifierCategory::Filter,
                Self::Smooth { radius: 2 },
            ),
            (
                "Sharpen",
                ModifierCategory::Filter,
                Self::Sharpen { strength: 0.8 },
            ),
            (
                "Inflate / Pinch",
                ModifierCategory::Filter,
                Self::Inflate {
                    strength: 0.5,
                    radius: 2,
                },
            ),
            (
                "Micro Detail",
                ModifierCategory::Filter,
                Self::MicroDetail {
                    amplitude: 0.04,
                    frequency: 24.0,
                    seed: 42,
                },
            ),
            // Spatial
            (
                "Edge Falloff",
                ModifierCategory::Spatial,
                Self::EdgeFalloff {
                    width: 0.2,
                    power: 1.6,
                    radial: true,
                },
            ),
            (
                "Flip",
                ModifierCategory::Spatial,
                Self::Flip {
                    flip_x: true,
                    flip_y: false,
                },
            ),
        ]
    }

    pub fn default_like(&self) -> Self {
        match self {
            Self::Clamp { .. } => Self::Clamp { min: 0.0, max: 1.0 },
            Self::Invert => Self::Invert,
            Self::BiasGain { .. } => Self::BiasGain {
                bias: 0.5,
                gain: 0.5,
            },
            Self::AutoLevel => Self::AutoLevel,
            Self::Terrace { .. } => Self::Terrace {
                steps: 8,
                sharpness: 0.65,
            },
            Self::Smooth { .. } => Self::Smooth { radius: 2 },
            Self::Sharpen { .. } => Self::Sharpen { strength: 0.8 },
            Self::Flip { .. } => Self::Flip {
                flip_x: true,
                flip_y: false,
            },
            Self::DropToFloor => Self::DropToFloor,
            Self::Curve { .. } => Self::Curve {
                gamma: 1.25,
                strength: 1.0,
            },
            Self::Levels { .. } => Self::Levels {
                in_min: 0.0,
                in_max: 1.0,
                gamma: 1.0,
                out_min: 0.0,
                out_max: 1.0,
            },
            Self::SplineCurve { .. } => Self::SplineCurve {
                points: vec![[0.0, 0.0], [0.32, 0.22], [0.68, 0.78], [1.0, 1.0]],
            },
            Self::Equalize { .. } => Self::Equalize { strength: 0.75 },
            Self::Contrast { .. } => Self::Contrast {
                contrast: 1.35,
                pivot: 0.5,
            },
            Self::HeightScale { .. } => Self::HeightScale {
                scale: 1.0,
                offset: 0.0,
            },
            Self::Fold { .. } => Self::Fold {
                threshold: 0.65,
                strength: 1.0,
            },
            Self::Inflate { .. } => Self::Inflate {
                strength: 0.5,
                radius: 2,
            },
            Self::Abs { .. } => Self::Abs {
                pivot: 0.5,
                invert: true,
            },
            Self::Quantize { .. } => Self::Quantize {
                levels: 12,
                blend: 1.0,
            },
            Self::MicroDetail { .. } => Self::MicroDetail {
                amplitude: 0.04,
                frequency: 24.0,
                seed: 42,
            },
            Self::EdgeFalloff { .. } => Self::EdgeFalloff {
                width: 0.2,
                power: 1.6,
                radial: true,
            },
        }
    }

    pub fn hash_into<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Clamp { min, max } => {
                min.to_bits().hash(state);
                max.to_bits().hash(state);
            }
            Self::Invert | Self::AutoLevel | Self::DropToFloor => {}
            Self::BiasGain { bias, gain } => {
                bias.to_bits().hash(state);
                gain.to_bits().hash(state);
            }
            Self::Terrace { steps, sharpness } => {
                steps.hash(state);
                sharpness.to_bits().hash(state);
            }
            Self::Smooth { radius } => radius.hash(state),
            Self::Sharpen { strength } => strength.to_bits().hash(state),
            Self::Flip { flip_x, flip_y } => {
                flip_x.hash(state);
                flip_y.hash(state);
            }
            Self::Curve { gamma, strength } => {
                gamma.to_bits().hash(state);
                strength.to_bits().hash(state);
            }
            Self::Levels {
                in_min,
                in_max,
                gamma,
                out_min,
                out_max,
            } => {
                in_min.to_bits().hash(state);
                in_max.to_bits().hash(state);
                gamma.to_bits().hash(state);
                out_min.to_bits().hash(state);
                out_max.to_bits().hash(state);
            }
            Self::SplineCurve { points } => {
                points.len().hash(state);
                for p in points {
                    p[0].to_bits().hash(state);
                    p[1].to_bits().hash(state);
                }
            }
            Self::Equalize { strength } => strength.to_bits().hash(state),
            Self::Contrast { contrast, pivot } => {
                contrast.to_bits().hash(state);
                pivot.to_bits().hash(state);
            }
            Self::HeightScale { scale, offset } => {
                scale.to_bits().hash(state);
                offset.to_bits().hash(state);
            }
            Self::Fold {
                threshold,
                strength,
            } => {
                threshold.to_bits().hash(state);
                strength.to_bits().hash(state);
            }
            Self::Inflate { strength, radius } => {
                strength.to_bits().hash(state);
                radius.hash(state);
            }
            Self::Abs { pivot, invert } => {
                pivot.to_bits().hash(state);
                invert.hash(state);
            }
            Self::Quantize { levels, blend } => {
                levels.hash(state);
                blend.to_bits().hash(state);
            }
            Self::MicroDetail {
                amplitude,
                frequency,
                seed,
            } => {
                amplitude.to_bits().hash(state);
                frequency.to_bits().hash(state);
                seed.hash(state);
            }
            Self::EdgeFalloff {
                width,
                power,
                radial,
            } => {
                width.to_bits().hash(state);
                power.to_bits().hash(state);
                radial.hash(state);
            }
        }
    }
}

fn schlick_bias(t: f32, bias: f32) -> f32 {
    let b = bias.clamp(0.01, 0.99);
    t / (((1.0 / b) - 2.0) * (1.0 - t) + 1.0)
}

/// Fritsch-Carlson monotone cubic Hermite interpolation through `points` (C1 smooth, zero ringing).
pub fn eval_spline_curve(points: &[[f32; 2]], x: f32) -> f32 {
    if points.is_empty() {
        return x.clamp(0.0, 1.0);
    }
    let mut pts: Vec<[f32; 2]> = points
        .iter()
        .copied()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .collect();
    if pts.is_empty() {
        return x.clamp(0.0, 1.0);
    }
    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    if pts.len() == 1 {
        return pts[0][1].clamp(0.0, 1.0);
    }
    let n = pts.len();
    if x <= pts[0][0] {
        return pts[0][1].clamp(0.0, 1.0);
    }
    if x >= pts[n - 1][0] {
        return pts[n - 1][1].clamp(0.0, 1.0);
    }
    if n == 2 {
        let dx = (pts[1][0] - pts[0][0]).max(1e-6);
        let t = ((x - pts[0][0]) / dx).clamp(0.0, 1.0);
        return (pts[0][1] + (pts[1][1] - pts[0][1]) * t).clamp(0.0, 1.0);
    }

    let mut d = vec![0.0f32; n - 1];
    let mut h = vec![0.0f32; n - 1];
    for i in 0..(n - 1) {
        h[i] = (pts[i + 1][0] - pts[i][0]).max(1e-6);
        d[i] = (pts[i + 1][1] - pts[i][1]) / h[i];
    }

    let mut m = vec![0.0f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..(n - 1) {
        if d[i - 1] * d[i] > 0.0 {
            m[i] = 0.5 * (d[i - 1] + d[i]);
        } else {
            m[i] = 0.0;
        }
    }
    for i in 0..(n - 1) {
        if d[i].abs() < 1e-6 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let a = m[i] / d[i];
            let b = m[i + 1] / d[i];
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
    }

    let mut seg = 0usize;
    for i in 0..(n - 1) {
        if x >= pts[i][0] && x <= pts[i + 1][0] {
            seg = i;
            break;
        }
    }
    let dx = h[seg];
    let t = ((x - pts[seg][0]) / dx).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    (h00 * pts[seg][1] + h10 * dx * m[seg] + h01 * pts[seg + 1][1] + h11 * dx * m[seg + 1])
        .clamp(0.0, 1.0)
}

#[inline]
fn hash2_micro(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut x = (ix as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((iy as u32).wrapping_mul(668_265_263))
        ^ seed.wrapping_mul(1_442_695_041);
    x = (x ^ (x >> 13)).wrapping_mul(1_274_126_177);
    x ^= x >> 16;
    (x as f32) * (1.0 / 4_294_967_295.0)
}

#[inline]
fn vnoise_micro(x: f32, y: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2_micro(ix, iy, seed);
    let b = hash2_micro(ix + 1, iy, seed);
    let c = hash2_micro(ix, iy + 1, seed);
    let d = hash2_micro(ix + 1, iy + 1, seed);
    (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy
}

pub fn apply_inline_modifiers(data: &mut [f32], res: usize, mods: &[InlineModifier]) {
    if data.is_empty() || res == 0 || mods.is_empty() {
        return;
    }

    for m in mods {
        match m {
            InlineModifier::Clamp { min, max } => {
                let lo = min.min(*max);
                let hi = min.max(*max);
                data.par_iter_mut().for_each(|v| {
                    *v = if v.is_finite() {
                        v.clamp(lo, hi)
                    } else {
                        lo
                    };
                });
            }
            InlineModifier::Invert => {
                data.par_iter_mut().for_each(|v| {
                    *v = if v.is_finite() { 1.0 - *v } else { 0.0 };
                });
            }
            InlineModifier::BiasGain { bias, gain } => {
                let b = *bias;
                let g = gain.clamp(0.01, 0.99);
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
                    let biased = schlick_bias(t, b);
                    *v = if biased < 0.5 {
                        schlick_bias(2.0 * biased, g) * 0.5
                    } else {
                        0.5 + 0.5 * schlick_bias(2.0 * biased - 1.0, 1.0 - g)
                    };
                });
            }
            InlineModifier::AutoLevel => {
                let (min_v, max_v) =
                    data.iter()
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
                            if v.is_finite() {
                                (mn.min(v), mx.max(v))
                            } else {
                                (mn, mx)
                            }
                        });
                let span = (max_v - min_v).max(1e-6);
                if min_v.is_finite() && max_v.is_finite() {
                    data.par_iter_mut().for_each(|v| {
                        *v = if v.is_finite() {
                            ((*v - min_v) / span).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                    });
                }
            }
            InlineModifier::DropToFloor => {
                let min_v = data
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f32::INFINITY, f32::min);
                if min_v.is_finite() {
                    data.par_iter_mut().for_each(|v| {
                        *v = if v.is_finite() { *v - min_v } else { 0.0 };
                    });
                }
            }
            InlineModifier::Terrace { steps, sharpness } => {
                let s = (*steps).max(2) as f32;
                let sh = sharpness.clamp(0.0, 1.0);
                data.par_iter_mut().for_each(|v| {
                    let h = if v.is_finite() { *v } else { 0.0 };
                    let scaled = h.max(0.0) * s;
                    let base = scaled.floor();
                    let frac = scaled - base;
                    let stepped = (base + frac.powf(1.0 + sh * 4.0)) / s;
                    *v = h * (1.0 - sh) + stepped * sh;
                });
            }
            InlineModifier::Smooth { radius } => {
                // Fast separable 2-pass box blur
                let r = (*radius).clamp(1, 12) as isize;
                let src = data.to_vec();
                let mut tmp = vec![0.0f32; data.len()];
                tmp.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                    let row_off = y * res;
                    for x in 0..res {
                        let x0 = (x as isize - r).max(0) as usize;
                        let x1 = (x as isize + r).min(res as isize - 1) as usize;
                        let mut sum = 0.0f32;
                        for sx in x0..=x1 {
                            sum += src[row_off + sx];
                        }
                        row[x] = sum / (x1 - x0 + 1) as f32;
                    }
                });
                data.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                    let y0 = (y as isize - r).max(0) as usize;
                    let y1 = (y as isize + r).min(res as isize - 1) as usize;
                    let cnt = (y1 - y0 + 1) as f32;
                    for x in 0..res {
                        let mut sum = 0.0f32;
                        for sy in y0..=y1 {
                            sum += tmp[sy * res + x];
                        }
                        row[x] = sum / cnt;
                    }
                });
            }
            InlineModifier::Sharpen { strength } => {
                let src = data.to_vec();
                let st = strength.clamp(0.0, 4.0);
                data.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                    for x in 0..res {
                        let ym = y.saturating_sub(1);
                        let yp = (y + 1).min(res - 1);
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(res - 1);
                        let c = src[y * res + x];
                        let avg = (src[y * res + xm]
                            + src[y * res + xp]
                            + src[ym * res + x]
                            + src[yp * res + x])
                            * 0.25;
                        row[x] = (c + (c - avg) * st).clamp(0.0, 1.5);
                    }
                });
            }
            InlineModifier::Flip { flip_x, flip_y } => {
                let fx = *flip_x;
                let fy = *flip_y;
                if fx || fy {
                    let src = data.to_vec();
                    data.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                        let sy = if fy { res - 1 - y } else { y };
                        for x in 0..res {
                            let sx = if fx { res - 1 - x } else { x };
                            row[x] = src[sy * res + sx];
                        }
                    });
                }
            }
            InlineModifier::Curve { gamma, strength } => {
                let g = gamma.clamp(0.1, 5.0);
                let s = strength.clamp(0.0, 1.0);
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { v.clamp(0.0, 1.5) } else { 0.0 };
                    let curved = t.max(0.0).powf(g);
                    *v = t * (1.0 - s) + curved * s;
                });
            }
            InlineModifier::Levels {
                in_min,
                in_max,
                gamma,
                out_min,
                out_max,
            } => {
                let lo = (*in_min).clamp(0.0, 0.99);
                let hi = (*in_max).max(lo + 0.005).clamp(0.005, 1.0);
                let inv_span = 1.0 / (hi - lo);
                let inv_g = 1.0 / (*gamma).clamp(0.1, 4.0);
                let o0 = *out_min;
                let o1 = *out_max;
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { *v } else { 0.0 };
                    let norm = ((t - lo) * inv_span).clamp(0.0, 1.0);
                    let mid = norm.powf(inv_g);
                    *v = (o0 + (o1 - o0) * mid).clamp(-1.0, 2.0);
                });
            }
            InlineModifier::SplineCurve { points } => {
                // Build a 1024-sample LUT once so 4K heightfields evaluate instantaneously.
                const LUT_N: usize = 1024;
                let mut lut = [0.0f32; LUT_N];
                for (i, slot) in lut.iter_mut().enumerate() {
                    let x = i as f32 / (LUT_N - 1) as f32;
                    *slot = eval_spline_curve(points, x);
                }
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() {
                        v.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let f = t * (LUT_N - 1) as f32;
                    let i0 = (f.floor() as usize).min(LUT_N - 1);
                    let i1 = (i0 + 1).min(LUT_N - 1);
                    let frac = f - i0 as f32;
                    *v = lut[i0] + (lut[i1] - lut[i0]) * frac;
                });
            }
            InlineModifier::Equalize { strength } => {
                const BINS: usize = 1024;
                let s = strength.clamp(0.0, 1.0);
                if s <= 1e-4 {
                    continue;
                }
                let (min_v, max_v) =
                    data.iter()
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
                            if v.is_finite() {
                                (mn.min(v), mx.max(v))
                            } else {
                                (mn, mx)
                            }
                        });
                let span = max_v - min_v;
                if !min_v.is_finite() || !max_v.is_finite() || span <= 1e-6 {
                    continue;
                }
                let mut hist = [0u64; BINS];
                for &v in data.iter() {
                    if v.is_finite() {
                        let t = ((v - min_v) / span).clamp(0.0, 1.0);
                        let b = (t * (BINS - 1) as f32).round() as usize;
                        hist[b] += 1;
                    }
                }
                let total = hist.iter().sum::<u64>().max(1) as f32;
                let mut cdf = [0.0f32; BINS];
                let mut acc = 0u64;
                for i in 0..BINS {
                    acc += hist[i];
                    cdf[i] = acc as f32 / total;
                }
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() {
                        (((*v) - min_v) / span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let idx = (t * (BINS - 1) as f32).round() as usize;
                    let eq = cdf[idx];
                    let orig = if v.is_finite() { *v } else { 0.0 };
                    *v = orig + (eq - orig) * s;
                });
            }
            InlineModifier::Contrast { contrast, pivot } => {
                let c = contrast.clamp(0.0, 4.0);
                let pv = *pivot;
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { *v } else { 0.0 };
                    *v = ((t - pv) * c + pv).clamp(0.0, 1.5);
                });
            }
            InlineModifier::HeightScale { scale, offset } => {
                let sc = *scale;
                let off = *offset;
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { *v } else { 0.0 };
                    *v = (t * sc + off).clamp(-1.0, 2.0);
                });
            }
            InlineModifier::Fold {
                threshold,
                strength,
            } => {
                let th = *threshold;
                let s = strength.clamp(0.0, 1.0);
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { *v } else { 0.0 };
                    if t > th {
                        let folded = th - (t - th);
                        *v = (t + (folded - t) * s).clamp(0.0, 1.5);
                    }
                });
            }
            InlineModifier::Inflate { strength, radius } => {
                let s = strength.clamp(-1.0, 1.0);
                if s.abs() <= 1e-4 {
                    continue;
                }
                let r = (*radius).clamp(1, 8) as isize;
                let dilate = s > 0.0;
                let blend = s.abs();
                let src = data.to_vec();
                let mut tmp = vec![0.0f32; data.len()];
                tmp.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                    let row_off = y * res;
                    for x in 0..res {
                        let x0 = (x as isize - r).max(0) as usize;
                        let x1 = (x as isize + r).min(res as isize - 1) as usize;
                        let mut acc = src[row_off + x0];
                        for sx in (x0 + 1)..=x1 {
                            let val = src[row_off + sx];
                            acc = if dilate { acc.max(val) } else { acc.min(val) };
                        }
                        row[x] = acc;
                    }
                });
                data.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                    let y0 = (y as isize - r).max(0) as usize;
                    let y1 = (y as isize + r).min(res as isize - 1) as usize;
                    let row_off = y * res;
                    for x in 0..res {
                        let mut acc = tmp[y0 * res + x];
                        for sy in (y0 + 1)..=y1 {
                            let val = tmp[sy * res + x];
                            acc = if dilate { acc.max(val) } else { acc.min(val) };
                        }
                        let orig = src[row_off + x];
                        row[x] = orig + (acc - orig) * blend;
                    }
                });
            }
            InlineModifier::Abs { pivot, invert } => {
                let pv = *pivot;
                let inv = *invert;
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { *v } else { 0.0 };
                    let a = (t - pv).abs();
                    *v = if inv {
                        (pv - a).clamp(0.0, 1.5)
                    } else {
                        a.clamp(0.0, 1.5)
                    };
                });
            }
            InlineModifier::Quantize { levels, blend } => {
                let l = (*levels).max(2) as f32;
                let b = blend.clamp(0.0, 1.0);
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { *v } else { 0.0 };
                    let q = (t * l).round() / l;
                    *v = t + (q - t) * b;
                });
            }
            InlineModifier::MicroDetail {
                amplitude,
                frequency,
                seed,
            } => {
                let amp = *amplitude;
                let freq = (*frequency).max(0.5);
                let sd = *seed;
                let denom = (res.saturating_sub(1)).max(1) as f32;
                data.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                    let v = y as f32 / denom;
                    for (x, cell) in row.iter_mut().enumerate() {
                        let u = x as f32 / denom;
                        let n1 = vnoise_micro(u * freq, v * freq, sd) - 0.5;
                        let n2 = vnoise_micro(u * freq * 2.13, v * freq * 2.13, sd.wrapping_add(97))
                            - 0.5;
                        let delta = (n1 * 0.65 + n2 * 0.35) * amp * 2.0;
                        let cur = if cell.is_finite() { *cell } else { 0.0 };
                        *cell = (cur + delta).clamp(-1.0, 2.0);
                    }
                });
            }
            InlineModifier::EdgeFalloff {
                width,
                power,
                radial,
            } => {
                let w = (*width).clamp(0.02, 0.5);
                let pw = (*power).clamp(0.2, 6.0);
                let is_rad = *radial;
                let denom = (res.saturating_sub(1)).max(1) as f32;
                data.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                    let v = y as f32 / denom;
                    for (x, cell) in row.iter_mut().enumerate() {
                        let u = x as f32 / denom;
                        let edge_d = if is_rad {
                            let dx = (u - 0.5) * 2.0;
                            let dy = (v - 0.5) * 2.0;
                            (1.0 - (dx * dx + dy * dy).sqrt()).max(0.0) * 0.5
                        } else {
                            u.min(1.0 - u).min(v.min(1.0 - v))
                        };
                        let t = (edge_d / w).clamp(0.0, 1.0);
                        let sm = (t * t * (3.0 - 2.0 * t)).powf(pw);
                        let cur = if cell.is_finite() { *cell } else { 0.0 };
                        *cell = cur * sm;
                    }
                });
            }
        }
    }
}
