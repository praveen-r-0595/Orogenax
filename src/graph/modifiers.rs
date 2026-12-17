use std::hash::{Hash, Hasher};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum InlineModifier {
    Clamp { min: f32, max: f32 },
    Invert,
    BiasGain { bias: f32, gain: f32 },
    AutoLevel,
    Terrace { steps: u32, sharpness: f32 },
    Smooth { radius: u32 },
    Sharpen { strength: f32 },
    Flip { flip_x: bool, flip_y: bool },
    DropToFloor,
    Curve { gamma: f32, strength: f32 },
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
        }
    }
}

fn schlick_bias(t: f32, bias: f32) -> f32 {
    let b = bias.clamp(0.01, 0.99);
    t / (((1.0 / b) - 2.0) * (1.0 - t) + 1.0)
}

pub fn apply_inline_modifiers(data: &mut [f32], res: usize, mods: &[InlineModifier]) {
    if data.is_empty() || res == 0 || mods.is_empty() {
        return;
    }

    for m in mods {
        match *m {
            InlineModifier::Clamp { min, max } => {
                let lo = min.min(max);
                let hi = min.max(max);
                data.par_iter_mut().for_each(|v| {
                    *v = if v.is_finite() { v.clamp(lo, hi) } else { lo };
                });
            }
            InlineModifier::Invert => {
                data.par_iter_mut().for_each(|v| {
                    *v = if v.is_finite() { 1.0 - *v } else { 0.0 };
                });
            }
            InlineModifier::BiasGain { bias, gain } => {
                let g = gain.clamp(0.01, 0.99);
                data.par_iter_mut().for_each(|v| {
                    let t = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
                    let biased = schlick_bias(t, bias);
                    *v = if biased < 0.5 {
                        schlick_bias(2.0 * biased, g) * 0.5
                    } else {
                        0.5 + 0.5 * schlick_bias(2.0 * biased - 1.0, 1.0 - g)
                    };
                });
            }
            InlineModifier::AutoLevel => {
                let (min_v, max_v) = data.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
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
                let min_v = data.iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min);
                if min_v.is_finite() {
                    data.par_iter_mut().for_each(|v| {
                        *v = if v.is_finite() { *v - min_v } else { 0.0 };
                    });
                }
            }
            InlineModifier::Terrace { steps, sharpness } => {
                let s = (steps.max(2)) as f32;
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
                let r = radius.clamp(1, 6) as isize;
                let src = data.to_vec();
                data.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                    for x in 0..res {
                        let mut sum = 0.0f32;
                        let mut cnt = 0.0f32;
                        for dy in -r..=r {
                            let cy = (y as isize + dy).clamp(0, res as isize - 1) as usize;
                            for dx in -r..=r {
                                let cx = (x as isize + dx).clamp(0, res as isize - 1) as usize;
                                sum += src[cy * res + cx];
                                cnt += 1.0;
                            }
                        }
                        row[x] = sum / cnt.max(1.0);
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
                        let avg = (src[y * res + xm] + src[y * res + xp] + src[ym * res + x] + src[yp * res + x])
                            * 0.25;
                        row[x] = (c + (c - avg) * st).clamp(0.0, 1.5);
                    }
                });
            }
            InlineModifier::Flip { flip_x, flip_y } => {
                if flip_x || flip_y {
                    let src = data.to_vec();
                    data.par_chunks_mut(res).enumerate().for_each(|(y, row)| {
                        let sy = if flip_y { res - 1 - y } else { y };
                        for x in 0..res {
                            let sx = if flip_x { res - 1 - x } else { x };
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
        }
    }
}
