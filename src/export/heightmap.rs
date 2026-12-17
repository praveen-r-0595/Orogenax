use std::fs::File;
use std::io::Write;
use std::path::Path;

use image::{ImageBuffer, Luma, Rgba};

pub fn compute_min_max(data: &[f32]) -> (f32, f32) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in data {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        (0.0, 1.0)
    } else {
        (min_v, max_v)
    }
}

fn to_u16_samples(data: &[f32], normalize: bool) -> Vec<u16> {
    let (min_v, max_v) = if normalize {
        compute_min_max(data)
    } else {
        (0.0, 1.0)
    };
    let span = (max_v - min_v).max(1e-6);
    data.iter()
        .map(|&v| {
            let t = if v.is_finite() {
                ((v - min_v) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (t * 65535.0).round() as u16
        })
        .collect()
}

pub fn save_heightmap_png16(
    path: &Path,
    data: &[f32],
    width: u32,
    height: u32,
    normalize: bool,
) -> Result<(), String> {
    let samples = to_u16_samples(data, normalize);
    let img: ImageBuffer<Luma<u16>, Vec<u16>> = ImageBuffer::from_raw(width, height, samples)
        .ok_or_else(|| "Heightmap dimensions do not match data buffer length".to_string())?;
    img.save(path)
        .map_err(|e| format!("Failed to save {}: {e}", path.display()))
}

pub fn save_heightmap_r16(path: &Path, data: &[f32], normalize: bool) -> Result<(), String> {
    let samples = to_u16_samples(data, normalize);
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    let mut file =
        File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    file.write_all(&bytes)
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub fn save_rgba_png(
    path: &Path,
    rgba_bytes: &[u8],
    width: u32,
    height: u32,
) -> Result<(), String> {
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(width, height, rgba_bytes.to_vec())
            .ok_or_else(|| "RGBA dimensions do not match buffer length".to_string())?;
    img.save(path)
        .map_err(|e| format!("Failed to save {}: {e}", path.display()))
}

pub fn save_mask_png8(
    path: &Path,
    data: &[f32],
    width: u32,
    height: u32,
) -> Result<(), String> {
    let bytes: Vec<u8> = data
        .iter()
        .map(|&v| {
            let t = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
            (t * 255.0).round() as u8
        })
        .collect();
    let img: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, bytes)
        .ok_or_else(|| "Mask dimensions do not match buffer length".to_string())?;
    img.save(path)
        .map_err(|e| format!("Failed to save {}: {e}", path.display()))
}
