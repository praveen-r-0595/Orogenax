use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::time::UNIX_EPOCH;

use bytemuck::cast_slice;
use image::DynamicImage;

use crate::engine::buffers::{FieldFormat, GpuField};

pub fn file_fingerprint(path: &str) -> u64 {
    if path.trim().is_empty() {
        return 0;
    }
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    let mut hasher = DefaultHasher::new();
    meta.len().hash(&mut hasher);
    if let Ok(mtime) = meta.modified() {
        if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
            dur.as_secs().hash(&mut hasher);
            dur.subsec_nanos().hash(&mut hasher);
        }
    }
    hasher.finish()
}

fn resample_scalar_bilinear(
    src: &[f32],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity((dw * dh) as usize);
    for y in 0..dh {
        let v = y as f32 / (dh.max(2) - 1) as f32;
        let fy = v * (sh.max(2) - 1) as f32;
        let y0 = (fy.floor() as u32).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for x in 0..dw {
            let u = x as f32 / (dw.max(2) - 1) as f32;
            let fx = u * (sw.max(2) - 1) as f32;
            let x0 = (fx.floor() as u32).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;

            let a = src[(y0 * sw + x0) as usize];
            let b = src[(y0 * sw + x1) as usize];
            let c = src[(y1 * sw + x0) as usize];
            let d = src[(y1 * sw + x1) as usize];
            let ab = a + (b - a) * tx;
            let cd = c + (d - c) * tx;
            out.push(ab + (cd - ab) * ty);
        }
    }
    out
}

fn resample_rgba_bilinear(
    src: &[u8],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity((dw * dh * 4) as usize);
    for y in 0..dh {
        let v = y as f32 / (dh.max(2) - 1) as f32;
        let fy = v * (sh.max(2) - 1) as f32;
        let y0 = (fy.floor() as u32).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for x in 0..dw {
            let u = x as f32 / (dw.max(2) - 1) as f32;
            let fx = u * (sw.max(2) - 1) as f32;
            let x0 = (fx.floor() as u32).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;

            let p00 = ((y0 * sw + x0) * 4) as usize;
            let p10 = ((y0 * sw + x1) * 4) as usize;
            let p01 = ((y1 * sw + x0) * 4) as usize;
            let p11 = ((y1 * sw + x1) * 4) as usize;

            for c in 0..4 {
                let a = src[p00 + c] as f32;
                let b = src[p10 + c] as f32;
                let cc = src[p01 + c] as f32;
                let d = src[p11 + c] as f32;
                let ab = a + (b - a) * tx;
                let cd = cc + (d - cc) * tx;
                out.push((ab + (cd - ab) * ty).round().clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

pub fn load_external_field(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path_str: &str,
    resolution: u32,
    is_color: bool,
    normalize: bool,
    invert: bool,
    r16_size: u32,
) -> Result<GpuField, String> {
    let path = Path::new(path_str);
    if path_str.trim().is_empty() || !path.exists() {
        return Err("File path not found".to_string());
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "r16" || ext == "raw" {
        if is_color {
            return Err(".r16/.raw files only support scalar heightfields".to_string());
        }
        let bytes = std::fs::read(path).map_err(|e| format!("Failed to read {path_str}: {e}"))?;
        if bytes.len() < 8 {
            return Err("RAW heightmap file too small".to_string());
        }
        let count = bytes.len() / 2;
        let side = (count as f64).sqrt().round() as usize;
        let (sw, sh) = if side * side == count && side >= 2 {
            (side as u32, side as u32)
        } else {
            let s = r16_size.max(2);
            (s, s)
        };
        let need = (sw * sh) as usize;
        let mut src = Vec::with_capacity(need);
        for chunk in bytes.chunks_exact(2).take(need) {
            let u = u16::from_le_bytes([chunk[0], chunk[1]]);
            src.push(u as f32 / 65535.0);
        }
        if src.len() < need {
            src.resize(need, 0.0);
        }
        let mut resampled = resample_scalar_bilinear(&src, sw, sh, resolution, resolution);
        finalize_scalar(&mut resampled, normalize, invert);
        let field = GpuField::create_storage(
            device,
            resolution,
            resolution,
            FieldFormat::ScalarF32,
            "file-input-r16",
        );
        queue.write_buffer(&field.buffer, 0, cast_slice(&resampled));
        return Ok(field);
    }

    let img = image::open(path).map_err(|e| format!("Failed to open image {path_str}: {e}"))?;
    let sw = img.width().max(1);
    let sh = img.height().max(1);

    if is_color {
        let rgba = img.to_rgba8();
        let resampled = resample_rgba_bilinear(rgba.as_raw(), sw, sh, resolution, resolution);
        let field = GpuField::create_storage(
            device,
            resolution,
            resolution,
            FieldFormat::RgbaU8Packed,
            "file-input-color",
        );
        queue.write_buffer(&field.buffer, 0, &resampled);
        Ok(field)
    } else {
        let l16 = match img {
            DynamicImage::ImageLuma16(buf) => buf,
            other => other.to_luma16(),
        };
        let src: Vec<f32> = l16.as_raw().iter().map(|&v| v as f32 / 65535.0).collect();
        let mut resampled = resample_scalar_bilinear(&src, sw, sh, resolution, resolution);
        finalize_scalar(&mut resampled, normalize, invert);
        let field = GpuField::create_storage(
            device,
            resolution,
            resolution,
            FieldFormat::ScalarF32,
            "file-input-scalar",
        );
        queue.write_buffer(&field.buffer, 0, cast_slice(&resampled));
        Ok(field)
    }
}

fn finalize_scalar(data: &mut [f32], normalize: bool, invert: bool) {
    if normalize && !data.is_empty() {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in data.iter() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let span = max_v - min_v;
        if span > 1e-6 {
            for v in data.iter_mut() {
                *v = (*v - min_v) / span;
            }
        }
    }
    if invert {
        for v in data.iter_mut() {
            *v = 1.0 - *v;
        }
    }
}
