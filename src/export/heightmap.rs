use std::fs::File;
use std::io::Write;
use std::path::Path;

use image::{ImageBuffer, Luma, Rgba};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ByteOrder {
    #[default]
    LittleEndian,
    BigEndian,
}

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
    save_heightmap_r16_endian(path, data, normalize, ByteOrder::LittleEndian)
}

pub fn save_heightmap_r16_endian(
    path: &Path,
    data: &[f32],
    normalize: bool,
    endian: ByteOrder,
) -> Result<(), String> {
    let samples = to_u16_samples(data, normalize);
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        match endian {
            ByteOrder::LittleEndian => bytes.extend_from_slice(&s.to_le_bytes()),
            ByteOrder::BigEndian => bytes.extend_from_slice(&s.to_be_bytes()),
        }
    }
    let mut file =
        File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    file.write_all(&bytes)
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub fn save_heightmap_exr32(
    path: &Path,
    data: &[f32],
    width: u32,
    height: u32,
) -> Result<(), String> {
    use exr::prelude::{
        Encoding, Image, Layer, LayerAttributes, SpecificChannels, Vec2 as ExrVec2, WritableImage,
    };
    let w = width as usize;
    let h = height as usize;
    if data.len() != w * h {
        return Err("EXR heightmap dimensions do not match data buffer length".to_string());
    }
    let image = Image::from_layer(Layer::new(
        (w, h),
        LayerAttributes::named("height"),
        Encoding::FAST_LOSSLESS,
        SpecificChannels::build()
            .with_channel("Y")
            .with_pixels(|pos: ExrVec2<usize>| {
                let v = data[pos.y() * w + pos.x()];
                (if v.is_finite() { v } else { 0.0f32 },)
            }),
    ));
    image
        .write()
        .to_file(path)
        .map_err(|e| format!("Failed to save EXR {}: {e}", path.display()))
}

pub fn save_heightmap_tiff32(
    path: &Path,
    data: &[f32],
    width: u32,
    height: u32,
) -> Result<(), String> {
    let expected = (width as usize) * (height as usize);
    if data.len() != expected {
        return Err("TIFF heightmap dimensions do not match data buffer length".to_string());
    }
    let pixel_bytes_len = (expected * 4) as u32;
    let strip_offset: u32 = 8;
    let ifd_offset: u32 = strip_offset + pixel_bytes_len;

    let mut out = Vec::with_capacity(ifd_offset as usize + 128);
    // TIFF Header: II (little endian), magic 42, IFD offset
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());

    // Raw 32-bit IEEE float pixel payload
    for &v in data {
        let safe = if v.is_finite() { v } else { 0.0f32 };
        out.extend_from_slice(&safe.to_le_bytes());
    }

    // 10 IFD entries (sorted ascending by tag ID)
    out.extend_from_slice(&10u16.to_le_bytes());
    let entries: [(u16, u16, u32, u32); 10] = [
        (256, 4, 1, width),           // ImageWidth (LONG)
        (257, 4, 1, height),          // ImageLength (LONG)
        (258, 3, 1, 32),              // BitsPerSample (SHORT = 32)
        (259, 3, 1, 1),               // Compression (None)
        (262, 3, 1, 1),               // PhotometricInterpretation (BlackIsZero)
        (273, 4, 1, strip_offset),    // StripOffsets
        (277, 3, 1, 1),               // SamplesPerPixel
        (278, 4, 1, height),          // RowsPerStrip
        (279, 4, 1, pixel_bytes_len), // StripByteCounts
        (339, 3, 1, 3),               // SampleFormat (IEEEFP = 3)
    ];
    for (tag, typ, count, val) in entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&typ.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // Next IFD = none

    let mut file =
        File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    file.write_all(&out)
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

pub fn save_rgba_tga(
    path: &Path,
    rgba_bytes: &[u8],
    width: u32,
    height: u32,
) -> Result<(), String> {
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(width, height, rgba_bytes.to_vec())
            .ok_or_else(|| "RGBA TGA dimensions do not match buffer length".to_string())?;
    img.save_with_format(path, image::ImageFormat::Tga)
        .map_err(|e| format!("Failed to save {}: {e}", path.display()))
}

pub fn save_rgba_raw(path: &Path, rgba_bytes: &[u8]) -> Result<(), String> {
    let mut file =
        File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    file.write_all(rgba_bytes)
        .map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

fn sample_h_clamped(heights: &[f32], res: usize, x: isize, y: isize) -> f32 {
    let cx = x.clamp(0, res as isize - 1) as usize;
    let cy = y.clamp(0, res as isize - 1) as usize;
    let v = heights[cy * res + cx];
    if v.is_finite() { v } else { 0.0 }
}

pub fn compute_tangent_normal_rgba(
    heights: &[f32],
    res: u32,
    height_scale: f32,
    directx_y_minus: bool,
) -> Vec<u8> {
    let r = res as usize;
    let mut out = vec![0u8; r * r * 4];
    out.par_chunks_mut(r * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for x in 0..r {
                let xi = x as isize;
                let dhdx = (sample_h_clamped(heights, r, xi + 1, yi)
                    - sample_h_clamped(heights, r, xi - 1, yi))
                    * (r as f32)
                    * 0.5
                    * height_scale;
                let dhdy = (sample_h_clamped(heights, r, xi, yi + 1)
                    - sample_h_clamped(heights, r, xi, yi - 1))
                    * (r as f32)
                    * 0.5
                    * height_scale;
                let ny = if directx_y_minus { dhdy } else { -dhdy };
                let len = (dhdx * dhdx + ny * ny + 1.0).sqrt().max(1e-6);
                let nx = -dhdx / len;
                let nny = ny / len;
                let nz = 1.0 / len;
                let base = x * 4;
                row[base] = ((nx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 1] = ((nny * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 2] = ((nz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 3] = 255;
            }
        });
    out
}

pub fn compute_world_normal_rgba(
    heights: &[f32],
    res: u32,
    height_scale: f32,
    directx_y_minus: bool,
) -> Vec<u8> {
    let r = res as usize;
    let mut out = vec![0u8; r * r * 4];
    out.par_chunks_mut(r * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for x in 0..r {
                let xi = x as isize;
                let dhdx = (sample_h_clamped(heights, r, xi + 1, yi)
                    - sample_h_clamped(heights, r, xi - 1, yi))
                    * (r as f32)
                    * 0.5
                    * height_scale;
                let dhdz = (sample_h_clamped(heights, r, xi, yi + 1)
                    - sample_h_clamped(heights, r, xi, yi - 1))
                    * (r as f32)
                    * 0.5
                    * height_scale;
                let len = (dhdx * dhdx + dhdz * dhdz + 1.0).sqrt().max(1e-6);
                let wx = -dhdx / len;
                let wy = 1.0 / len;
                let wz = (if directx_y_minus { dhdz } else { -dhdz }) / len;
                let base = x * 4;
                row[base] = ((wx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 1] = ((wy * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 2] = ((wz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 3] = 255;
            }
        });
    out
}

pub fn compute_cavity_map(heights: &[f32], res: u32) -> Vec<f32> {
    let r = res as usize;
    (0..r * r)
        .into_par_iter()
        .map(|idx| {
            let x = (idx % r) as isize;
            let y = (idx / r) as isize;
            let hc = sample_h_clamped(heights, r, x, y);
            let mut sum = 0.0f32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    sum += sample_h_clamped(heights, r, x + dx, y + dy);
                }
            }
            let avg = sum / 24.0;
            ((hc - avg) * (r as f32) * 0.14 + 0.5).clamp(0.0, 1.0)
        })
        .collect()
}

pub fn compute_curvature_map(heights: &[f32], res: u32) -> Vec<f32> {
    let r = res as usize;
    (0..r * r)
        .into_par_iter()
        .map(|idx| {
            let x = (idx % r) as isize;
            let y = (idx / r) as isize;
            let hc = sample_h_clamped(heights, r, x, y);
            let avg = (sample_h_clamped(heights, r, x - 1, y)
                + sample_h_clamped(heights, r, x + 1, y)
                + sample_h_clamped(heights, r, x, y - 1)
                + sample_h_clamped(heights, r, x, y + 1))
                * 0.25;
            ((hc - avg).abs() * (r as f32) * 0.25).clamp(0.0, 1.0)
        })
        .collect()
}

pub fn compute_flow_rg_rgba(heights: &[f32], res: u32) -> Vec<u8> {
    let r = res as usize;
    let mut out = vec![0u8; r * r * 4];
    out.par_chunks_mut(r * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for x in 0..r {
                let xi = x as isize;
                let dhdx = (sample_h_clamped(heights, r, xi + 1, yi)
                    - sample_h_clamped(heights, r, xi - 1, yi))
                    * (r as f32)
                    * 0.5;
                let dhdy = (sample_h_clamped(heights, r, xi, yi + 1)
                    - sample_h_clamped(heights, r, xi, yi - 1))
                    * (r as f32)
                    * 0.5;
                let mag = (dhdx * dhdx + dhdy * dhdy).sqrt();
                let (fx, fy) = if mag > 1e-6 {
                    (-dhdx / mag, -dhdy / mag)
                } else {
                    (0.0, 0.0)
                };
                let base = x * 4;
                row[base] = ((fx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 1] = ((fy * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 2] = (mag.clamp(0.0, 1.0) * 255.0).round() as u8;
                row[base + 3] = 255;
            }
        });
    out
}

pub fn compute_biome_id_png8(heights: &[f32], res: u32, height_scale: f32) -> Vec<f32> {
    let r = res as usize;
    (0..r * r)
        .into_par_iter()
        .map(|idx| {
            let x = (idx % r) as isize;
            let y = (idx / r) as isize;
            let h = sample_h_clamped(heights, r, x, y);
            let dhdx = (sample_h_clamped(heights, r, x + 1, y)
                - sample_h_clamped(heights, r, x - 1, y))
                * (r as f32)
                * 0.5
                * height_scale;
            let dhdy = (sample_h_clamped(heights, r, x, y + 1)
                - sample_h_clamped(heights, r, x, y - 1))
                * (r as f32)
                * 0.5
                * height_scale;
            let slope = (dhdx * dhdx + dhdy * dhdy).sqrt().atan().to_degrees();
            // Discrete class encoded cleanly as integer multiples of 1/255 when saved via save_mask_png8
            let id: u8 = if h < 0.08 {
                3 // Sand/Beach
            } else if slope > 38.0 {
                2 // Rock/Cliff
            } else if h > 0.72 && slope < 48.0 {
                5 // Snow
            } else if h < 0.36 {
                0 // Grass
            } else {
                1 // Dirt/Alpine Soil
            };
            id as f32 / 255.0
        })
        .collect()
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

pub fn save_mask_u8_slice(
    path: &Path,
    bytes: &[u8],
    width: u32,
    height: u32,
) -> Result<(), String> {
    let img: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, bytes.to_vec())
        .ok_or_else(|| "U8 mask dimensions do not match buffer length".to_string())?;
    img.save(path)
        .map_err(|e| format!("Failed to save {}: {e}", path.display()))
}

pub fn resample_scalar_bilinear(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    if src.is_empty() || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return vec![0.0; (dst_w * dst_h) as usize];
    }
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0.0f32; dw * dh];
    out.par_chunks_mut(dw).enumerate().for_each(|(y, row)| {
        let v = if dst_h > 1 { y as f32 / (dst_h - 1) as f32 } else { 0.0 };
        let fy = v * (src_h - 1) as f32;
        let y0 = (fy.floor() as u32).min(src_h - 1);
        let y1 = (y0 + 1).min(src_h - 1);
        let ty = fy - y0 as f32;
        for (x, dst_px) in row.iter_mut().enumerate() {
            let u = if dst_w > 1 { x as f32 / (dst_w - 1) as f32 } else { 0.0 };
            let fx = u * (src_w - 1) as f32;
            let x0 = (fx.floor() as u32).min(src_w - 1);
            let x1 = (x0 + 1).min(src_w - 1);
            let tx = fx - x0 as f32;
            let h00 = src[(y0 * src_w + x0) as usize];
            let h10 = src[(y0 * src_w + x1) as usize];
            let h01 = src[(y1 * src_w + x0) as usize];
            let h11 = src[(y1 * src_w + x1) as usize];
            let a = h00 + (h10 - h00) * tx;
            let b = h01 + (h11 - h01) * tx;
            let val = a + (b - a) * ty;
            *dst_px = if val.is_finite() { val } else { 0.0 };
        }
    });
    out
}

pub fn resample_rgba_bilinear(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    if src.len() < (src_w * src_h * 4) as usize || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return vec![0; (dst_w * dst_h * 4) as usize];
    }
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh * 4];
    out.par_chunks_mut(dw * 4).enumerate().for_each(|(y, row)| {
        let v = if dst_h > 1 { y as f32 / (dst_h - 1) as f32 } else { 0.0 };
        let fy = v * (src_h - 1) as f32;
        let y0 = (fy.floor() as u32).min(src_h - 1);
        let y1 = (y0 + 1).min(src_h - 1);
        let ty = fy - y0 as f32;
        for x in 0..dw {
            let u = if dst_w > 1 { x as f32 / (dst_w - 1) as f32 } else { 0.0 };
            let fx = u * (src_w - 1) as f32;
            let x0 = (fx.floor() as u32).min(src_w - 1);
            let x1 = (x0 + 1).min(src_w - 1);
            let tx = fx - x0 as f32;
            let i00 = ((y0 * src_w + x0) * 4) as usize;
            let i10 = ((y0 * src_w + x1) * 4) as usize;
            let i01 = ((y1 * src_w + x0) * 4) as usize;
            let i11 = ((y1 * src_w + x1) * 4) as usize;
            let base = x * 4;
            for c in 0..4 {
                let a = src[i00 + c] as f32 + (src[i10 + c] as f32 - src[i00 + c] as f32) * tx;
                let b = src[i01 + c] as f32 + (src[i11 + c] as f32 - src[i01 + c] as f32) * tx;
                row[base + c] = (a + (b - a) * ty).round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    out
}
