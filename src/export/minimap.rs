use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::engine::gameplay::subdivide_spline_curve;
use crate::export::heightmap::{resample_rgba_bilinear, save_rgba_png};
use crate::export::mesh_export::sample_height_bilinear;
use crate::graph::node::{SplineKind, TerrainNode};
use crate::graph::GraphDoc;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MinimapOptions {
    pub size: u32,
    pub contour_interval_m: f32,
    pub major_contour_every: u32,
    pub water_level: f32,
    pub tile_zoom_levels: u32,
}

impl Default for MinimapOptions {
    fn default() -> Self {
        Self {
            size: 1024,
            contour_interval_m: 25.0,
            major_contour_every: 4,
            water_level: 0.22,
            tile_zoom_levels: 2,
        }
    }
}

fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn blend_rgba_pixel(buf: &mut [u8], w: usize, h: usize, px: i32, py: i32, col: [u8; 3], alpha: f32) {
    if px < 0 || py < 0 || px >= w as i32 || py >= h as i32 {
        return;
    }
    let idx = (py as usize * w + px as usize) * 4;
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    buf[idx] = (buf[idx] as f32 * inv + col[0] as f32 * a).round() as u8;
    buf[idx + 1] = (buf[idx + 1] as f32 * inv + col[1] as f32 * a).round() as u8;
    buf[idx + 2] = (buf[idx + 2] as f32 * inv + col[2] as f32 * a).round() as u8;
    buf[idx + 3] = 255;
}

fn draw_disc(buf: &mut [u8], w: usize, h: usize, cx: f32, cy: f32, radius: f32, col: [u8; 3], alpha: f32) {
    let r_i = radius.ceil() as i32;
    let x0 = (cx.floor() as i32 - r_i).max(0);
    let x1 = (cx.ceil() as i32 + r_i).min(w as i32 - 1);
    let y0 = (cy.floor() as i32 - r_i).max(0);
    let y1 = (cy.ceil() as i32 + r_i).min(h as i32 - 1);
    let r2 = radius * radius;
    for py in y0..=y1 {
        for px in x0..=x1 {
            let dx = px as f32 - cx;
            let dy = py as f32 - cy;
            let d2 = dx * dx + dy * dy;
            if d2 <= r2 {
                let edge = ((radius - d2.sqrt()).clamp(0.0, 1.0)) * alpha;
                blend_rgba_pixel(buf, w, h, px, py, col, edge);
            }
        }
    }
}

fn draw_segment(
    buf: &mut [u8],
    w: usize,
    h: usize,
    a: [f32; 2],
    b: [f32; 2],
    radius: f32,
    col: [u8; 3],
    alpha: f32,
) {
    let ax = a[0] * (w - 1) as f32;
    let ay = a[1] * (h - 1) as f32;
    let bx = b[0] * (w - 1) as f32;
    let by = b[1] * (h - 1) as f32;
    let dist = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt();
    let steps = (dist * 1.5).ceil().max(1.0) as usize;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        draw_disc(buf, w, h, ax + (bx - ax) * t, ay + (by - ay) * t, radius, col, alpha);
    }
}

pub fn render_tactical_minimap(
    heights: &[f32],
    res: u32,
    world_size: f32,
    height_scale: f32,
    river_mask: Option<&[f32]>,
    road_splines: &[Vec<[f32; 2]>],
    poi_markers: &[([f32; 2], f32)],
    opts: &MinimapOptions,
) -> Vec<u8> {
    let out_size = opts.size.clamp(128, 4096) as usize;
    let mut out = vec![0u8; out_size * out_size * 4];
    let inv = 1.0 / (out_size - 1).max(1) as f32;
    let eps = inv;
    let step_world = world_size * inv;
    let contour_step_m = opts.contour_interval_m.max(2.0);
    let major_every = opts.major_contour_every.max(2) as i32;
    let water = opts.water_level.clamp(0.0, 0.9);

    out.par_chunks_mut(out_size * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let v = y as f32 * inv;
            let vn = (v + inv).min(1.0);
            for x in 0..out_size {
                let u = x as f32 * inv;
                let un = (u + inv).min(1.0);

                let h = sample_height_bilinear(heights, res, res, u, v);
                let hr = sample_height_bilinear(heights, res, res, un, v);
                let hd = sample_height_bilinear(heights, res, res, u, vn);
                let hl = sample_height_bilinear(heights, res, res, (u - eps).max(0.0), v);
                let hu = sample_height_bilinear(heights, res, res, u, (v - eps).max(0.0));

                let dhdx = (hr - hl) * height_scale / (2.0 * step_world.max(1e-4));
                let dhdz = (hd - hu) * height_scale / (2.0 * step_world.max(1e-4));
                let nrm_len = (dhdx * dhdx + dhdz * dhdz + 1.0).sqrt();
                let nx = -dhdx / nrm_len;
                let ny = 1.0 / nrm_len;
                let nz = -dhdz / nrm_len;
                // NW key light (-0.55, 0.65, -0.52)
                let shade = (nx * -0.55 + ny * 0.65 + nz * -0.52).clamp(0.15, 1.0);
                let shade_gain = 0.72 + 0.42 * shade;

                let mut rgb = if h <= water {
                    let depth_t = ((water - h) / water.max(0.05)).clamp(0.0, 1.0);
                    lerp_rgb([48.0, 118.0, 148.0], [20.0, 56.0, 92.0], depth_t)
                } else {
                    let land_t = ((h - water) / (1.0 - water).max(0.05)).clamp(0.0, 1.0);
                    let base = if land_t < 0.08 {
                        lerp_rgb([204.0, 194.0, 152.0], [118.0, 156.0, 94.0], land_t / 0.08)
                    } else if land_t < 0.45 {
                        lerp_rgb([118.0, 156.0, 94.0], [156.0, 146.0, 102.0], (land_t - 0.08) / 0.37)
                    } else if land_t < 0.78 {
                        lerp_rgb([156.0, 146.0, 102.0], [134.0, 128.0, 122.0], (land_t - 0.45) / 0.33)
                    } else {
                        lerp_rgb([134.0, 128.0, 122.0], [236.0, 240.0, 245.0], (land_t - 0.78) / 0.22)
                    };
                    [base[0] * shade_gain, base[1] * shade_gain, base[2] * shade_gain]
                };

                // Contour lines above water
                if h > water {
                    let bin_c = (h * height_scale / contour_step_m).floor() as i32;
                    let bin_r = (hr * height_scale / contour_step_m).floor() as i32;
                    let bin_d = (hd * height_scale / contour_step_m).floor() as i32;
                    if bin_c != bin_r || bin_c != bin_d {
                        let major = bin_c.max(bin_r).max(bin_d) % major_every == 0;
                        let ink_alpha = if major { 0.48 } else { 0.18 };
                        rgb = lerp_rgb(rgb, [36.0, 32.0, 28.0], ink_alpha);
                    }
                }

                // Coastline outline
                let wet_c = h <= water;
                if wet_c != (hr <= water) || wet_c != (hd <= water) {
                    rgb = lerp_rgb(rgb, [24.0, 42.0, 58.0], 0.85);
                }

                // River network overlay
                if let Some(rmask) = river_mask {
                    let rv = sample_height_bilinear(rmask, res, res, u, v);
                    if rv > 0.14 {
                        let rt = ((rv - 0.14) / 0.45).clamp(0.25, 0.92);
                        rgb = lerp_rgb(rgb, [54.0, 136.0, 214.0], rt);
                    }
                }

                let base = x * 4;
                row[base] = rgb[0].round().clamp(0.0, 255.0) as u8;
                row[base + 1] = rgb[1].round().clamp(0.0, 255.0) as u8;
                row[base + 2] = rgb[2].round().clamp(0.0, 255.0) as u8;
                row[base + 3] = 255;
            }
        });

    // Road splines: dark outline + amber center
    let road_w = (out_size as f32 * 0.004).clamp(1.8, 5.0);
    for spline in road_splines {
        for seg in spline.windows(2) {
            draw_segment(&mut out, out_size, out_size, seg[0], seg[1], road_w + 1.2, [42, 34, 26], 0.85);
        }
        for seg in spline.windows(2) {
            draw_segment(&mut out, out_size, out_size, seg[0], seg[1], road_w * 0.75, [238, 198, 112], 0.95);
        }
    }

    // POI zone tactical markers
    for &(center, radius_uv) in poi_markers {
        let cx = center[0].clamp(0.0, 1.0) * (out_size - 1) as f32;
        let cy = center[1].clamp(0.0, 1.0) * (out_size - 1) as f32;
        let ring_r = (radius_uv * out_size as f32).clamp(6.0, out_size as f32 * 0.25);
        let segs = 48;
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let p0 = [
                (cx + a0.cos() * ring_r) / (out_size - 1) as f32,
                (cy + a0.sin() * ring_r) / (out_size - 1) as f32,
            ];
            let p1 = [
                (cx + a1.cos() * ring_r) / (out_size - 1) as f32,
                (cy + a1.sin() * ring_r) / (out_size - 1) as f32,
            ];
            draw_segment(&mut out, out_size, out_size, p0, p1, 1.4, [242, 92, 68], 0.85);
        }
        draw_disc(&mut out, out_size, out_size, cx, cy, 4.0, [255, 240, 210], 0.95);
    }

    out
}

pub fn export_minimap_pack(
    output_dir: &Path,
    heights: &[f32],
    res: u32,
    world_size: f32,
    height_scale: f32,
    river_mask: Option<&[f32]>,
    doc: &GraphDoc,
    opts: &MinimapOptions,
) -> Result<Vec<String>, String> {
    let mut road_splines = Vec::new();
    let mut poi_markers = Vec::new();

    for (_, node) in doc.snarl.node_ids() {
        match node {
            TerrainNode::Spline {
                kind: SplineKind::Road,
                points,
                smoothness,
                curve_mode,
                closed,
                point_attrs,
                ..
            } => {
                let sub = subdivide_spline_curve(points, point_attrs, *curve_mode, *closed, *smoothness);
                if sub.len() >= 2 {
                    road_splines.push(sub.into_iter().map(|(pt, _)| pt).collect());
                }
            }
            TerrainNode::PoiZone { center, radius, .. } => {
                poi_markers.push((*center, *radius));
            }
            _ => {}
        }
    }

    let size = opts.size.clamp(128, 4096);
    let rgba = render_tactical_minimap(
        heights,
        res,
        world_size,
        height_scale,
        river_mask,
        &road_splines,
        &poi_markers,
        opts,
    );

    let mut written = Vec::new();
    save_rgba_png(&output_dir.join("minimap.png"), &rgba, size, size)?;
    written.push("minimap.png".to_string());

    if opts.tile_zoom_levels > 0 {
        let tiles_dir = output_dir.join("minimap_tiles");
        std::fs::create_dir_all(&tiles_dir).map_err(|e| e.to_string())?;
        let tile_px = 256u32;
        let max_zoom = opts.tile_zoom_levels.min(4);
        let mut tile_files = Vec::new();

        for z in 0..=max_zoom {
            let count = 1u32 << z;
            let full_zoom_res = count * tile_px;
            let zoom_img = resample_rgba_bilinear(&rgba, size, size, full_zoom_res, full_zoom_res);
            for ty in 0..count {
                for tx in 0..count {
                    let mut tile = vec![0u8; (tile_px * tile_px * 4) as usize];
                    for py in 0..tile_px {
                        let sy = ty * tile_px + py;
                        let src_off = ((sy * full_zoom_res + tx * tile_px) * 4) as usize;
                        let dst_off = ((py * tile_px) * 4) as usize;
                        let row_len = (tile_px * 4) as usize;
                        tile[dst_off..dst_off + row_len]
                            .copy_from_slice(&zoom_img[src_off..src_off + row_len]);
                    }
                    let fname = format!("z{z}_x{tx}_y{ty}.png");
                    save_rgba_png(&tiles_dir.join(&fname), &tile, tile_px, tile_px)?;
                    written.push(format!("minimap_tiles/{fname}"));
                    tile_files.push(fname);
                }
            }
        }

        let manifest = json!({
            "base_size": size,
            "tile_size": tile_px,
            "zoom_levels": max_zoom,
            "tiles": tile_files
        });
        std::fs::write(
            tiles_dir.join("tiles.json"),
            serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        written.push("minimap_tiles/tiles.json".to_string());
    }

    Ok(written)
}

