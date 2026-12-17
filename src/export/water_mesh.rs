use std::path::Path;

use glam::Vec2;

use crate::engine::gameplay::subdivide_spline_curve;
use crate::engine::hydrology::solve_hydrology;
use crate::export::heightmap::resample_scalar_bilinear;
use crate::export::mesh_export::{
    sample_height_bilinear, save_mesh_buffers_glb, save_mesh_buffers_obj, MeshBuffers,
};
use crate::graph::node::{FlowRoutingMode, SplineKind, TerrainNode};
use crate::graph::GraphDoc;

pub fn build_river_ribbon_mesh(
    polylines: &[Vec<[f32; 3]>],
    heights: &[f32],
    res: u32,
    world_size: f32,
    height_scale: f32,
    base_half_width_m: f32,
    vertical_offset_m: f32,
) -> MeshBuffers {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut uvs1 = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];

    let mut vert_count = 0u32;
    let mut push_vert = |p: [f32; 3], n: [f32; 3], uv0: [f32; 2], uv1: [f32; 2], col: [f32; 4]| -> u32 {
        for k in 0..3 {
            pos_min[k] = pos_min[k].min(p[k]);
            pos_max[k] = pos_max[k].max(p[k]);
        }
        let idx = positions.len() as u32;
        positions.push(p);
        normals.push(n);
        uvs.push(uv0);
        uvs1.push(uv1);
        colors.push(col);
        idx
    };

    for poly in polylines {
        if poly.len() < 2 {
            continue;
        }
        let base_vert_start = vert_count;
        let mut arc_len_m = 0.0f32;
        let mut prev_y = f32::INFINITY;
        let denom = (poly.len() - 1).max(1) as f32;

        for i in 0..poly.len() {
            let p = poly[i];
            let u = p[0].clamp(0.0, 1.0);
            let v = p[1].clamp(0.0, 1.0);
            if i > 0 {
                let du = (u - poly[i - 1][0]) * world_size;
                let dv = (v - poly[i - 1][1]) * world_size;
                arc_len_m += (du * du + dv * dv).sqrt();
            }

            let p_prev = poly[i.saturating_sub(1)];
            let p_next = poly[(i + 1).min(poly.len() - 1)];
            let tang_xz = Vec2::new(p_next[0] - p_prev[0], p_next[1] - p_prev[1]);
            let tang_dir = if tang_xz.length_squared() > 1e-10 {
                tang_xz.normalize()
            } else {
                Vec2::X
            };
            let right_dir = Vec2::new(-tang_dir.y, tang_dir.x);

            let t = i as f32 / denom;
            let width_mul = if p[2] > 0.0 && p[2] < 0.2 {
                // spline normalized width override when compact
                (p[2] * world_size * 0.5 / base_half_width_m.max(0.5)).clamp(0.4, 4.0)
            } else {
                1.0
            };
            let half_w = base_half_width_m * width_mul * (0.72 + 0.68 * t);
            let terrain_y = sample_height_bilinear(heights, res, res, u, v) * height_scale;
            let mut center_y = terrain_y + vertical_offset_m;
            if center_y > prev_y {
                center_y = prev_y;
            }
            prev_y = center_y;

            let next_u = p_next[0].clamp(0.0, 1.0);
            let next_v = p_next[1].clamp(0.0, 1.0);
            let next_y = sample_height_bilinear(heights, res, res, next_u, next_v) * height_scale;
            let seg_len = Vec2::new((next_u - u) * world_size, (next_v - v) * world_size).length().max(0.25);
            let flow_speed = ((terrain_y - next_y).max(0.0) / seg_len).clamp(0.08, 1.0);
            let depth_01 = (0.35 + 0.55 * t).clamp(0.0, 1.0);

            let cx = (u - 0.5) * world_size;
            let cz = (v - 0.5) * world_size;
            let lx = cx - right_dir.x * half_w;
            let lz = cz - right_dir.y * half_w;
            let rx = cx + right_dir.x * half_w;
            let rz = cz + right_dir.y * half_w;

            let v_coord = arc_len_m / (base_half_width_m * 4.0).max(1.0);
            let uv_off_u = half_w / world_size.max(1.0);
            push_vert(
                [lx, center_y, lz],
                [0.0, 1.0, 0.0],
                [0.0, v_coord],
                [(u - right_dir.x * uv_off_u).clamp(0.0, 1.0), (v - right_dir.y * uv_off_u).clamp(0.0, 1.0)],
                [flow_speed, 0.0, depth_01, 1.0],
            );
            push_vert(
                [cx, center_y, cz],
                [0.0, 1.0, 0.0],
                [0.5, v_coord],
                [u, v],
                [flow_speed, 1.0, depth_01, 1.0],
            );
            push_vert(
                [rx, center_y, rz],
                [0.0, 1.0, 0.0],
                [1.0, v_coord],
                [(u + right_dir.x * uv_off_u).clamp(0.0, 1.0), (v + right_dir.y * uv_off_u).clamp(0.0, 1.0)],
                [flow_speed, 0.0, depth_01, 1.0],
            );
            vert_count += 3;
        }

        for seg in 0..(poly.len() - 1) {
            let row0 = base_vert_start + (seg as u32) * 3;
            let row1 = row0 + 3;
            // Left quad (L0, C0, C1, L1)
            indices.extend_from_slice(&[row0, row1, row0 + 1, row0 + 1, row1, row1 + 1]);
            // Right quad (C0, R0, R1, C1)
            indices.extend_from_slice(&[row0 + 1, row1 + 1, row0 + 2, row0 + 2, row1 + 1, row1 + 2]);
        }
    }

    if !pos_min[0].is_finite() {
        pos_min = [0.0; 3];
        pos_max = [0.0; 3];
    }

    MeshBuffers {
        positions,
        normals,
        uvs,
        uvs1,
        colors: Some(colors),
        indices,
        pos_min,
        pos_max,
    }
}

pub fn build_lake_surface_mesh(
    lake_depth: &[f32],
    water_surface: &[f32],
    res: u32,
    world_size: f32,
    height_scale: f32,
    grid_step: u32,
) -> Option<MeshBuffers> {
    let n = res as usize;
    if n < 2 || lake_depth.len() != n * n || water_surface.len() != n * n {
        return None;
    }
    let step = grid_step.max(1) as usize;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut uvs1 = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];

    let max_idx = n - 1;
    let mut y = 0usize;
    while y < max_idx {
        let y1 = (y + step).min(max_idx);
        let mut x = 0usize;
        while x < max_idx {
            let x1 = (x + step).min(max_idx);
            let i00 = y * n + x;
            let i10 = y * n + x1;
            let i01 = y1 * n + x;
            let i11 = y1 * n + x1;
            let max_d = lake_depth[i00]
                .max(lake_depth[i10])
                .max(lake_depth[i01])
                .max(lake_depth[i11]);
            if max_d > 0.002 {
                let wy = (water_surface[i00]
                    .max(water_surface[i10])
                    .max(water_surface[i01])
                    .max(water_surface[i11]))
                    * height_scale;
                let pts = [(x, y, i00), (x, y1, i01), (x1, y1, i11), (x1, y, i10)];
                let base = positions.len() as u32;
                for (px_i, pz_i, idx) in pts {
                    let u = px_i as f32 / max_idx as f32;
                    let v = pz_i as f32 / max_idx as f32;
                    let px = (u - 0.5) * world_size;
                    let pz = (v - 0.5) * world_size;
                    let p = [px, wy, pz];
                    for k in 0..3 {
                        pos_min[k] = pos_min[k].min(p[k]);
                        pos_max[k] = pos_max[k].max(p[k]);
                    }
                    positions.push(p);
                    normals.push([0.0, 1.0, 0.0]);
                    uvs.push([u, v]);
                    uvs1.push([u * 8.0, v * 8.0]);
                    let d01 = (lake_depth[idx] * 4.0).clamp(0.0, 1.0);
                    colors.push([0.0, 1.0, d01, 1.0]);
                }
                indices.extend_from_slice(&[base, base + 1, base + 3, base + 3, base + 1, base + 2]);
            }
            x += step;
        }
        y += step;
    }

    if indices.is_empty() {
        return None;
    }

    Some(MeshBuffers {
        positions,
        normals,
        uvs,
        uvs1,
        colors: Some(colors),
        indices,
        pos_min,
        pos_max,
    })
}

pub fn export_water_meshes(
    output_dir: &Path,
    doc: &GraphDoc,
    heights: &[f32],
    res: u32,
    world_size: f32,
    height_scale: f32,
) -> Result<Vec<String>, String> {
    let mut polylines: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut hydro_params: Option<(f32, f32, u32, f32, f32, FlowRoutingMode, bool)> = None;

    for (_, node) in doc.snarl.node_ids() {
        match node {
            TerrainNode::Spline {
                kind: SplineKind::River,
                points,
                width,
                smoothness,
                curve_mode,
                closed,
                point_attrs,
                ..
            } => {
                let sub = subdivide_spline_curve(points, point_attrs, *curve_mode, *closed, *smoothness);
                if sub.len() >= 2 {
                    let poly = sub
                        .into_iter()
                        .map(|(pt, attr)| [pt[0], pt[1], (*width * attr.width_mul).max(0.004)])
                        .collect();
                    polylines.push(poly);
                }
            }
            TerrainNode::RiversLakes {
                river_threshold,
                carve_depth,
                carve_width,
                lake_min_depth,
                max_lake_depth,
                routing,
                fill_pits,
            } => {
                hydro_params = Some((
                    *river_threshold,
                    *carve_depth,
                    *carve_width,
                    *lake_min_depth,
                    *max_lake_depth,
                    *routing,
                    *fill_pits,
                ));
            }
            _ => {}
        }
    }

    let sim_res = res.min(256);
    let h_sim = if sim_res != res {
        resample_scalar_bilinear(heights, res, res, sim_res, sim_res)
    } else {
        heights.to_vec()
    };
    let (r_thr, c_dep, c_wid, l_min, l_max, routing, fill_pits) = hydro_params.unwrap_or((
        0.38,
        0.12,
        2,
        0.004,
        0.35,
        FlowRoutingMode::DInfinity,
        true,
    ));
    let hydro = solve_hydrology(
        &h_sim,
        sim_res,
        r_thr,
        c_dep,
        c_wid,
        l_min,
        l_max,
        routing,
        fill_pits,
    );
    polylines.extend(hydro.river_polylines);

    let mut written = Vec::new();
    let water_dir = output_dir.join("water");

    if !polylines.is_empty() {
        std::fs::create_dir_all(&water_dir).map_err(|e| e.to_string())?;
        let base_half_w = (world_size * 0.006).clamp(3.0, 28.0);
        let ribbon = build_river_ribbon_mesh(
            &polylines,
            heights,
            res,
            world_size,
            height_scale,
            base_half_w,
            0.35,
        );
        if !ribbon.indices.is_empty() {
            save_mesh_buffers_glb(&water_dir.join("river_ribbons.glb"), &ribbon)?;
            save_mesh_buffers_obj(&water_dir.join("river_ribbons.obj"), &ribbon)?;
            written.push("water/river_ribbons.glb".to_string());
            written.push("water/river_ribbons.obj".to_string());
        }
    }

    if let Some(lake_mesh) = build_lake_surface_mesh(
        &hydro.lake_depth,
        &hydro.water_surface_height,
        sim_res,
        world_size,
        height_scale,
        (sim_res / 128).max(1),
    ) {
        std::fs::create_dir_all(&water_dir).map_err(|e| e.to_string())?;
        save_mesh_buffers_glb(&water_dir.join("lakes.glb"), &lake_mesh)?;
        written.push("water/lakes.glb".to_string());
    }

    Ok(written)
}
