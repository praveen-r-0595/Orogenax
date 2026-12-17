use eframe::egui::{self, ColorImage};
use egui_snarl::NodeId;

use crate::engine::buffers::{read_color_field, read_scalar_field, FieldFormat};
use crate::engine::GpuEngine;
use crate::graph::schema::{ParamValue, TerrainNodeMeta};
use crate::graph::GraphDoc;

pub struct SeedVariationItem {
    pub local_seed: u32,
    pub world_seed: u64,
    pub texture: egui::TextureHandle,
}

pub struct SeedExplorerState {
    pub open: bool,
    pub target_sheet: usize,
    pub target_node: Option<NodeId>,
    pub node_label: String,
    pub items: Vec<SeedVariationItem>,
    pub batch_nonce: u64,
}

impl Default for SeedExplorerState {
    fn default() -> Self {
        Self {
            open: false,
            target_sheet: 0,
            target_node: None,
            node_label: String::new(),
            items: Vec::new(),
            batch_nonce: 1,
        }
    }
}

pub enum SeedExplorerAction {
    Regenerate,
    Promote { local_seed: u32, world_seed: u64 },
}

pub fn generate_seed_mutations(
    engine: &mut GpuEngine,
    doc: &GraphDoc,
    sheet: usize,
    node_id: NodeId,
    count: usize,
    thumb_res: u32,
    nonce: u64,
) -> Vec<(u32, u64, Vec<u8>)> {
    let mut results = Vec::with_capacity(count);
    let side = thumb_res.max(32) as usize;
    let has_local_seed = doc
        .snarl_at(sheet)
        .and_then(|s| s.get_node(node_id))
        .and_then(|n| n.get_param("seed"))
        .is_some();

    for i in 0..count {
        let mut variant = doc.clone();
        let candidate_local = ((nonce.wrapping_mul(2654435761) + (i as u64 + 1) * 1013904223) % 900_000) as u32 + 1;
        let candidate_world = doc
            .world_seed
            .wrapping_add(nonce.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add((i as u64) * 7919);

        if has_local_seed {
            if let Some(node) = variant.snarl_at_mut(sheet).and_then(|s| s.get_node_mut(node_id)) {
                node.set_param("seed", ParamValue::Seed(candidate_local));
            }
        } else {
            variant.world_seed = candidate_world;
        }

        engine.clear_cache();
        engine.evaluate(&variant, side as u32);
        let mut rgba = vec![48u8; side * side * 4];
        if let Some(field) = engine.get_cached_output_in_sheet(sheet, node_id, 0).cloned() {
            match field.format {
                FieldFormat::ScalarF32 => {
                    let vals = read_scalar_field(&engine.device, &engine.queue, &field);
                    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
                    for &v in &vals {
                        if v.is_finite() {
                            mn = mn.min(v);
                            mx = mx.max(v);
                        }
                    }
                    if !mn.is_finite() || !mx.is_finite() {
                        mn = 0.0;
                        mx = 1.0;
                    }
                    let span = (mx - mn).max(1e-6);
                    for (px_i, &v) in vals.iter().take(side * side).enumerate() {
                        let t = if v.is_finite() {
                            ((v - mn) / span).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let g = (t * 255.0).round() as u8;
                        let p = px_i * 4;
                        rgba[p] = g;
                        rgba[p + 1] = g;
                        rgba[p + 2] = g;
                        rgba[p + 3] = 255;
                    }
                }
                FieldFormat::RgbaU8Packed => {
                    let src = read_color_field(&engine.device, &engine.queue, &field);
                    let copy_len = src.len().min(rgba.len());
                    rgba[..copy_len].copy_from_slice(&src[..copy_len]);
                }
            }
        }
        results.push((candidate_local, candidate_world, rgba));
    }
    engine.clear_cache();
    results
}

pub fn populate_seed_explorer_textures(
    ctx: &egui::Context,
    state: &mut SeedExplorerState,
    raw_items: Vec<(u32, u64, Vec<u8>)>,
    thumb_res: u32,
) {
    let side = thumb_res.max(32) as usize;
    state.items.clear();
    for (idx, (local_seed, world_seed, rgba)) in raw_items.into_iter().enumerate() {
        let pixels: Vec<egui::Color32> = rgba
            .chunks_exact(4)
            .map(|c| egui::Color32::from_rgb(c[0], c[1], c[2]))
            .collect();
        let img = ColorImage {
            size: [side, side],
            source_size: egui::vec2(side as f32, side as f32),
            pixels,
        };
        let tex = ctx.load_texture(
            format!("seed-mut-{}-{}", state.batch_nonce, idx),
            img,
            egui::TextureOptions::LINEAR,
        );
        state.items.push(SeedVariationItem {
            local_seed,
            world_seed,
            texture: tex,
        });
    }
}

pub fn show_seed_explorer_window(
    ctx: &egui::Context,
    state: &mut SeedExplorerState,
) -> Option<SeedExplorerAction> {
    if !state.open {
        return None;
    }
    let mut open = state.open;
    let mut action = None;
    egui::Window::new(format!("Seed Explorer (3x3) — {}", state.node_label))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            ui.set_min_width(390.0);
            ui.horizontal(|ui| {
                ui.label("Click any variation to promote its seed into the active graph:");
                if ui.button("Re-Roll 3x3").clicked() {
                    state.batch_nonce = state.batch_nonce.wrapping_add(1);
                    action = Some(SeedExplorerAction::Regenerate);
                }
            });
            ui.separator();
            egui::Grid::new("seed-explorer-grid")
                .spacing([8.0, 8.0])
                .show(ui, |ui| {
                    for (idx, item) in state.items.iter().enumerate() {
                        ui.vertical(|ui| {
                            let img_btn = egui::Button::image((item.texture.id(), egui::vec2(116.0, 116.0)));
                            if ui.add(img_btn).clicked() {
                                action = Some(SeedExplorerAction::Promote {
                                    local_seed: item.local_seed,
                                    world_seed: item.world_seed,
                                });
                            }
                            ui.label(egui::RichText::new(format!("Seed {}", item.local_seed)).monospace().size(10.5));
                        });
                        if idx % 3 == 2 {
                            ui.end_row();
                        }
                    }
                });
        });
    if !open {
        state.open = false;
    }
    action
}
