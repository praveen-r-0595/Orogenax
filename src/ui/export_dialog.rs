use eframe::egui;

use crate::engine::budget::{estimate_bake_budget, BudgetRiskLevel};
use crate::export::{
    heightmap::ByteOrder,
    mesh_export::MeshExportMode,
    presets::{apply_preset_to_settings, compute_ue5_z_scale, snap_ue5_resolution, EnginePreset},
    ExportSettings, NormalConvention,
};
use crate::ui::icons::{self, Icon};

pub struct ExportDialogState {
    pub open: bool,
    pub settings: ExportSettings,
    pub status: Option<String>,
    pub graph_node_count: usize,
    pub graph_heavy_nodes: usize,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self {
            open: false,
            settings: ExportSettings::default(),
            status: None,
            graph_node_count: 10,
            graph_heavy_nodes: 2,
        }
    }
}

pub fn show_export_dialog(
    ctx: &egui::Context,
    state: &mut ExportDialogState,
) -> Option<std::path::PathBuf> {
    if !state.open {
        return None;
    }

    let mut chosen_dir = None;
    let mut open = state.open;

    egui::Window::new("Export Universal Game Pack")
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            ui.set_min_width(450.0);

            ui.horizontal(|ui| {
                ui.label("Target Engine:");
                for &preset in EnginePreset::all() {
                    let selected = state.settings.engine_preset == preset;
                    if ui.selectable_label(selected, preset.short_label()).clicked() {
                        apply_preset_to_settings(preset, &mut state.settings);
                    }
                }
            });
            if state.settings.engine_preset == EnginePreset::UnrealEngine5 {
                let snapped = snap_ue5_resolution(state.settings.resolution);
                let z_scale = compute_ue5_z_scale(state.settings.height_scale_meters);
                ui.label(
                    egui::RichText::new(format!(
                        "UE5 Z-Scale: {z_scale:.2}% | Landscape Size: {snapped}x{snapped}"
                    ))
                    .monospace()
                    .size(11.0),
                );
            }
            ui.separator();

            egui::Grid::new("export-grid")
                .num_columns(2)
                .spacing([14.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Build Resolution");
                    egui::ComboBox::from_id_salt("exp-res")
                        .selected_text(format!(
                            "{} x {} ({})",
                            state.settings.resolution,
                            state.settings.resolution,
                            icons::res_short_label(state.settings.resolution)
                        ))
                        .show_ui(ui, |ui| {
                            for res in [512u32, 1024, 2048, 4096, 8192, 16384] {
                                ui.selectable_value(
                                    &mut state.settings.resolution,
                                    res,
                                    format!("{res} x {res} ({})", icons::res_short_label(res)),
                                );
                            }
                        });
                    ui.end_row();

                    ui.label("Normal Convention");
                    egui::ComboBox::from_id_salt("exp-nrm")
                        .selected_text(match state.settings.normal_convention {
                            NormalConvention::OpenGL => "OpenGL (Y+) — Godot / Blender / Unity",
                            NormalConvention::DirectX => "DirectX (Y-) — Unreal Engine",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.settings.normal_convention,
                                NormalConvention::OpenGL,
                                "OpenGL (Y+)",
                            );
                            ui.selectable_value(
                                &mut state.settings.normal_convention,
                                NormalConvention::DirectX,
                                "DirectX (Y-)",
                            );
                        });
                    ui.end_row();

                    ui.label(".r16 Byte Order");
                    egui::ComboBox::from_id_salt("exp-endian")
                        .selected_text(match state.settings.r16_endian {
                            ByteOrder::LittleEndian => "Little Endian (PC / Unreal / Unity)",
                            ByteOrder::BigEndian => "Big Endian (macOS / GIS)",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.settings.r16_endian,
                                ByteOrder::LittleEndian,
                                "Little Endian",
                            );
                            ui.selectable_value(
                                &mut state.settings.r16_endian,
                                ByteOrder::BigEndian,
                                "Big Endian",
                            );
                        });
                    ui.end_row();

                    ui.label("World Size (m)");
                    ui.add(egui::DragValue::new(&mut state.settings.world_size_meters).range(16.0..=32768.0));
                    ui.end_row();

                    ui.label("Height Scale (m)");
                    ui.add(egui::DragValue::new(&mut state.settings.height_scale_meters).range(1.0..=8192.0));
                    ui.end_row();

                    ui.label("Mesh LOD Resolution");
                    egui::ComboBox::from_id_salt("exp-lod")
                        .selected_text(format!("{} x {}", state.settings.mesh_lod, state.settings.mesh_lod))
                        .show_ui(ui, |ui| {
                            for lod in [128u32, 256, 512] {
                                ui.selectable_value(
                                    &mut state.settings.mesh_lod,
                                    lod,
                                    format!("{lod} x {lod}"),
                                );
                            }
                        });
                    ui.end_row();
                    ui.label("Mesh Mode");
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut state.settings.mesh_mode,
                            MeshExportMode::UniformGrid,
                            "Uniform",
                        );
                        ui.selectable_value(
                            &mut state.settings.mesh_mode,
                            MeshExportMode::AdaptiveQuadtree,
                            "Adaptive Quadtree",
                        );
                    });
                    ui.end_row();
                });

            ui.separator();
            ui.strong("Assets to Export");
            ui.columns(2, |cols| {
                cols[0].checkbox(&mut state.settings.export_png16, "heightmap.png (16-bit)");
                cols[0].checkbox(&mut state.settings.export_r16, "heightmap.r16 (RAW)");
                cols[0].checkbox(&mut state.settings.export_exr32, "heightmap.exr (32f)");
                cols[0].checkbox(&mut state.settings.export_tiff32, "heightmap.tiff (32f)");
                cols[0].checkbox(&mut state.settings.export_normal, "normal.png (Tangent)");
                cols[0].checkbox(&mut state.settings.export_world_normal, "normal_world.png");
                cols[0].checkbox(&mut state.settings.export_albedo, "albedo.png");
                cols[0].checkbox(&mut state.settings.export_water_meshes, "water/ (Ribbons + Lakes)");
                cols[0].checkbox(&mut state.settings.export_minimap, "minimap.png + Tiles");
                cols[1].checkbox(&mut state.settings.export_splatmap, "splatmap.png (RGBA)");
                cols[1].checkbox(&mut state.settings.export_splat_tga, "splatmap.tga");
                cols[1].checkbox(&mut state.settings.export_splat_raw, "splatmap.raw");
                cols[1].checkbox(&mut state.settings.export_extra_masks, "masks/ (flow, wear, ao)");
                cols[1].checkbox(&mut state.settings.export_cavity, "masks/cavity.png");
                cols[1].checkbox(&mut state.settings.export_curvature, "masks/curvature.png");
                cols[1].checkbox(&mut state.settings.export_flow_rg, "flow_rg.png");
                cols[1].checkbox(&mut state.settings.export_biome_id, "biome_id.png");
                cols[1].checkbox(&mut state.settings.export_obj, "terrain.obj");
                cols[1].checkbox(&mut state.settings.export_glb, "terrain.glb (glTF 2.0)");
                cols[1].checkbox(&mut state.settings.export_mesh_lods, "terrain_lod0..4.glb");
                cols[1].checkbox(&mut state.settings.export_collision_mesh, "terrain_collision.glb/.obj");
            });

            ui.horizontal(|ui| {
                ui.checkbox(&mut state.settings.normalize_heightmap, "Normalize Heightmap");
                ui.checkbox(&mut state.settings.normalize_splatmap, "Normalize Splatmap");
            });

            if let Some(status) = &state.status {
                ui.separator();
                ui.label(egui::RichText::new(status).monospace().size(11.5));
            }

            let est = estimate_bake_budget(
                state.graph_node_count,
                state.graph_heavy_nodes,
                &state.settings,
            );
            ui.separator();
            let risk_col = match est.risk {
                BudgetRiskLevel::Safe => egui::Color32::from_rgb(74, 222, 128),
                BudgetRiskLevel::Caution => egui::Color32::from_rgb(250, 204, 21),
                BudgetRiskLevel::High => egui::Color32::from_rgb(248, 113, 113),
            };
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Est. RAM: {:.0} MB | VRAM: {:.0} MB | Disk: {:.1} MB | Tiles: {}x{}",
                        est.peak_ram_mb, est.peak_vram_mb, est.disk_mb, est.tile_grid, est.tile_grid
                    ))
                    .monospace()
                    .size(11.0)
                    .color(risk_col),
                );
                if est.risk == BudgetRiskLevel::High && ui.button(format!("Use {}²", est.suggested_safe_res)).clicked() {
                    state.settings.resolution = est.suggested_safe_res;
                }
            });
            if let Some(warn) = &est.warning {
                ui.label(egui::RichText::new(warn).size(11.0).color(risk_col));
            }

            ui.separator();
            ui.horizontal(|ui| {
                if icons::icon_text_button(
                    ui,
                    Icon::Download,
                    "Choose Folder & Export...",
                    true,
                    "Bake and export Game Pack files",
                )
                .clicked()
                {
                    if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                        chosen_dir = Some(folder);
                    }
                }
                if icons::icon_text_button(ui, Icon::X, "Close", false, "").clicked() {
                    state.open = false;
                }
            });
        });

    if !open {
        state.open = false;
    }
    chosen_dir
}
