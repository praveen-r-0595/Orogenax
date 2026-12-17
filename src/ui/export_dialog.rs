use eframe::egui;

use crate::export::{ExportSettings, NormalConvention};

pub struct ExportDialogState {
    pub open: bool,
    pub settings: ExportSettings,
    pub status: Option<String>,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self {
            open: false,
            settings: ExportSettings::default(),
            status: None,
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
            ui.set_min_width(420.0);

            egui::Grid::new("export-grid")
                .num_columns(2)
                .spacing([14.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Build Resolution");
                    egui::ComboBox::from_id_salt("exp-res")
                        .selected_text(format!("{} x {}", state.settings.resolution, state.settings.resolution))
                        .show_ui(ui, |ui| {
                            for res in [512u32, 1024, 2048, 4096] {
                                ui.selectable_value(
                                    &mut state.settings.resolution,
                                    res,
                                    format!("{res} x {res}"),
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
                });

            ui.separator();
            ui.strong("Assets to Export");
            ui.columns(2, |cols| {
                cols[0].checkbox(&mut state.settings.export_png16, "heightmap.png (16-bit)");
                cols[0].checkbox(&mut state.settings.export_r16, "heightmap.r16 (RAW)");
                cols[0].checkbox(&mut state.settings.export_normal, "normal.png");
                cols[0].checkbox(&mut state.settings.export_albedo, "albedo.png");
                cols[1].checkbox(&mut state.settings.export_splatmap, "splatmap.png (RGBA)");
                cols[1].checkbox(&mut state.settings.export_extra_masks, "masks/ (flow, wear, ao)");
                cols[1].checkbox(&mut state.settings.export_obj, "terrain.obj");
                cols[1].checkbox(&mut state.settings.export_glb, "terrain.glb (glTF 2.0)");
            });

            ui.horizontal(|ui| {
                ui.checkbox(&mut state.settings.normalize_heightmap, "Normalize Heightmap");
                ui.checkbox(&mut state.settings.normalize_splatmap, "Normalize Splatmap");
            });

            if let Some(status) = &state.status {
                ui.separator();
                ui.label(egui::RichText::new(status).monospace().size(11.5));
            }

            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("Choose Folder & Export...").clicked() {
                    if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                        chosen_dir = Some(folder);
                    }
                }
                if ui.button("Close").clicked() {
                    state.open = false;
                }
            });
        });

    if !open {
        state.open = false;
    }
    chosen_dir
}
