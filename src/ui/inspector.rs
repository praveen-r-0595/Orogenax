use eframe::egui;
use egui_flex::{item, Flex, FlexAlign};
use egui_snarl::NodeId;

use crate::graph::node::{
    BiomePreset, BrushKind, ColorBlendMode, ColorStop, CombineMode, CurvatureMode, GradientKind,
    SocketType, SplineKind, TerrainNode, VoronoiMode,
};
use crate::ui::theme;

pub struct Preview2D {
    pub texture: Option<egui::TextureHandle>,
    pub min_val: f32,
    pub max_val: f32,
    pub source_label: String,
    pub last_hash: u64,
}

impl Default for Preview2D {
    fn default() -> Self {
        Self {
            texture: None,
            min_val: 0.0,
            max_val: 1.0,
            source_label: "None".to_string(),
            last_hash: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorAction {
    ExpandGroup(NodeId),
    SaveMacro(NodeId),
}

pub struct InspectorOutput {
    pub params_changed: bool,
    pub inspect_requested: Option<(NodeId, usize)>,
    pub action: Option<InspectorAction>,
}

pub fn show_inspector_pane(
    ui: &mut egui::Ui,
    selected: Option<NodeId>,
    node: Option<&mut TerrainNode>,
    portal_names: &[(String, SocketType)],
    scatter_count: Option<usize>,
    preview: Option<&Preview2D>,
) -> InspectorOutput {
    let mut out = InspectorOutput {
        params_changed: false,
        inspect_requested: None,
        action: None,
    };

    let p = theme::palette_for_ui(ui);
    let (Some(node_id), Some(node)) = (selected, node) else {
        theme::section_card(ui, "NO NODE SELECTED", |ui| {
            ui.label(
                egui::RichText::new("Click a node, or drag-box on empty canvas to multi-select.")
                    .color(p.text_muted),
            );
        });
        if let Some(p) = preview {
            ui.add_space(6.0);
            show_preview_block(ui, p);
        }
        return out;
    };

    ui.horizontal(|ui| {
        ui.heading(node.title());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let cat = node.category();
            egui::Frame::new()
                .fill(cat.header_color())
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(6, 2))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(cat.label())
                            .size(11.0)
                            .color(egui::Color32::WHITE),
                    );
                });
        });
    });

    ui.add_space(4.0);
    if theme::pill_button(ui, "Inspect in 3D", false).clicked() {
        out.inspect_requested = Some((node_id, 0));
    }
    ui.add_space(6.0);

    egui::ScrollArea::vertical()
        .id_salt("inspector-scroll")
        .show(ui, |ui| {
            let (changed, action) = theme::section_card(ui, "PARAMETERS", |ui| {
                draw_node_params(ui, node_id, node, portal_names, scatter_count)
            });
            if changed {
                out.params_changed = true;
            }
            if action.is_some() {
                out.action = action;
            }
            if let Some(p) = preview {
                ui.add_space(8.0);
                show_preview_block(ui, p);
            }
        });

    out
}

pub fn show_inspector(
    ui: &mut egui::Ui,
    selected: Option<NodeId>,
    node: Option<&mut TerrainNode>,
    portal_names: &[(String, SocketType)],
    scatter_count: Option<usize>,
    preview: &Preview2D,
) -> InspectorOutput {
    show_inspector_pane(
        ui,
        selected,
        node,
        portal_names,
        scatter_count,
        Some(preview),
    )
}

pub fn show_preview_pane(ui: &mut egui::Ui, preview: &Preview2D) {
    let p = theme::palette_for_ui(ui);
    Flex::horizontal()
        .w_full()
        .wrap(true)
        .align_items(FlexAlign::Center)
        .gap(egui::Vec2::new(6.0, 4.0))
        .show(ui, |flex| {
            flex.add_ui(item(), |ui| {
                ui.strong(&preview.source_label);
            });
            flex.add_ui(item().grow(1.0), |_| {});
            flex.add_ui(item(), |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{:.3} .. {:.3}",
                        preview.min_val, preview.max_val
                    ))
                    .monospace()
                    .size(11.5)
                    .color(p.text_primary),
                );
            });
        });

    ui.add_space(6.0);
    if let Some(tex) = &preview.texture {
        let side = ui.available_width().min(ui.available_height()).clamp(96.0, 280.0);
        ui.vertical_centered(|ui| {
            ui.image((tex.id(), egui::vec2(side, side)));
        });
    } else {
        ui.label(egui::RichText::new("No field evaluated.").color(p.text_muted));
    }
}

fn show_preview_block(ui: &mut egui::Ui, preview: &Preview2D) {
    theme::section_card(ui, "2D FIELD PREVIEW", |ui| {
        show_preview_pane(ui, preview);
    });
}

fn seed_row(ui: &mut egui::Ui, seed: &mut u32) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label("Seed");
        changed |= ui.add(egui::DragValue::new(seed).range(0..=999_999)).changed();
        if ui.button("Random").clicked() {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) % 100_000;
            changed = true;
        }
    });
    changed
}

fn draw_node_params(
    ui: &mut egui::Ui,
    node_id: NodeId,
    node: &mut TerrainNode,
    portal_names: &[(String, SocketType)],
    scatter_count: Option<usize>,
) -> (bool, Option<InspectorAction>) {
    let mut c = false;
    let mut action = None;
    match node {
        TerrainNode::Perlin {
            scale,
            octaves,
            persistence,
            lacunarity,
            seed,
            offset,
        } => {
            c |= ui.add(egui::Slider::new(scale, 0.5..=16.0).text("Scale")).changed();
            c |= ui.add(egui::Slider::new(octaves, 1..=10).text("Octaves")).changed();
            c |= ui.add(egui::Slider::new(persistence, 0.1..=0.9).text("Persistence")).changed();
            c |= ui.add(egui::Slider::new(lacunarity, 1.2..=3.5).text("Lacunarity")).changed();
            ui.horizontal(|ui| {
                ui.label("Offset");
                c |= ui.add(egui::DragValue::new(&mut offset[0]).speed(0.02)).changed();
                c |= ui.add(egui::DragValue::new(&mut offset[1]).speed(0.02)).changed();
            });
            c |= seed_row(ui, seed);
        }
        TerrainNode::Ridged {
            scale,
            octaves,
            lacunarity,
            gain,
            sharpness,
            seed,
        } => {
            c |= ui.add(egui::Slider::new(scale, 0.5..=16.0).text("Scale")).changed();
            c |= ui.add(egui::Slider::new(octaves, 1..=10).text("Octaves")).changed();
            c |= ui.add(egui::Slider::new(lacunarity, 1.2..=3.5).text("Lacunarity")).changed();
            c |= ui.add(egui::Slider::new(gain, 0.2..=0.85).text("Gain")).changed();
            c |= ui.add(egui::Slider::new(sharpness, 0.3..=3.5).text("Sharpness")).changed();
            c |= seed_row(ui, seed);
        }
        TerrainNode::Voronoi {
            scale,
            jitter,
            mode,
            invert,
            seed,
        } => {
            c |= ui.add(egui::Slider::new(scale, 1.0..=20.0).text("Scale")).changed();
            c |= ui.add(egui::Slider::new(jitter, 0.0..=1.0).text("Jitter")).changed();
            egui::ComboBox::from_label("Mode")
                .selected_text(format!("{mode:?}"))
                .show_ui(ui, |ui| {
                    for m in [VoronoiMode::F1, VoronoiMode::F2MinusF1, VoronoiMode::SmoothF1] {
                        c |= ui.selectable_value(mode, m, format!("{m:?}")).changed();
                    }
                });
            c |= ui.checkbox(invert, "Invert").changed();
            c |= seed_row(ui, seed);
        }
        TerrainNode::Mountain {
            scale,
            height,
            ridge_strength,
            falloff,
            seed,
        } => {
            c |= ui.add(egui::Slider::new(scale, 0.8..=8.0).text("Scale")).changed();
            c |= ui.add(egui::Slider::new(height, 0.2..=1.5).text("Height")).changed();
            c |= ui.add(egui::Slider::new(ridge_strength, 0.0..=1.0).text("Ridge")).changed();
            c |= ui.add(egui::Slider::new(falloff, 0.5..=2.5).text("Falloff")).changed();
            c |= seed_row(ui, seed);
        }
        TerrainNode::Crater {
            radius,
            rim_height,
            rim_width,
            floor_depth,
            breakup,
            seed,
        } => {
            c |= ui.add(egui::Slider::new(radius, 0.1..=0.65).text("Radius")).changed();
            c |= ui.add(egui::Slider::new(rim_height, 0.1..=1.4).text("Rim Height")).changed();
            c |= ui.add(egui::Slider::new(rim_width, 0.03..=0.35).text("Rim Width")).changed();
            c |= ui.add(egui::Slider::new(floor_depth, 0.0..=0.8).text("Floor Depth")).changed();
            c |= ui.add(egui::Slider::new(breakup, 0.0..=1.0).text("Breakup")).changed();
            c |= seed_row(ui, seed);
        }
        TerrainNode::Gradient {
            kind,
            angle,
            falloff,
            invert,
        } => {
            egui::ComboBox::from_label("Kind")
                .selected_text(format!("{kind:?}"))
                .show_ui(ui, |ui| {
                    for k in [
                        GradientKind::Linear,
                        GradientKind::Radial,
                        GradientKind::Cone,
                        GradientKind::Plateau,
                    ] {
                        c |= ui.selectable_value(kind, k, format!("{k:?}")).changed();
                    }
                });
            c |= ui.add(egui::Slider::new(angle, 0.0..=360.0).text("Angle")).changed();
            c |= ui.add(egui::Slider::new(falloff, 0.2..=4.0).text("Falloff")).changed();
            c |= ui.checkbox(invert, "Invert").changed();
        }
        TerrainNode::Combine { mode, ratio } => {
            egui::ComboBox::from_label("Mode")
                .selected_text(format!("{mode:?}"))
                .show_ui(ui, |ui| {
                    for m in [
                        CombineMode::Add,
                        CombineMode::Subtract,
                        CombineMode::Multiply,
                        CombineMode::Max,
                        CombineMode::Min,
                        CombineMode::Screen,
                        CombineMode::Overlay,
                        CombineMode::Blend,
                    ] {
                        c |= ui.selectable_value(mode, m, format!("{m:?}")).changed();
                    }
                });
            c |= ui.add(egui::Slider::new(ratio, 0.0..=1.0).text("Ratio")).changed();
        }
        TerrainNode::Warp {
            strength,
            frequency,
            octaves,
            seed,
        } => {
            c |= ui.add(egui::Slider::new(strength, 0.0..=0.45).text("Strength")).changed();
            c |= ui.add(egui::Slider::new(frequency, 0.5..=10.0).text("Frequency")).changed();
            c |= ui.add(egui::Slider::new(octaves, 1..=6).text("Octaves")).changed();
            c |= seed_row(ui, seed);
        }
        TerrainNode::Terrace {
            steps,
            sharpness,
            uniformity,
        } => {
            c |= ui.add(egui::Slider::new(steps, 2..=32).text("Steps")).changed();
            c |= ui.add(egui::Slider::new(sharpness, 0.0..=1.0).text("Sharpness")).changed();
            c |= ui.add(egui::Slider::new(uniformity, 0.1..=1.0).text("Uniformity")).changed();
        }
        TerrainNode::Clamp {
            min,
            max,
            normalize,
            invert,
            bias,
            gain,
        } => {
            c |= ui.add(egui::Slider::new(min, 0.0..=1.0).text("Min")).changed();
            c |= ui.add(egui::Slider::new(max, 0.0..=1.5).text("Max")).changed();
            c |= ui.checkbox(normalize, "Normalize Range").changed();
            c |= ui.checkbox(invert, "Invert").changed();
            c |= ui.add(egui::Slider::new(bias, 0.05..=0.95).text("Bias")).changed();
            c |= ui.add(egui::Slider::new(gain, 0.05..=0.95).text("Gain")).changed();
        }
        TerrainNode::Blur { radius, iterations } => {
            c |= ui.add(egui::Slider::new(radius, 1.0..=8.0).text("Radius")).changed();
            c |= ui.add(egui::Slider::new(iterations, 1..=10).text("Iterations")).changed();
        }
        TerrainNode::Transform {
            scale,
            rotation_deg,
            offset,
            tile_mode,
        } => {
            c |= ui.add(egui::Slider::new(scale, 0.2..=4.0).text("Scale")).changed();
            c |= ui.add(egui::Slider::new(rotation_deg, -180.0..=180.0).text("Rotation")).changed();
            ui.horizontal(|ui| {
                ui.label("Offset");
                c |= ui.add(egui::DragValue::new(&mut offset[0]).speed(0.01)).changed();
                c |= ui.add(egui::DragValue::new(&mut offset[1]).speed(0.01)).changed();
            });
            c |= ui.checkbox(tile_mode, "Tile Mode").changed();
        }
        TerrainNode::HydraulicErosion {
            iterations,
            rain_rate,
            sediment_capacity,
            erosion_rate,
            deposition_rate,
            evaporation,
            min_slope,
        } => {
            c |= ui.add(egui::Slider::new(iterations, 4..=160).text("Iterations")).changed();
            c |= ui.add(egui::Slider::new(rain_rate, 0.002..=0.06).text("Rain Rate")).changed();
            c |= ui.add(egui::Slider::new(sediment_capacity, 0.5..=12.0).text("Capacity")).changed();
            c |= ui.add(egui::Slider::new(erosion_rate, 0.05..=1.0).text("Erosion Rate")).changed();
            c |= ui.add(egui::Slider::new(deposition_rate, 0.05..=1.0).text("Deposition")).changed();
            c |= ui.add(egui::Slider::new(evaporation, 0.005..=0.15).text("Evaporation")).changed();
            c |= ui.add(egui::Slider::new(min_slope, 0.0..=0.1).text("Min Slope")).changed();
        }
        TerrainNode::ThermalErosion {
            iterations,
            talus_angle,
            strength,
        } => {
            c |= ui.add(egui::Slider::new(iterations, 1..=96).text("Iterations")).changed();
            c |= ui.add(egui::Slider::new(talus_angle, 10.0..=65.0).text("Talus Angle")).changed();
            c |= ui.add(egui::Slider::new(strength, 0.05..=1.0).text("Strength")).changed();
        }
        TerrainNode::SlopeMask {
            min_angle,
            max_angle,
            falloff,
            height_scale,
        } => {
            c |= ui.add(egui::Slider::new(min_angle, 0.0..=85.0).text("Min Angle")).changed();
            c |= ui.add(egui::Slider::new(max_angle, 5.0..=90.0).text("Max Angle")).changed();
            c |= ui.add(egui::Slider::new(falloff, 0.02..=1.0).text("Falloff")).changed();
            c |= ui.add(egui::Slider::new(height_scale, 0.1..=2.0).text("Height Scale")).changed();
        }
        TerrainNode::HeightMask {
            min_height,
            max_height,
            falloff,
        } => {
            c |= ui.add(egui::Slider::new(min_height, 0.0..=1.0).text("Min Height")).changed();
            c |= ui.add(egui::Slider::new(max_height, 0.0..=1.5).text("Max Height")).changed();
            c |= ui.add(egui::Slider::new(falloff, 0.01..=0.5).text("Falloff")).changed();
        }
        TerrainNode::CurvatureMask {
            mode,
            strength,
            radius,
        } => {
            egui::ComboBox::from_label("Mode")
                .selected_text(format!("{mode:?}"))
                .show_ui(ui, |ui| {
                    for m in [CurvatureMode::All, CurvatureMode::Convex, CurvatureMode::Concave] {
                        c |= ui.selectable_value(mode, m, format!("{m:?}")).changed();
                    }
                });
            c |= ui.add(egui::Slider::new(strength, 0.2..=6.0).text("Strength")).changed();
            c |= ui.add(egui::Slider::new(radius, 1.0..=6.0).text("Radius")).changed();
        }
        TerrainNode::AmbientOcclusion {
            radius,
            samples,
            strength,
            height_scale,
        } => {
            c |= ui.add(egui::Slider::new(radius, 0.01..=0.25).text("Radius")).changed();
            c |= ui.add(egui::Slider::new(samples, 4..=16).text("Samples")).changed();
            c |= ui.add(egui::Slider::new(strength, 0.1..=2.5).text("Strength")).changed();
            c |= ui.add(egui::Slider::new(height_scale, 0.1..=2.0).text("Height Scale")).changed();
        }
        TerrainNode::ColorRamp { stops } => {
            ui.strong("Biome Presets");
            ui.horizontal_wrapped(|ui| {
                for preset in BiomePreset::all() {
                    if ui.button(preset.label()).clicked() {
                        *stops = preset.stops();
                        c = true;
                    }
                }
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.strong("Color Stops");
                if stops.len() < 8 && ui.button("+ Stop").clicked() {
                    stops.push(ColorStop {
                        pos: 0.5,
                        color: [0.5, 0.5, 0.5, 1.0],
                    });
                    c = true;
                }
            });
            let mut remove_idx = None;
            for (idx, stop) in stops.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    let mut rgb = [stop.color[0], stop.color[1], stop.color[2]];
                    if ui.color_edit_button_rgb(&mut rgb).changed() {
                        stop.color[0] = rgb[0];
                        stop.color[1] = rgb[1];
                        stop.color[2] = rgb[2];
                        c = true;
                    }
                    c |= ui
                        .add(egui::Slider::new(&mut stop.pos, 0.0..=1.0).max_decimals(2))
                        .changed();
                    if idx > 0 && ui.button("X").clicked() {
                        remove_idx = Some(idx);
                    }
                });
            }
            if let Some(idx) = remove_idx {
                stops.remove(idx);
                c = true;
            }
        }
        TerrainNode::ColorBlend { opacity, mode } => {
            egui::ComboBox::from_label("Mode")
                .selected_text(format!("{mode:?}"))
                .show_ui(ui, |ui| {
                    for m in [
                        ColorBlendMode::Normal,
                        ColorBlendMode::Multiply,
                        ColorBlendMode::Overlay,
                    ] {
                        c |= ui.selectable_value(mode, m, format!("{m:?}")).changed();
                    }
                });
            c |= ui.add(egui::Slider::new(opacity, 0.0..=1.0).text("Opacity")).changed();
        }
        TerrainNode::PortalOut { name, socket } => {
            ui.horizontal(|ui| {
                ui.label("Portal Name");
                c |= ui.text_edit_singleline(name).changed();
            });
            egui::ComboBox::from_label("Socket")
                .selected_text(format!("{socket:?}"))
                .show_ui(ui, |ui| {
                    for s in [SocketType::Heightfield, SocketType::Mask, SocketType::Color] {
                        c |= ui.selectable_value(socket, s, format!("{s:?}")).changed();
                    }
                });
        }
        TerrainNode::PortalIn { name, socket } => {
            ui.horizontal(|ui| {
                ui.label("Portal Name");
                c |= ui.text_edit_singleline(name).changed();
            });
            if !portal_names.is_empty() {
                egui::ComboBox::from_label("Link PortalOut")
                    .selected_text(name.as_str())
                    .show_ui(ui, |ui| {
                        for (pname, psock) in portal_names {
                            if ui.selectable_label(name == pname, pname).clicked() {
                                *name = pname.clone();
                                *socket = *psock;
                                c = true;
                            }
                        }
                    });
            }
            egui::ComboBox::from_label("Socket")
                .selected_text(format!("{socket:?}"))
                .show_ui(ui, |ui| {
                    for s in [SocketType::Heightfield, SocketType::Mask, SocketType::Color] {
                        c |= ui.selectable_value(socket, s, format!("{s:?}")).changed();
                    }
                });
        }
        TerrainNode::Group {
            name,
            inputs,
            outputs,
            ..
        } => {
            ui.horizontal(|ui| {
                ui.label("Group Name");
                c |= ui.text_edit_singleline(name).changed();
            });
            ui.label(format!("Inputs: {}   Outputs: {}", inputs.len(), outputs.len()));
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Expand / Ungroup").clicked() {
                    action = Some(InspectorAction::ExpandGroup(node_id));
                }
                if ui.button("Save Macro...").clicked() {
                    action = Some(InspectorAction::SaveMacro(node_id));
                }
            });
        }
        TerrainNode::FileInput {
            path,
            is_color,
            normalize,
            invert,
            r16_size,
        } => {
            ui.label("External File (.png, .r16, .raw, .jpg, .bmp, .tga)");
            ui.horizontal(|ui| {
                c |= ui.text_edit_singleline(path).changed();
                if ui.button("Browse...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Heightmaps & Images", &["png", "r16", "raw", "jpg", "jpeg", "bmp", "tga"])
                        .pick_file()
                    {
                        *path = p.to_string_lossy().to_string();
                        c = true;
                    }
                }
            });
            c |= ui.checkbox(is_color, "Color Map (RGBA)").changed();
            if !*is_color {
                c |= ui.checkbox(normalize, "Normalize [0..1]").changed();
                c |= ui.checkbox(invert, "Invert").changed();
                c |= ui
                    .add(egui::DragValue::new(r16_size).range(16..=8192).prefix("RAW Size: "))
                    .changed();
            }
        }
        TerrainNode::Sculpt {
            delta,
            revision,
            strength,
            brush,
            radius,
            falloff,
            ..
        } => {
            ui.label(
                egui::RichText::new("Drag LMB on 3D terrain to sculpt (RMB/Alt+LMB orbits)")
                    .size(11.0),
            );
            ui.horizontal_wrapped(|ui| {
                for b in BrushKind::all() {
                    if ui.selectable_label(*brush == *b, b.label()).clicked() {
                        *brush = *b;
                    }
                }
            });
            ui.add(egui::Slider::new(radius, 0.02..=0.35).text("Radius"));
            ui.add(egui::Slider::new(strength, 0.02..=1.0).text("Strength"));
            ui.add(egui::Slider::new(falloff, 0.0..=1.0).text("Falloff"));
            if ui.button("Clear Sculpt").clicked() {
                delta.fill(0.0);
                *revision += 1;
                c = true;
            }
        }
        TerrainNode::MaskPaint {
            values,
            revision,
            brush,
            radius,
            falloff,
            strength,
            ..
        } => {
            ui.label(
                egui::RichText::new("Drag LMB on 3D terrain to paint mask (RMB/Alt+LMB orbits)")
                    .size(11.0),
            );
            ui.horizontal_wrapped(|ui| {
                for b in BrushKind::all() {
                    if ui.selectable_label(*brush == *b, b.label()).clicked() {
                        *brush = *b;
                    }
                }
            });
            ui.add(egui::Slider::new(radius, 0.02..=0.35).text("Radius"));
            ui.add(egui::Slider::new(strength, 0.05..=1.0).text("Strength"));
            ui.add(egui::Slider::new(falloff, 0.0..=1.0).text("Falloff"));
            if ui.button("Clear Mask").clicked() {
                values.fill(0.0);
                *revision += 1;
                c = true;
            }
        }
        TerrainNode::Spline {
            kind,
            points,
            width,
            falloff,
            depth,
            smoothness,
        } => {
            ui.label(
                egui::RichText::new("Drag handles in 3D · Shift+Click terrain to add point")
                    .size(11.0),
            );
            egui::ComboBox::from_label("Kind")
                .selected_text(format!("{kind:?}"))
                .show_ui(ui, |ui| {
                    c |= ui.selectable_value(kind, SplineKind::Road, "Road").changed();
                    c |= ui.selectable_value(kind, SplineKind::River, "River").changed();
                });
            c |= ui.add(egui::Slider::new(width, 0.005..=0.12).text("Width")).changed();
            c |= ui.add(egui::Slider::new(falloff, 0.005..=0.2).text("Falloff")).changed();
            c |= ui.add(egui::Slider::new(depth, 0.01..=0.4).text("Depth / Blend")).changed();
            c |= ui.add(egui::Slider::new(smoothness, 2..=20).text("Smoothness")).changed();

            ui.separator();
            ui.horizontal(|ui| {
                ui.strong(format!("Control Points ({})", points.len()));
                if ui.button("+ Pt").clicked() {
                    let next = points
                        .last()
                        .map(|p| [(p[0] + 0.08).min(0.95), (p[1] + 0.08).min(0.95)])
                        .unwrap_or([0.5, 0.5]);
                    points.push(next);
                    c = true;
                }
                if points.len() > 2 && ui.button("- Last").clicked() {
                    points.pop();
                    c = true;
                }
            });
            for (idx, pt) in points.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(format!("#{idx}"));
                    c |= ui
                        .add(egui::DragValue::new(&mut pt[0]).range(0.0..=1.0).speed(0.005))
                        .changed();
                    c |= ui
                        .add(egui::DragValue::new(&mut pt[1]).range(0.0..=1.0).speed(0.005))
                        .changed();
                });
            }
        }
        TerrainNode::ColorErosion {
            iterations,
            rain_rate,
            sediment_capacity,
            erosion_rate,
            deposition_rate,
            evaporation,
            color_advect,
            sediment_tint,
        } => {
            c |= ui.add(egui::Slider::new(iterations, 4..=120).text("Iterations")).changed();
            c |= ui.add(egui::Slider::new(rain_rate, 0.002..=0.06).text("Rain Rate")).changed();
            c |= ui.add(egui::Slider::new(sediment_capacity, 0.5..=12.0).text("Capacity")).changed();
            c |= ui.add(egui::Slider::new(erosion_rate, 0.05..=1.0).text("Erosion")).changed();
            c |= ui.add(egui::Slider::new(deposition_rate, 0.05..=1.0).text("Deposition")).changed();
            c |= ui.add(egui::Slider::new(evaporation, 0.005..=0.15).text("Evaporation")).changed();
            c |= ui.add(egui::Slider::new(color_advect, 0.0..=1.5).text("Color Advect")).changed();
            ui.horizontal(|ui| {
                ui.label("Sediment Tint");
                c |= ui.color_edit_button_rgb(sediment_tint).changed();
            });
        }
        TerrainNode::RiversLakes {
            river_threshold,
            carve_depth,
            carve_width,
            lake_min_depth,
            max_lake_depth,
        } => {
            c |= ui.add(egui::Slider::new(river_threshold, 0.1..=0.85).text("River Threshold")).changed();
            c |= ui.add(egui::Slider::new(carve_depth, 0.0..=0.4).text("Carve Depth")).changed();
            c |= ui.add(egui::Slider::new(carve_width, 0..=5).text("Channel Width")).changed();
            c |= ui.add(egui::Slider::new(lake_min_depth, 0.001..=0.05).text("Lake Min Depth")).changed();
            c |= ui.add(egui::Slider::new(max_lake_depth, 0.05..=1.0).text("Max Lake Depth")).changed();
        }
        TerrainNode::Snowfield {
            altitude,
            max_slope,
            depth,
            drift_iters,
            wind_angle,
        } => {
            c |= ui.add(egui::Slider::new(altitude, 0.0..=1.0).text("Snowline Alt")).changed();
            c |= ui.add(egui::Slider::new(max_slope, 15.0..=80.0).text("Max Slope")).changed();
            c |= ui.add(egui::Slider::new(depth, 0.01..=0.4).text("Depth")).changed();
            c |= ui.add(egui::Slider::new(drift_iters, 0..=48).text("Drift Iters")).changed();
            c |= ui.add(egui::Slider::new(wind_angle, 0.0..=360.0).text("Wind Angle")).changed();
        }
        TerrainNode::Glacier {
            iterations,
            snowline,
            flow_rate,
            carve_strength,
            ice_thickness,
        } => {
            c |= ui.add(egui::Slider::new(iterations, 4..=64).text("Iterations")).changed();
            c |= ui.add(egui::Slider::new(snowline, 0.1..=0.95).text("Snowline")).changed();
            c |= ui.add(egui::Slider::new(flow_rate, 0.05..=1.0).text("Ice Flow")).changed();
            c |= ui.add(egui::Slider::new(carve_strength, 0.0..=1.2).text("Carve Strength")).changed();
            c |= ui.add(egui::Slider::new(ice_thickness, 0.02..=0.4).text("Max Ice")).changed();
        }
        TerrainNode::DebrisScatter {
            min_slope,
            max_slope,
            density,
            min_spacing,
            rock_scale,
            embed_strength,
            seed,
        } => {
            if let Some(cnt) = scatter_count {
                ui.label(egui::RichText::new(format!("Scatter Points: {cnt}")).monospace());
            }
            c |= ui.add(egui::Slider::new(min_slope, 0.0..=75.0).text("Min Slope")).changed();
            c |= ui.add(egui::Slider::new(max_slope, 10.0..=89.0).text("Max Slope")).changed();
            c |= ui.add(egui::Slider::new(density, 0.05..=1.0).text("Density")).changed();
            c |= ui.add(egui::Slider::new(min_spacing, 0.012..=0.15).text("Min Spacing")).changed();
            c |= ui.add(egui::Slider::new(rock_scale, 0.005..=0.08).text("Rock Scale")).changed();
            c |= ui.add(egui::Slider::new(embed_strength, 0.0..=0.15).text("Embed Relief")).changed();
            c |= seed_row(ui, seed);
        }
        TerrainNode::Output => {
            ui.label("Final graph output node.");
            ui.label("Connect Height, Color, and up to 4 RGBA Splat masks for Game Pack export.");
        }
    }
    (c, action)
}
