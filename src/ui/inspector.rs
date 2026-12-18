use eframe::egui;
use egui_flex::{item, Flex, FlexAlign};
use egui_snarl::NodeId;

use crate::graph::node::{BiomePreset, ColorStop, SocketType, TerrainNode};
use crate::graph::schema::{ParamDescriptor, ParamKind, ParamValue, TerrainNodeMeta};
use crate::ui::icons::{self, Icon};
use crate::ui::theme;

pub struct Preview2D {
    pub texture: Option<egui::TextureHandle>,
    pub min_val: f32,
    pub max_val: f32,
    pub min_m: f32,
    pub max_m: f32,
    pub mem_bytes: u64,
    pub slope_hist: [f32; 16],
    pub source_label: String,
    pub last_hash: u64,
}

impl Default for Preview2D {
    fn default() -> Self {
        Self {
            texture: None,
            min_val: 0.0,
            max_val: 1.0,
            min_m: 0.0,
            max_m: 512.0,
            mem_bytes: 0,
            slope_hist: [0.0; 16],
            source_label: "None".to_string(),
            last_hash: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorAction {
    ExpandGroup(NodeId),
    SaveMacro(NodeId),
    OpenSeedExplorer(NodeId),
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
    icons::ensure_icon_fonts(ui.ctx());
    let mut out = InspectorOutput {
        params_changed: false,
        inspect_requested: None,
        action: None,
    };

    let p = theme::palette_for_ui(ui);
    let (Some(node_id), Some(node)) = (selected, node) else {
        theme::section_card(ui, "SELECTION", |ui| {
            ui.label(
                egui::RichText::new("Select a node to edit parameters.")
                    .size(11.5)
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
        let cat = node.category();
        ui.label(icons::rich(icons::category_icon(cat), 15.0, cat.header_color()))
            .on_hover_text(cat.label());
        ui.heading(node.title());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icons::icon_button(ui, Icon::Grid3x3, false, "3x3 Seed Explorer")
                .clicked()
            {
                out.action = Some(InspectorAction::OpenSeedExplorer(node_id));
            }
            if icons::icon_button(ui, Icon::Eye, false, "Inspect in 3D Viewport (D)").clicked() {
                out.inspect_requested = Some((node_id, 0));
            }
        });
    });
    ui.add_space(4.0);

    egui::ScrollArea::vertical()
        .id_salt("inspector-scroll")
        .show(ui, |ui| {
            let (changed, action) = theme::section_card(ui, "PARAMETERS", |ui| {
                let mut changed = draw_schema_params(ui, node);
                let (extra_changed, action) =
                    draw_node_extras(ui, node_id, node, portal_names, scatter_count);
                changed |= extra_changed;
                (changed, action)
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

    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!("{:.1}m .. {:.1}m", preview.min_m, preview.max_m))
                .monospace()
                .size(11.0)
                .color(p.text_muted),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let mem_kb = preview.mem_bytes as f64 / 1024.0;
            let mem_str = if mem_kb >= 1024.0 {
                format!("{:.2} MB", mem_kb / 1024.0)
            } else {
                format!("{:.0} KB", mem_kb)
            };
            ui.label(egui::RichText::new(mem_str).monospace().size(11.0).color(p.text_muted));
        });
    });

    // Slope Distribution Histogram (0..90 deg)
    let hist_w = ui.available_width().max(80.0);
    let (hrect, _) = ui.allocate_exact_size(egui::vec2(hist_w, 34.0), egui::Sense::hover());
    let hpainter = ui.painter_at(hrect);
    hpainter.rect_filled(hrect, 2.0, p.bg_elevated);
    let bw = hrect.width() / 16.0;
    for (i, &frac) in preview.slope_hist.iter().enumerate() {
        let bar_h = (frac.clamp(0.0, 1.0) * (hrect.height() - 4.0)).max(1.0);
        let bx0 = hrect.left() + i as f32 * bw + 1.0;
        let bx1 = (bx0 + bw - 2.0).max(bx0 + 1.0);
        let bar = egui::Rect::from_min_max(
            egui::pos2(bx0, hrect.bottom() - 2.0 - bar_h),
            egui::pos2(bx1, hrect.bottom() - 2.0),
        );
        hpainter.rect_filled(bar, 1.0, p.accent);
    }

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

fn seed_row(ui: &mut egui::Ui, seed: &mut u32, tooltip: &str) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label("Seed").on_hover_text(tooltip);
        changed |= ui
            .add(egui::DragValue::new(seed).range(0..=999_999))
            .on_hover_text(tooltip)
            .changed();
        if icons::icon_button(ui, Icon::Dice5, false, "Randomize Seed").clicked() {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) % 100_000;
            changed = true;
        }
    });
    changed
}

pub fn draw_schema_params(ui: &mut egui::Ui, node: &mut TerrainNode) -> bool {
    let mut changed = false;
    let schema = node.param_schema();
    for desc in schema {
        changed |= draw_single_param(ui, node, desc);
    }
    changed
}

fn draw_single_param(
    ui: &mut egui::Ui,
    node: &mut TerrainNode,
    desc: &ParamDescriptor,
) -> bool {
    let Some(val) = node.get_param(desc.key) else {
        return false;
    };

    match (desc.kind, val) {
        (
            ParamKind::FloatRange {
                min,
                max,
                speed: _,
                unit,
            },
            ParamValue::Float(mut v),
        ) => {
            let mut slider = egui::Slider::new(&mut v, min..=max).text(desc.label);
            if !unit.is_empty() {
                slider = slider.suffix(format!(" {unit}"));
            }
            let resp = ui.add(slider).on_hover_text(desc.tooltip);
            if resp.changed() {
                return node.set_param(desc.key, ParamValue::Float(v));
            }
            false
        }
        (ParamKind::IntRange { min, max, unit }, ParamValue::Int(mut v)) => {
            let mut slider = egui::Slider::new(&mut v, min..=max).text(desc.label);
            if !unit.is_empty() {
                slider = slider.suffix(format!(" {unit}"));
            }
            let resp = ui.add(slider).on_hover_text(desc.tooltip);
            if resp.changed() {
                return node.set_param(desc.key, ParamValue::Int(v));
            }
            false
        }
        (ParamKind::Enum { variants }, ParamValue::EnumIdx(mut idx)) => {
            let selected_text = variants.get(idx).copied().unwrap_or("Unknown");
            let mut c = false;
            let resp = egui::ComboBox::from_label(desc.label)
                .selected_text(selected_text)
                .show_ui(ui, |ui| {
                    for (i, name) in variants.iter().enumerate() {
                        if ui.selectable_value(&mut idx, i, *name).changed() {
                            c = true;
                        }
                    }
                });
            resp.response.on_hover_text(desc.tooltip);
            if c {
                return node.set_param(desc.key, ParamValue::EnumIdx(idx));
            }
            false
        }
        (ParamKind::Bool, ParamValue::Bool(mut v)) => {
            let resp = ui.checkbox(&mut v, desc.label).on_hover_text(desc.tooltip);
            if resp.changed() {
                return node.set_param(desc.key, ParamValue::Bool(v));
            }
            false
        }
        (ParamKind::Vec2 { speed, unit }, ParamValue::Vec2(mut v)) => {
            let mut c = false;
            ui.horizontal(|ui| {
                ui.label(desc.label).on_hover_text(desc.tooltip);
                let suffix = if unit.is_empty() {
                    String::new()
                } else {
                    format!(" {unit}")
                };
                c |= ui
                    .add(egui::DragValue::new(&mut v[0]).speed(speed).suffix(suffix.clone()))
                    .on_hover_text(desc.tooltip)
                    .changed();
                c |= ui
                    .add(egui::DragValue::new(&mut v[1]).speed(speed).suffix(suffix))
                    .on_hover_text(desc.tooltip)
                    .changed();
            });
            if c {
                return node.set_param(desc.key, ParamValue::Vec2(v));
            }
            false
        }
        (ParamKind::ColorRgb, ParamValue::ColorRgb(mut rgb)) => {
            let mut c = false;
            ui.horizontal(|ui| {
                ui.label(desc.label).on_hover_text(desc.tooltip);
                c |= ui.color_edit_button_rgb(&mut rgb).changed();
            });
            if c {
                return node.set_param(desc.key, ParamValue::ColorRgb(rgb));
            }
            false
        }
        (ParamKind::Seed, ParamValue::Seed(mut seed)) => {
            if seed_row(ui, &mut seed, desc.tooltip) {
                return node.set_param(desc.key, ParamValue::Seed(seed));
            }
            false
        }
        (ParamKind::AssetPath { extensions }, ParamValue::AssetPath(mut path)) => {
            let mut c = false;
            ui.label(desc.label).on_hover_text(desc.tooltip);
            ui.horizontal(|ui| {
                c |= ui.text_edit_singleline(&mut path).changed();
                if ui.button("Browse...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Assets", extensions)
                        .pick_file()
                    {
                        path = p.to_string_lossy().to_string();
                        c = true;
                    }
                }
            });
            if c {
                return node.set_param(desc.key, ParamValue::AssetPath(path));
            }
            false
        }
        (ParamKind::ColorRamp, ParamValue::ColorStops(mut stops)) => {
            let mut c = false;
            ui.strong("Biome Presets");
            ui.horizontal_wrapped(|ui| {
                for preset in BiomePreset::all() {
                    if ui.button(preset.label()).clicked() {
                        stops = preset.stops();
                        c = true;
                    }
                }
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.strong(desc.label);
                if stops.len() < 8
                    && icons::small_icon_button(ui, Icon::Plus, false, "Add Color Stop").clicked()
                {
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
                    if idx > 0 && icons::small_icon_button(ui, Icon::X, false, "Remove Stop").clicked() {
                        remove_idx = Some(idx);
                    }
                });
            }
            if let Some(idx) = remove_idx {
                stops.remove(idx);
                c = true;
            }
            if c {
                return node.set_param(desc.key, ParamValue::ColorStops(stops));
            }
            false
        }
        (ParamKind::Curve, ParamValue::Curve(mut points)) => {
            let mut c = false;
            ui.separator();
            ui.horizontal(|ui| {
                ui.strong(format!("{} ({})", desc.label, points.len()));
                if icons::small_icon_button(ui, Icon::Plus, false, "Add Curve Point").clicked() {
                    let next = points
                        .last()
                        .map(|p| [(p[0] + 0.08).min(0.95), (p[1] + 0.08).min(0.95)])
                        .unwrap_or([0.5, 0.5]);
                    points.push(next);
                    c = true;
                }
                if points.len() > 2
                    && icons::small_icon_button(ui, Icon::Minus, false, "Remove Last Point").clicked()
                {
                    points.pop();
                    c = true;
                }
            });
            let plot_size = egui::vec2(ui.available_width().max(140.0), 110.0);
            let (rect, resp) = ui.allocate_exact_size(plot_size, egui::Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 3.0, egui::Color32::from_gray(24));
            painter.rect_stroke(
                rect,
                3.0,
                egui::Stroke::new(1.0, egui::Color32::from_gray(64)),
                egui::StrokeKind::Inside,
            );
            for step in 1..4 {
                let f = step as f32 * 0.25;
                let gx = egui::lerp(rect.left()..=rect.right(), f);
                let gy = egui::lerp(rect.bottom()..=rect.top(), f);
                painter.line_segment(
                    [egui::pos2(gx, rect.top()), egui::pos2(gx, rect.bottom())],
                    egui::Stroke::new(1.0, egui::Color32::from_gray(40)),
                );
                painter.line_segment(
                    [egui::pos2(rect.left(), gy), egui::pos2(rect.right(), gy)],
                    egui::Stroke::new(1.0, egui::Color32::from_gray(40)),
                );
            }
            let to_screen = |p: [f32; 2]| {
                egui::pos2(
                    egui::lerp(rect.left()..=rect.right(), p[0].clamp(0.0, 1.0)),
                    egui::lerp(rect.bottom()..=rect.top(), p[1].clamp(0.0, 1.0)),
                )
            };
            if let Some(pos) = resp.interact_pointer_pos() {
                if resp.dragged() || resp.clicked() {
                    let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                    let ny = ((rect.bottom() - pos.y) / rect.height().max(1.0)).clamp(0.0, 1.0);
                    if let Some((best_idx, _)) = points
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            let da = (a[0] - nx).hypot(a[1] - ny);
                            let db = (b[0] - nx).hypot(b[1] - ny);
                            da.total_cmp(&db)
                        })
                    {
                        points[best_idx] = [nx, ny];
                        c = true;
                    }
                }
            }
            if points.len() >= 2 {
                let mut sorted = points.clone();
                sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));
                let screen_pts: Vec<egui::Pos2> = sorted.into_iter().map(to_screen).collect();
                painter.add(egui::Shape::line(
                    screen_pts,
                    egui::Stroke::new(1.8, egui::Color32::from_rgb(130, 185, 240)),
                ));
            }
            for pt in &points {
                painter.circle_filled(to_screen(*pt), 3.8, egui::Color32::from_rgb(235, 240, 248));
            }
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
            if c {
                return node.set_param(desc.key, ParamValue::Curve(points));
            }
            false
        }
        _ => false,
    }
}

fn draw_node_extras(
    ui: &mut egui::Ui,
    node_id: NodeId,
    node: &mut TerrainNode,
    portal_names: &[(String, SocketType)],
    scatter_count: Option<usize>,
) -> (bool, Option<InspectorAction>) {
    let mut c = false;
    let mut action = None;
    match node {
        TerrainNode::PortalOut { name, .. } => {
            ui.horizontal(|ui| {
                ui.label("Portal Name");
                c |= ui.text_edit_singleline(name).changed();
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
        }
        TerrainNode::Reroute { socket } => {
            let sock_label = match socket {
                SocketType::Heightfield => "Heightfield",
                SocketType::Mask => "Mask",
                SocketType::Color => "Color",
            };
            ui.horizontal(|ui| {
                ui.label("Routed Signal");
                ui.colored_label(socket.color(), sock_label);
            });
            ui.label(
                egui::RichText::new(
                    "Drag knot to route spline · Double-click any wire to add points · Delete to dissolve",
                )
                .small()
                .weak(),
            );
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
                if icons::icon_text_button(
                    ui,
                    Icon::Ungroup,
                    "Expand",
                    false,
                    "Expand Group back into individual nodes",
                )
                .clicked()
                {
                    action = Some(InspectorAction::ExpandGroup(node_id));
                }
                if icons::icon_text_button(
                    ui,
                    Icon::Save,
                    "Save Macro",
                    false,
                    "Save Group as reusable .tmacro.json",
                )
                .clicked()
                {
                    action = Some(InspectorAction::SaveMacro(node_id));
                }
            });
        }
        TerrainNode::Sculpt {
            delta, revision, ..
        } => {
            ui.label(
                egui::RichText::new("Drag LMB on 3D terrain to sculpt (RMB/Alt+LMB orbits)")
                    .size(11.0),
            );
            if ui.button("Clear Sculpt").clicked() {
                delta.fill(0.0);
                *revision += 1;
                c = true;
            }
        }
        TerrainNode::MaskPaint {
            values, revision, ..
        } => {
            ui.label(
                egui::RichText::new("Drag LMB on 3D terrain to paint mask (RMB/Alt+LMB orbits)")
                    .size(11.0),
            );
            if ui.button("Clear Mask").clicked() {
                values.fill(0.0);
                *revision += 1;
                c = true;
            }
        }
        TerrainNode::Spline { .. } => {
            ui.label(
                egui::RichText::new("Drag handles in 3D · Shift+Click terrain to add point")
                    .size(11.0),
            );
        }
        TerrainNode::Stamp { .. } => {
            ui.label(
                egui::RichText::new("Drag gizmo in 3D to move Stamp · Shift+Drag to scale/rotate")
                    .size(11.0),
            );
        }
        TerrainNode::HydraulicErosion {
            iterations,
            rain_rate,
            sediment_capacity,
            erosion_rate,
            deposition_rate,
            evaporation,
            min_slope,
            downcutting,
            lateral_erosion,
            rock_softness,
            suspended_ratio,
            preset,
            ..
        } => {
            use crate::graph::node::ErosionPreset;
            ui.horizontal_wrapped(|ui| {
                ui.label("Presets:");
                for p_kind in [
                    ErosionPreset::Alpine,
                    ErosionPreset::Canyon,
                    ErosionPreset::Badlands,
                    ErosionPreset::GentleRolling,
                    ErosionPreset::Coastal,
                ] {
                    if ui.selectable_label(*preset == p_kind, p_kind.label()).clicked() {
                        *preset = p_kind;
                        if let Some((it, r, cap, er, dep, ev, ms, dc, lat, soft, susp)) = p_kind.params() {
                            *iterations = it;
                            *rain_rate = r;
                            *sediment_capacity = cap;
                            *erosion_rate = er;
                            *deposition_rate = dep;
                            *evaporation = ev;
                            *min_slope = ms;
                            *downcutting = dc;
                            *lateral_erosion = lat;
                            *rock_softness = soft;
                            *suspended_ratio = susp;
                        }
                        c = true;
                    }
                }
            });
        }
        TerrainNode::DebrisScatter { .. } | TerrainNode::AssetScatter { .. } => {
            if let Some(cnt) = scatter_count {
                ui.label(egui::RichText::new(format!("Scatter Points: {cnt}")).monospace());
            }
        }
        TerrainNode::Output => {
            ui.label("Final graph output node.");
            ui.label("Connect Height, Color, and up to 4 RGBA Splat masks for Game Pack export.");
        }
        _ => {}
    }
    (c, action)
}
