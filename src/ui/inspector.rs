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
    pub elev_hist: [f32; 64],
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
            elev_hist: [0.0; 64],
            source_label: "None".to_string(),
            last_hash: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorAction {
    DiveGroup(NodeId),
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
    show_inspector_pane_with_footer(
        ui,
        selected,
        node,
        portal_names,
        scatter_count,
        preview,
        preview.map(|p| &p.elev_hist),
        |_| {},
    )
}

pub fn show_inspector_pane_with_footer(
    ui: &mut egui::Ui,
    selected: Option<NodeId>,
    node: Option<&mut TerrainNode>,
    portal_names: &[(String, SocketType)],
    scatter_count: Option<usize>,
    preview: Option<&Preview2D>,
    elev_hist: Option<&[f32; 64]>,
    add_footer: impl FnOnce(&mut egui::Ui),
) -> InspectorOutput {
    show_inspector_pane_full(
        ui,
        selected,
        node,
        portal_names,
        scatter_count,
        preview,
        preview,
        elev_hist,
        add_footer,
    )
}

fn enum_hover_rects_id() -> egui::Id {
    egui::Id::unique("orogenax-insp-enum-rects")
}

pub fn clear_enum_hover_rects(ctx: &egui::Context) {
    ctx.data_mut(|d| {
        d.insert_temp::<Vec<egui::Rect>>(enum_hover_rects_id(), Vec::new());
    });
}

fn register_enum_hover_rect(ctx: &egui::Context, rect: egui::Rect) {
    ctx.data_mut(|d| {
        let mut rects = d
            .get_temp::<Vec<egui::Rect>>(enum_hover_rects_id())
            .unwrap_or_default();
        rects.push(rect);
        d.insert_temp(enum_hover_rects_id(), rects);
    });
}

pub fn is_enum_dropdown_hovered(ctx: &egui::Context) -> bool {
    let Some(pos) = ctx.pointer_hover_pos() else {
        return false;
    };
    ctx.data(|d| {
        d.get_temp::<Vec<egui::Rect>>(enum_hover_rects_id())
            .is_some_and(|rects| rects.iter().any(|r| r.contains(pos)))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn show_inspector_pane_full(
    ui: &mut egui::Ui,
    selected: Option<NodeId>,
    node: Option<&mut TerrainNode>,
    portal_names: &[(String, SocketType)],
    scatter_count: Option<usize>,
    preview: Option<&Preview2D>,
    telemetry: Option<&Preview2D>,
    elev_hist: Option<&[f32; 64]>,
    add_footer: impl FnOnce(&mut egui::Ui),
) -> InspectorOutput {
    icons::ensure_icon_fonts(ui.ctx());
    clear_enum_hover_rects(ui.ctx());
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
        ui.label(
            egui::RichText::new(node.title())
                .font(icons::semibold_font_id(14.0))
                .color(p.text_primary),
        )
        .on_hover_text(node.description());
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
    ui.add_space(6.0);
    let sep_rect = ui.available_rect_before_wrap();
    ui.painter().hline(
        sep_rect.x_range(),
        sep_rect.top(),
        egui::Stroke::new(1.0, p.border_subtle),
    );
    ui.add_space(6.0);

    if let Some(tel) = telemetry {
        if !matches!(node, TerrainNode::Output | TerrainNode::Reroute { .. }) {
            show_telemetry_strip(ui, tel);
            ui.add_space(6.0);
        }
    }

    egui::ScrollArea::vertical()
        .id_salt("inspector-scroll")
        .show(ui, |ui| {
            let (changed, action) = theme::section_card(ui, "PARAMETERS", |ui| {
                ui.spacing_mut().item_spacing.y = 7.0;
                let mut changed = false;
                if let TerrainNode::ModifierOp { modifier, .. } = node {
                    let body_id = ui.make_persistent_id(("standalone-mod-body", node_id));
                    changed |= crate::ui::modifiers_ui::draw_modifier_body(
                        ui, body_id, modifier, elev_hist,
                    );
                    let def_mod = modifier.default_like();
                    if modifier.has_params() && *modifier != def_mod {
                        ui.horizontal(|ui| {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if icons::icon_text_button(
                                    ui,
                                    Icon::RotateCcw,
                                    "Reset",
                                    false,
                                    "Reset Modifier Parameters",
                                )
                                .clicked()
                                {
                                    *modifier = def_mod;
                                    changed = true;
                                }
                            });
                        });
                    }
                    if modifier.has_params() {
                        ui.add_space(4.0);
                    }
                }
                changed |= draw_schema_params(ui, node);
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
                ui.add_space(10.0);
                show_preview_block(ui, p);
            }
            ui.add_space(12.0);
            add_footer(ui);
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
                ui.label(
                    egui::RichText::new(&preview.source_label)
                        .font(icons::semibold_font_id(11.5))
                        .color(p.text_primary),
                );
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

fn show_telemetry_strip(ui: &mut egui::Ui, tel: &Preview2D) {
    let p = theme::palette_for_ui(ui);
    egui::Frame::NONE
        .fill(p.bg_base)
        .stroke(egui::Stroke::new(1.0, p.border_subtle))
        .corner_radius(egui::CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{:.1}m – {:.1}m", tel.min_m, tel.max_m))
                        .monospace()
                        .size(10.5)
                        .color(p.text_primary),
                )
                .on_hover_text(format!("Normalized range: {:.3} .. {:.3}", tel.min_val, tel.max_val));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mem_kb = tel.mem_bytes as f64 / 1024.0;
                    let mem_str = if mem_kb >= 1024.0 {
                        format!("{:.1} MB", mem_kb / 1024.0)
                    } else {
                        format!("{:.0} KB", mem_kb)
                    };
                    ui.label(
                        egui::RichText::new(mem_str)
                            .monospace()
                            .size(10.0)
                            .color(p.text_muted),
                    );
                });
            });
            ui.add_space(3.0);
            let total_w = ui.available_width().max(96.0);
            let gap = 6.0;
            let half_w = ((total_w - gap) * 0.5).max(40.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                // Elevation histogram (filled curve)
                let (erect, eresp) =
                    ui.allocate_exact_size(egui::vec2(half_w, 22.0), egui::Sense::hover());
                let ep = ui.painter_at(erect);
                ep.rect_filled(erect, 2.0, p.bg_surface);
                let mut pts = Vec::with_capacity(66);
                pts.push(egui::pos2(erect.left(), erect.bottom() - 1.0));
                for (i, &frac) in tel.elev_hist.iter().enumerate() {
                    let t = i as f32 / 63.0;
                    let x = egui::lerp(erect.left()..=erect.right(), t);
                    let y = erect.bottom() - 1.0 - frac.clamp(0.0, 1.0) * (erect.height() - 3.0);
                    pts.push(egui::pos2(x, y));
                }
                pts.push(egui::pos2(erect.right(), erect.bottom() - 1.0));
                ep.add(egui::Shape::line(
                    pts[1..pts.len() - 1].to_vec(),
                    egui::Stroke::new(1.2, p.accent),
                ));
                for w in pts[1..pts.len() - 1].windows(2) {
                    let quad = vec![
                        egui::pos2(w[0].x, erect.bottom() - 1.0),
                        w[0],
                        w[1],
                        egui::pos2(w[1].x, erect.bottom() - 1.0),
                    ];
                    ep.add(egui::Shape::convex_polygon(
                        quad,
                        p.accent.gamma_multiply(0.22),
                        egui::Stroke::NONE,
                    ));
                }
                eresp.on_hover_text("Elevation distribution (low → high)");

                // Slope histogram (0°..90°)
                let (srect, sresp) =
                    ui.allocate_exact_size(egui::vec2(half_w, 22.0), egui::Sense::hover());
                let sp = ui.painter_at(srect);
                sp.rect_filled(srect, 2.0, p.bg_surface);
                let bw = srect.width() / 16.0;
                for (i, &frac) in tel.slope_hist.iter().enumerate() {
                    let bar_h = (frac.clamp(0.0, 1.0) * (srect.height() - 3.0)).max(1.0);
                    let bx0 = srect.left() + i as f32 * bw + 0.5;
                    let bx1 = (bx0 + bw - 1.0).max(bx0 + 1.0);
                    sp.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(bx0, srect.bottom() - 1.0 - bar_h),
                            egui::pos2(bx1, srect.bottom() - 1.0),
                        ),
                        1.0,
                        p.text_muted,
                    );
                }
                sresp.on_hover_text("Slope distribution (0° → 90°)");
            });
        });
}

fn show_preview_block(ui: &mut egui::Ui, preview: &Preview2D) {
    theme::section_card(ui, "2D FIELD PREVIEW", |ui| {
        show_preview_pane(ui, preview);
    });
}

fn format_studio_float(v: f32, span: f32, unit: &str) -> String {
    let base = if span <= 0.15 {
        format!("{v:.4}")
    } else if span <= 1.5 {
        format!("{v:.3}")
    } else if span <= 25.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.1}")
    };
    if unit.is_empty() {
        base
    } else {
        format!("{base} {unit}")
    }
}

pub(crate) fn param_row_layout<R>(
    ui: &mut egui::Ui,
    label: &str,
    tooltip: &str,
    add_control: impl FnOnce(&mut egui::Ui, f32) -> R,
) -> R {
    let p = theme::palette_for_ui(ui);
    let total_w = ui.available_width().max(120.0);
    let label_w = (total_w * 0.41).clamp(72.0, 128.0);
    let ctrl_w = (total_w - label_w - 10.0).max(60.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let (lrect, lresp) = ui.allocate_exact_size(egui::vec2(label_w, 24.0), egui::Sense::hover());
        let lbl_g = ((p.text_primary.r() as u16 * 2 + p.text_muted.r() as u16 * 3) / 5) as u8;
        ui.painter_at(lrect).text(
            egui::pos2(lrect.left(), lrect.center().y),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(11.5),
            egui::Color32::from_gray(lbl_g),
        );
        if !tooltip.is_empty() {
            lresp.on_hover_text(tooltip);
        }
        add_control(ui, ctrl_w)
    })
    .inner
}

pub(crate) fn studio_float_slider(
    ui: &mut egui::Ui,
    id_salt: &str,
    label: &str,
    value: &mut f32,
    min: f32,
    max: f32,
    unit: &str,
    tooltip: &str,
) -> bool {
    let p = theme::palette_for_ui(ui);
    let span = (max - min).abs().max(1e-6);
    let mut changed = false;

    param_row_layout(ui, label, tooltip, |ui, ctrl_w| {
        let edit_id = ui.make_persistent_id(("studio-edit-f32", id_salt));
        let mut editing = ui.data(|d| d.get_temp::<Option<String>>(edit_id)).flatten();

        if let Some(mut buf) = editing.take() {
            let te_resp = ui.add_sized(
                egui::vec2(ctrl_w, 24.0),
                egui::TextEdit::singleline(&mut buf).align(egui::Align2::RIGHT_CENTER),
            );
            te_resp.request_focus();
            let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
            let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
            if enter {
                if let Ok(parsed) = buf.trim().parse::<f32>() {
                    let clamped = parsed.clamp(min, max);
                    if (clamped - *value).abs() > 1e-6 {
                        *value = clamped;
                        changed = true;
                    }
                }
                ui.data_mut(|d| d.remove_temp::<Option<String>>(edit_id));
            } else if esc || te_resp.lost_focus() {
                ui.data_mut(|d| d.remove_temp::<Option<String>>(edit_id));
            } else {
                ui.data_mut(|d| d.insert_temp(edit_id, Some(buf)));
            }
            return;
        }

        let (rect, mut resp) =
            ui.allocate_exact_size(egui::vec2(ctrl_w, 24.0), egui::Sense::click_and_drag());
        if !tooltip.is_empty() {
            resp = resp.on_hover_text(tooltip);
        }
        let frac = ((*value - min) / span).clamp(0.0, 1.0);
        let active = resp.hovered() || resp.dragged();

        let painter = ui.painter_at(rect);
        painter.rect(
            rect,
            4.0,
            p.bg_base,
            egui::Stroke::new(1.0, if active { p.border_strong } else { p.border_subtle }),
            egui::StrokeKind::Inside,
        );
        if frac > 0.002 {
            let fill_w = ((rect.width() - 2.0) * frac).max(2.0);
            let fill_rect = egui::Rect::from_min_size(
                rect.min + egui::vec2(1.0, 1.0),
                egui::vec2(fill_w, rect.height() - 2.0),
            );
            let fill_col = if active {
                p.bg_active.gamma_multiply(0.75)
            } else {
                p.bg_track.gamma_multiply(0.7)
            };
            painter.rect_filled(fill_rect, 3.0, fill_col);
            if frac > 0.005 {
                let edge_x = (fill_rect.right() - 2.0).max(fill_rect.left());
                let edge_rect = egui::Rect::from_min_max(
                    egui::pos2(edge_x, rect.top() + 3.0),
                    egui::pos2(edge_x + 2.0, rect.bottom() - 3.0),
                );
                painter.rect_filled(
                    edge_rect,
                    1.0,
                    if active { p.accent } else { p.text_muted },
                );
            }
        }
        painter.text(
            egui::pos2(rect.right() - 9.0, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            format_studio_float(*value, span, unit),
            egui::FontId::proportional(11.5),
            p.text_primary,
        );

        if resp.double_clicked() {
            ui.data_mut(|d| d.insert_temp(edit_id, Some(format!("{value}"))));
        } else if resp.dragged() {
            let fine = if ui.input(|i| i.modifiers.shift) { 0.2 } else { 1.0 };
            let delta = resp.drag_delta().x / rect.width().max(1.0) * span * fine;
            let next = (*value + delta).clamp(min, max);
            if (next - *value).abs() > 1e-6 {
                *value = next;
                changed = true;
            }
        }
    });

    changed
}

pub(crate) fn studio_int_slider(
    ui: &mut egui::Ui,
    id_salt: &str,
    label: &str,
    value: &mut i64,
    min: i64,
    max: i64,
    unit: &str,
    tooltip: &str,
) -> bool {
    let p = theme::palette_for_ui(ui);
    let span = (max - min).max(1) as f32;
    let mut changed = false;

    param_row_layout(ui, label, tooltip, |ui, ctrl_w| {
        let drag_acc_id = ui.make_persistent_id(("studio-int-acc", id_salt));
        let (rect, mut resp) =
            ui.allocate_exact_size(egui::vec2(ctrl_w, 24.0), egui::Sense::click_and_drag());
        if !tooltip.is_empty() {
            resp = resp.on_hover_text(tooltip);
        }
        let frac = ((*value - min) as f32 / span).clamp(0.0, 1.0);
        let active = resp.hovered() || resp.dragged();

        let painter = ui.painter_at(rect);
        painter.rect(
            rect,
            4.0,
            p.bg_base,
            egui::Stroke::new(1.0, if active { p.border_strong } else { p.border_subtle }),
            egui::StrokeKind::Inside,
        );
        if frac > 0.002 {
            let fill_w = ((rect.width() - 2.0) * frac).max(2.0);
            let fill_rect = egui::Rect::from_min_size(
                rect.min + egui::vec2(1.0, 1.0),
                egui::vec2(fill_w, rect.height() - 2.0),
            );
            let fill_col = if active {
                p.bg_active.gamma_multiply(0.75)
            } else {
                p.bg_track.gamma_multiply(0.7)
            };
            painter.rect_filled(fill_rect, 3.0, fill_col);
            if frac > 0.005 {
                let edge_x = (fill_rect.right() - 2.0).max(fill_rect.left());
                let edge_rect = egui::Rect::from_min_max(
                    egui::pos2(edge_x, rect.top() + 3.0),
                    egui::pos2(edge_x + 2.0, rect.bottom() - 3.0),
                );
                painter.rect_filled(
                    edge_rect,
                    1.0,
                    if active { p.accent } else { p.text_muted },
                );
            }
        }
        let txt = if unit.is_empty() {
            format!("{value}")
        } else {
            format!("{value} {unit}")
        };
        painter.text(
            egui::pos2(rect.right() - 9.0, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            txt,
            egui::FontId::proportional(11.5),
            p.text_primary,
        );

        if resp.drag_started() {
            ui.data_mut(|d| d.insert_temp(drag_acc_id, *value as f32));
        }
        if resp.dragged() {
            let fine = if ui.input(|i| i.modifiers.shift) { 0.25 } else { 1.0 };
            let mut acc = ui.data(|d| d.get_temp::<f32>(drag_acc_id)).unwrap_or(*value as f32);
            acc = (acc + resp.drag_delta().x / rect.width().max(1.0) * span * fine)
                .clamp(min as f32, max as f32);
            ui.data_mut(|d| d.insert_temp(drag_acc_id, acc));
            let next = acc.round() as i64;
            if next != *value {
                *value = next;
                changed = true;
            }
        } else if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                let next = min + (t * span).round() as i64;
                if next != *value {
                    *value = next;
                    changed = true;
                }
            }
        }
    });

    changed
}

fn seed_row(ui: &mut egui::Ui, seed: &mut u32, tooltip: &str) -> bool {
    let mut changed = false;
    param_row_layout(ui, "Seed", tooltip, |ui, ctrl_w| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            changed |= ui
                .add_sized(
                    egui::vec2((ctrl_w - 30.0).max(40.0), 24.0),
                    egui::DragValue::new(seed).range(0..=999_999),
                )
                .on_hover_text(tooltip)
                .changed();
            if icons::icon_button(ui, Icon::Dice5, false, "Randomize Seed").clicked() {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) % 100_000;
                changed = true;
            }
        });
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
            if studio_float_slider(ui, desc.key, desc.label, &mut v, min, max, unit, desc.tooltip) {
                return node.set_param(desc.key, ParamValue::Float(v));
            }
            false
        }
        (ParamKind::IntRange { min, max, unit }, ParamValue::Int(mut v)) => {
            if studio_int_slider(ui, desc.key, desc.label, &mut v, min, max, unit, desc.tooltip) {
                return node.set_param(desc.key, ParamValue::Int(v));
            }
            false
        }
        (ParamKind::Enum { variants }, ParamValue::EnumIdx(mut idx)) => {
            let selected_text = variants.get(idx).copied().unwrap_or("Unknown");
            let mut c = false;
            let row_min = ui.cursor().min;
            param_row_layout(ui, desc.label, desc.tooltip, |ui, ctrl_w| {
                let resp = egui::ComboBox::from_id_salt(("insp-enum", desc.key))
                    .width(ctrl_w)
                    .selected_text(selected_text)
                    .show_ui(ui, |ui| {
                        for (i, name) in variants.iter().enumerate() {
                            if ui.selectable_value(&mut idx, i, *name).changed() {
                                c = true;
                            }
                        }
                    });
                let popup_open = resp.inner.is_some();
                let row_rect = egui::Rect::from_min_max(row_min, resp.response.rect.max);
                register_enum_hover_rect(ui.ctx(), row_rect);
                let hovered = resp.response.hovered() || ui.rect_contains_pointer(row_rect);
                if !variants.is_empty() && (hovered || popup_open) {
                    let step_down = ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown));
                    let step_up = ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp));
                    if step_down {
                        idx = (idx + 1) % variants.len();
                        c = true;
                    } else if step_up {
                        idx = (idx + variants.len() - 1) % variants.len();
                        c = true;
                    }
                    if c {
                        ui.ctx().request_repaint();
                    }
                }
                let tip = if desc.tooltip.is_empty() {
                    "Hover + ↑/↓ to cycle live".to_string()
                } else {
                    format!("{}\nHover + ↑/↓ to cycle live", desc.tooltip)
                };
                resp.response.on_hover_text(tip);
            });
            if c {
                return node.set_param(desc.key, ParamValue::EnumIdx(idx));
            }
            false
        }
        (ParamKind::Bool, ParamValue::Bool(mut v)) => {
            let mut c = false;
            param_row_layout(ui, desc.label, desc.tooltip, |ui, _| {
                if ui.checkbox(&mut v, "").on_hover_text(desc.tooltip).changed() {
                    c = true;
                }
            });
            if c {
                return node.set_param(desc.key, ParamValue::Bool(v));
            }
            false
        }
        (ParamKind::Vec2 { speed, unit }, ParamValue::Vec2(mut v)) => {
            let mut c = false;
            param_row_layout(ui, desc.label, desc.tooltip, |ui, ctrl_w| {
                let half_w = ((ctrl_w - 4.0) * 0.5).max(32.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let suffix = if unit.is_empty() {
                        String::new()
                    } else {
                        format!(" {unit}")
                    };
                    c |= ui
                        .add_sized(
                            egui::vec2(half_w, 24.0),
                            egui::DragValue::new(&mut v[0]).speed(speed).suffix(suffix.clone()),
                        )
                        .on_hover_text(desc.tooltip)
                        .changed();
                    c |= ui
                        .add_sized(
                            egui::vec2(half_w, 24.0),
                            egui::DragValue::new(&mut v[1]).speed(speed).suffix(suffix),
                        )
                        .on_hover_text(desc.tooltip)
                        .changed();
                });
            });
            if c {
                return node.set_param(desc.key, ParamValue::Vec2(v));
            }
            false
        }
        (ParamKind::ColorRgb, ParamValue::ColorRgb(mut rgb)) => {
            let mut c = false;
            param_row_layout(ui, desc.label, desc.tooltip, |ui, _| {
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
            let p = theme::palette_for_ui(ui);
            ui.label(
                egui::RichText::new("BIOME PRESETS")
                    .font(icons::semibold_font_id(10.0))
                    .color(p.text_muted),
            );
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
                ui.label(
                    egui::RichText::new(desc.label)
                        .font(icons::semibold_font_id(11.5))
                        .color(p.text_primary),
                );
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
                let p = theme::palette_for_ui(ui);
                ui.label(
                    egui::RichText::new(format!("{} ({})", desc.label, points.len()))
                        .font(icons::semibold_font_id(11.5))
                        .color(p.text_primary),
                );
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
            def_json,
            inputs,
            outputs,
        } => {
            ui.horizontal(|ui| {
                ui.label("Group Name");
                c |= ui.text_edit_singleline(name).changed();
            });
            ui.label(
                egui::RichText::new(format!("Inputs: {}   Outputs: {}", inputs.len(), outputs.len()))
                    .size(11.0)
                    .weak(),
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if icons::icon_text_button(
                    ui,
                    Icon::FolderOpen,
                    "Open Inside",
                    false,
                    "Dive inside macro graph (or double-click node)",
                )
                .clicked()
                {
                    action = Some(InspectorAction::DiveGroup(node_id));
                }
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

            if let Ok(mut def) = serde_json::from_str::<crate::graph::MacroDef>(def_json) {
                let mut def_dirty = false;
                if !def.exposed_params.is_empty() {
                    ui.add_space(6.0);
                    ui.separator();
                    let p = theme::palette_for_ui(ui);
                    ui.label(
                        egui::RichText::new("EXPOSED PARAMETERS")
                            .font(icons::semibold_font_id(10.0))
                            .color(p.text_muted),
                    );
                    for exp in def.exposed_params.clone() {
                        if let Some(inner_node) = def.snarl.get_node_mut(exp.node_id) {
                            let schema_opt = inner_node
                                .param_schema()
                                .iter()
                                .find(|d| d.key == exp.param_key)
                                .cloned();
                            if let Some(desc) = schema_opt {
                                ui.push_id((exp.node_id, exp.param_key.as_str()), |ui| {
                                    if draw_single_param(ui, inner_node, &desc) {
                                        def_dirty = true;
                                    }
                                });
                            }
                        }
                    }
                }
                ui.add_space(6.0);
                egui::CollapsingHeader::new("Expose Parameters")
                    .id_salt(("macro-expose", node_id))
                    .default_open(false)
                    .show(ui, |ui| {
                        let inner_list: Vec<(NodeId, String, Vec<(String, String)>)> = def
                            .snarl
                            .node_ids()
                            .filter(|(_, n)| !matches!(n, TerrainNode::Output | TerrainNode::Reroute { .. }))
                            .map(|(iid, n)| {
                                let keys = n
                                    .param_schema()
                                    .iter()
                                    .map(|d| (d.key.to_string(), d.label.to_string()))
                                    .collect();
                                (iid, n.title().to_string(), keys)
                            })
                            .collect();
                        for (iid, ntitle, keys) in inner_list {
                            if keys.is_empty() {
                                continue;
                            }
                            ui.label(egui::RichText::new(&ntitle).strong().size(11.0));
                            for (key, lbl) in keys {
                                let mut checked = def
                                    .exposed_params
                                    .iter()
                                    .any(|e| e.node_id == iid && e.param_key == key);
                                if ui.checkbox(&mut checked, &lbl).changed() {
                                    if checked {
                                        def.exposed_params.push(crate::graph::macro_def::ExposedMacroParam {
                                            node_id: iid,
                                            param_key: key,
                                            label: format!("{ntitle}.{lbl}"),
                                        });
                                    } else {
                                        def.exposed_params
                                            .retain(|e| !(e.node_id == iid && e.param_key == key));
                                    }
                                    def_dirty = true;
                                }
                            }
                        }
                    });
                if def_dirty {
                    if let Ok(updated) = serde_json::to_string(&def) {
                        *def_json = updated;
                        c = true;
                    }
                }
            }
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
        TerrainNode::SatMap {
            preset,
            range_min,
            range_max,
            bias,
            reverse,
            ..
        } => {
            ui.add_space(4.0);
            let p = theme::palette_for_ui(ui);
            let stops = preset.stops();
            let bar_w = ui.available_width().max(80.0);
            let (bar_rect, resp) =
                ui.allocate_exact_size(egui::vec2(bar_w, 20.0), egui::Sense::hover());
            let painter = ui.painter_at(bar_rect);
            let n_steps = 64usize;
            let lo = range_min.clamp(0.0, 0.99);
            let hi = range_max.max(lo + 0.01).clamp(0.01, 1.0);
            let b = bias.clamp(0.05, 0.95);
            for i in 0..n_steps {
                let u = i as f32 / (n_steps - 1) as f32;
                let mut t = ((u - lo) / (hi - lo)).clamp(0.0, 1.0);
                t = (t / ((((1.0 / b) - 2.0) * (1.0 - t)) + 1.0)).clamp(0.0, 1.0);
                if *reverse {
                    t = 1.0 - t;
                }
                let mut col = stops[0].color;
                for w in stops.windows(2) {
                    if t >= w[0].pos && t <= w[1].pos {
                        let f = ((t - w[0].pos) / (w[1].pos - w[0].pos).max(1e-5)).clamp(0.0, 1.0);
                        for ch in 0..4 {
                            col[ch] = w[0].color[ch] + (w[1].color[ch] - w[0].color[ch]) * f;
                        }
                        break;
                    }
                    if t > w[1].pos {
                        col = w[1].color;
                    }
                }
                let x0 = bar_rect.left() + bar_rect.width() * (i as f32 / n_steps as f32);
                let x1 = bar_rect.left() + bar_rect.width() * ((i + 1) as f32 / n_steps as f32) + 0.5;
                let c32 = egui::Color32::from_rgb(
                    (col[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (col[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (col[2].clamp(0.0, 1.0) * 255.0) as u8,
                );
                painter.rect_filled(
                    egui::Rect::from_min_max(
                        egui::pos2(x0, bar_rect.top()),
                        egui::pos2(x1, bar_rect.bottom()),
                    ),
                    0.0,
                    c32,
                );
            }
            painter.rect_stroke(
                bar_rect,
                egui::CornerRadius::same(4),
                egui::Stroke::new(1.0, p.border_subtle),
                egui::StrokeKind::Inside,
            );
            resp.on_hover_text(format!("{} satellite palette preview", preset.label()));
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
