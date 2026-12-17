use std::collections::{BTreeMap, HashMap, HashSet};

use eframe::egui::emath::TSTransform;
use eframe::egui::{self, pos2, vec2, Color32, Pos2, Rect, Stroke, Ui};
use egui_snarl::ui::{AnyPins, PinInfo, SnarlPin, SnarlStyle, SnarlViewer, SnarlWidget};
use egui_snarl::{InPin, InPinId, NodeId, OutPin, OutPinId, Snarl};

use super::diagnostics::{DiagnosticSeverity, NodeDiagnostic};
use super::node::{NodeCategory, TerrainNode};
use super::ops::{knife_cut_wires, try_auto_splice_node};
use super::{can_connect, GraphBackdrop, GraphDoc, NodeFlags};
use crate::ui::theme::{self, StudioPalette};

pub struct GraphOverlayData<'a> {
    pub node_flags: &'a mut BTreeMap<String, NodeFlags>,
    pub compare_node: &'a mut Option<(usize, NodeId, usize)>,
    pub diagnostics: &'a [NodeDiagnostic],
    pub cook_ms: &'a HashMap<(usize, NodeId), f32>,
    pub thumbnails: &'a HashMap<(usize, NodeId), egui::TextureId>,
    pub backdrops: &'a [GraphBackdrop],
    pub show_thumbnails: bool,
}

pub struct SnarlCanvasState {
    pub node_screen_rects: HashMap<NodeId, Rect>,
    pub out_pin_screen_pos: HashMap<OutPinId, Pos2>,
    pub in_pin_screen_pos: HashMap<InPinId, Pos2>,
    pub dropped_wire_menu_shown: bool,
    pub marquee_start: Option<Pos2>,
    pub marquee_current: Option<Pos2>,
    pub marquee_locked_transform: Option<TSTransform>,
    pub last_transform: TSTransform,
    pub last_snarl_selection: Vec<NodeId>,
    pub knife_mode: bool,
    pub knife_start: Option<Pos2>,
    pub knife_current: Option<Pos2>,
    pub show_minimap: bool,
    pub show_thumbnails: bool,
    pub dragging_node: Option<NodeId>,
}

impl Default for SnarlCanvasState {
    fn default() -> Self {
        Self {
            node_screen_rects: HashMap::new(),
            out_pin_screen_pos: HashMap::new(),
            in_pin_screen_pos: HashMap::new(),
            dropped_wire_menu_shown: false,
            marquee_start: None,
            marquee_current: None,
            marquee_locked_transform: None,
            last_transform: TSTransform::IDENTITY,
            last_snarl_selection: Vec::new(),
            knife_mode: false,
            knife_start: None,
            knife_current: None,
            show_minimap: true,
            show_thumbnails: true,
            dragging_node: None,
        }
    }
}

fn minimap_rect(canvas_rect: Rect) -> Rect {
    let size = vec2(148.0, 90.0);
    Rect::from_min_size(canvas_rect.right_bottom() - size - vec2(10.0, 10.0), size)
}

#[allow(clippy::too_many_arguments)]
pub fn show_snarl_with_marquee(
    ui: &mut Ui,
    snarl: &mut Snarl<TerrainNode>,
    style: &SnarlStyle,
    id_salt: impl std::hash::Hash + Copy + std::fmt::Debug,
    selected: &mut Option<NodeId>,
    selected_set: &mut HashSet<NodeId>,
    active_sheet: usize,
    inspected: &mut Option<(NodeId, usize)>,
    inspected_sheet: &mut usize,
    canvas: &mut SnarlCanvasState,
    graph_changed: &mut bool,
    expand_requested: &mut Option<NodeId>,
    save_macro_requested: &mut Option<NodeId>,
    overlays: Option<GraphOverlayData<'_>>,
) {
    canvas.dropped_wire_menu_shown = false;
    let canvas_rect = ui.available_rect_before_wrap();

    let (primary_pressed, primary_down, middle_down, alt_down, shift_down, press_pos, latest_pos) =
        ui.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
                i.pointer.middle_down(),
                i.modifiers.alt,
                i.modifiers.shift,
                i.pointer.press_origin().or_else(|| i.pointer.interact_pos()),
                i.pointer.latest_pos().or_else(|| i.pointer.interact_pos()),
            )
        });

    let palette = theme::palette_for_ui(ui);

    // Paint backdrops behind graph nodes
    if let Some(ref ov) = overlays {
        let painter = ui.painter_at(canvas_rect);
        for bd in ov.backdrops.iter().filter(|b| b.sheet == active_sheet) {
            let r_graph = Rect::from_min_max(pos2(bd.min[0], bd.min[1]), pos2(bd.max[0], bd.max[1]));
            let r_screen = canvas.last_transform.mul_rect(r_graph);
            let col = Color32::from_rgb(bd.color[0], bd.color[1], bd.color[2]);
            painter.rect(
                r_screen,
                6.0,
                Color32::from_rgba_unmultiplied(bd.color[0], bd.color[1], bd.color[2], 32),
                Stroke::new(1.2, col),
                egui::StrokeKind::Inside,
            );
            painter.text(
                r_screen.left_top() + vec2(8.0, 5.0),
                egui::Align2::LEFT_TOP,
                &bd.title,
                egui::FontId::proportional(12.0),
                col,
            );
        }
    }

    let has_minimap =
        canvas.show_minimap && canvas_rect.width() > 260.0 && canvas_rect.height() > 180.0;
    let mm_rect = minimap_rect(canvas_rect);
    let over_minimap = press_pos.map(|p| has_minimap && mm_rect.contains(p)).unwrap_or(false);

    let knife_gesture = canvas.knife_mode || (alt_down && shift_down);
    if knife_gesture && primary_pressed && !over_minimap && !egui::Popup::is_any_open(ui.ctx()) {
        if let Some(pos) = press_pos {
            if canvas_rect.contains(pos) {
                canvas.knife_start = Some(pos);
                canvas.knife_current = Some(pos);
            }
        }
    } else if canvas.knife_start.is_some() && primary_down {
        if let Some(pos) = latest_pos {
            canvas.knife_current = Some(pos);
        }
    }

    if canvas.knife_start.is_none()
        && canvas.marquee_start.is_none()
        && primary_pressed
        && !middle_down
        && !alt_down
        && !over_minimap
        && !egui::Popup::is_any_open(ui.ctx())
    {
        if let Some(pos) = press_pos {
            let over_node = canvas
                .node_screen_rects
                .iter()
                .find(|(_, r)| r.expand(10.0).contains(pos))
                .map(|(id, _)| *id);
            let over_pin = canvas
                .out_pin_screen_pos
                .values()
                .any(|p| p.distance(pos) <= 14.0)
                || canvas
                    .in_pin_screen_pos
                    .values()
                    .any(|p| p.distance(pos) <= 14.0);
            if let Some(nid) = over_node {
                if !over_pin {
                    canvas.dragging_node = Some(nid);
                }
            } else if canvas_rect.contains(pos) && !over_pin {
                canvas.marquee_start = Some(pos);
                canvas.marquee_current = Some(pos);
                canvas.marquee_locked_transform = Some(canvas.last_transform);
            }
        }
    } else if canvas.marquee_start.is_some() && primary_down {
        if let Some(pos) = latest_pos {
            canvas.marquee_current = Some(pos);
        }
    }

    let lock_tx = if canvas.knife_start.is_some() {
        Some(canvas.last_transform)
    } else {
        canvas.marquee_locked_transform
    };

    let widget = SnarlWidget::new().id_salt(id_salt).style(style.clone());
    let mut viewer = TerrainSnarlViewer {
        selected,
        selected_set,
        active_sheet,
        inspected,
        inspected_sheet,
        graph_changed,
        expand_requested,
        save_macro_requested,
        node_screen_rects: &mut canvas.node_screen_rects,
        out_pin_screen_pos: &mut canvas.out_pin_screen_pos,
        in_pin_screen_pos: Some(&mut canvas.in_pin_screen_pos),
        dropped_wire_menu_shown: &mut canvas.dropped_wire_menu_shown,
        lock_transform: lock_tx,
        to_global: canvas.last_transform,
        palette,
        overlays,
    };

    widget.show(snarl, &mut viewer, ui);
    canvas.last_transform = viewer.to_global;
    canvas
        .node_screen_rects
        .retain(|id, _| snarl.get_node(*id).is_some());
    canvas
        .out_pin_screen_pos
        .retain(|pin, _| snarl.get_node(pin.node).is_some());
    canvas
        .in_pin_screen_pos
        .retain(|pin, _| snarl.get_node(pin.node).is_some());

    // Handle drop-node-onto-wire auto-splice on drag release
    if !primary_down {
        if let Some(drag_id) = canvas.dragging_node.take() {
            if let Some(&rect) = canvas.node_screen_rects.get(&drag_id) {
                if try_auto_splice_node(
                    snarl,
                    drag_id,
                    rect,
                    &canvas.out_pin_screen_pos,
                    &canvas.in_pin_screen_pos,
                ) {
                    *graph_changed = true;
                }
            }
        }
    }

    // Handle knife wire-cut line drawing and cut execution
    if let (Some(k0), Some(k1)) = (canvas.knife_start, canvas.knife_current) {
        ui.painter_at(canvas_rect).line_segment(
            [k0, k1],
            Stroke::new(2.2, Color32::from_rgb(239, 68, 68)),
        );
        if !primary_down {
            if k0.distance(k1) > 6.0 {
                let cut = knife_cut_wires(
                    snarl,
                    k0,
                    k1,
                    &canvas.out_pin_screen_pos,
                    &canvas.in_pin_screen_pos,
                );
                if cut > 0 {
                    *graph_changed = true;
                }
            }
            canvas.knife_start = None;
            canvas.knife_current = None;
            ui.ctx().request_repaint();
        }
    }

    // Sync egui-snarl's built-in Shift+Left-Drag selection if active
    let snarl_sel = SnarlWidget::new()
        .id_salt(id_salt)
        .style(style.clone())
        .get_selected_nodes(ui);
    if snarl_sel != canvas.last_snarl_selection {
        canvas.last_snarl_selection = snarl_sel.clone();
        if !snarl_sel.is_empty() {
            selected_set.clear();
            for &id in &snarl_sel {
                if snarl.get_node(id).is_some() {
                    selected_set.insert(id);
                }
            }
            if selected.map(|s| !selected_set.contains(&s)).unwrap_or(true) {
                *selected = snarl_sel.first().copied();
            }
        }
    }

    if let (Some(start), Some(curr)) = (canvas.marquee_start, canvas.marquee_current) {
        let box_rect = Rect::from_two_pos(start, curr);
        if start.distance(curr) > 4.0 {
            ui.painter_at(canvas_rect).rect(
                box_rect,
                2.0,
                palette.accent_fill,
                Stroke::new(1.5, palette.accent),
                egui::StrokeKind::Inside,
            );
        }

        if !primary_down {
            if start.distance(curr) > 6.0 {
                if !shift_down {
                    selected_set.clear();
                    *selected = None;
                }
                for (&id, &rect) in &canvas.node_screen_rects {
                    if snarl.get_node(id).is_some() && box_rect.intersects(rect) {
                        selected_set.insert(id);
                        if selected.is_none() {
                            *selected = Some(id);
                        }
                    }
                }
                if selected.map(|s| !selected_set.contains(&s)).unwrap_or(true) {
                    *selected = selected_set.iter().copied().next();
                }
            } else if !shift_down && !canvas.dropped_wire_menu_shown && canvas_rect.contains(curr) {
                selected_set.clear();
                *selected = None;
            }
            canvas.marquee_start = None;
            canvas.marquee_current = None;
            canvas.marquee_locked_transform = None;
            ui.ctx().request_repaint();
        }
    }

    // Paint Minimap overlay
    if has_minimap && !canvas.node_screen_rects.is_empty() {
        let painter = ui.painter_at(canvas_rect);
        painter.rect(
            mm_rect,
            4.0,
            Color32::from_rgba_unmultiplied(
                palette.bg_chrome.r(),
                palette.bg_chrome.g(),
                palette.bg_chrome.b(),
                215,
            ),
            Stroke::new(1.0, palette.border_strong),
            egui::StrokeKind::Inside,
        );

        let mut min_pt = pos2(f32::INFINITY, f32::INFINITY);
        let mut max_pt = pos2(f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (id, _) in snarl.node_ids() {
            if let Some(info) = snarl.get_node_info(id) {
                min_pt.x = min_pt.x.min(info.pos.x);
                min_pt.y = min_pt.y.min(info.pos.y);
                max_pt.x = max_pt.x.max(info.pos.x + 170.0);
                max_pt.y = max_pt.y.max(info.pos.y + 95.0);
            }
        }
        if min_pt.x.is_finite() {
            let inner = mm_rect.shrink(6.0);
            let span_x = (max_pt.x - min_pt.x).max(200.0);
            let span_y = (max_pt.y - min_pt.y).max(120.0);
            let scale = (inner.width() / span_x).min(inner.height() / span_y);
            for (id, node) in snarl.node_ids() {
                if let Some(info) = snarl.get_node_info(id) {
                    let rx = inner.left() + (info.pos.x - min_pt.x) * scale;
                    let ry = inner.top() + (info.pos.y - min_pt.y) * scale;
                    let rw = (160.0 * scale).max(4.0);
                    let rh = (80.0 * scale).max(3.0);
                    let is_sel = selected_set.contains(&id) || *selected == Some(id);
                    let fill = if is_sel {
                        palette.accent
                    } else {
                        node.category().header_color()
                    };
                    painter.rect_filled(Rect::from_min_size(pos2(rx, ry), vec2(rw, rh)), 1.5, fill);
                }
            }
        }
    }
}

pub struct TerrainSnarlViewer<'a> {
    pub selected: &'a mut Option<NodeId>,
    pub selected_set: &'a mut HashSet<NodeId>,
    pub active_sheet: usize,
    pub inspected: &'a mut Option<(NodeId, usize)>,
    pub inspected_sheet: &'a mut usize,
    pub graph_changed: &'a mut bool,
    pub expand_requested: &'a mut Option<NodeId>,
    pub save_macro_requested: &'a mut Option<NodeId>,
    pub node_screen_rects: &'a mut HashMap<NodeId, Rect>,
    pub out_pin_screen_pos: &'a mut HashMap<OutPinId, Pos2>,
    pub in_pin_screen_pos: Option<&'a mut HashMap<InPinId, Pos2>>,
    pub dropped_wire_menu_shown: &'a mut bool,
    pub lock_transform: Option<TSTransform>,
    pub to_global: TSTransform,
    pub palette: StudioPalette,
    pub overlays: Option<GraphOverlayData<'a>>,
}

impl<'a> TerrainSnarlViewer<'a> {
    fn select_node(&mut self, node: NodeId, shift: bool) {
        if shift {
            if !self.selected_set.insert(node) {
                self.selected_set.remove(&node);
            }
            *self.selected = Some(node);
        } else {
            self.selected_set.clear();
            self.selected_set.insert(node);
            *self.selected = Some(node);
        }
    }

    fn flags_for(&self, node: NodeId) -> NodeFlags {
        let key = GraphDoc::node_flag_key(self.active_sheet, node);
        self.overlays
            .as_ref()
            .and_then(|ov| ov.node_flags.get(&key).cloned())
            .unwrap_or_default()
    }

    fn node_diag_severity(&self, node: NodeId) -> Option<DiagnosticSeverity> {
        let ov = self.overlays.as_ref()?;
        let mut worst: Option<DiagnosticSeverity> = None;
        for d in ov.diagnostics {
            if d.sheet == self.active_sheet && d.node == node {
                match d.severity {
                    DiagnosticSeverity::Error => return Some(DiagnosticSeverity::Error),
                    DiagnosticSeverity::Warning => worst = Some(DiagnosticSeverity::Warning),
                }
            }
        }
        worst
    }
}

impl<'a> SnarlViewer<TerrainNode> for TerrainSnarlViewer<'a> {
    fn title(&mut self, node: &TerrainNode) -> String {
        node.display_title()
    }

    fn header_frame(
        &mut self,
        default: egui::Frame,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        snarl: &Snarl<TerrainNode>,
    ) -> egui::Frame {
        let flags = self.flags_for(node);
        let color = if let Some([r, g, b]) = flags.custom_color {
            Color32::from_rgb(r, g, b)
        } else {
            snarl
                .get_node(node)
                .map(|n| n.category().header_color())
                .unwrap_or(self.palette.border_strong)
        };
        let fill = if flags.bypassed {
            color.gamma_multiply(0.55)
        } else {
            color
        };
        default.fill(fill)
    }

    fn node_frame(
        &mut self,
        default: egui::Frame,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        _snarl: &Snarl<TerrainNode>,
    ) -> egui::Frame {
        match self.node_diag_severity(node) {
            Some(DiagnosticSeverity::Error) => {
                return default.stroke(Stroke::new(2.5, Color32::from_rgb(239, 68, 68)));
            }
            Some(DiagnosticSeverity::Warning) => {
                return default.stroke(Stroke::new(2.0, Color32::from_rgb(245, 158, 11)));
            }
            None => {}
        }

        if *self.selected == Some(node) {
            default.stroke(Stroke::new(2.0, self.palette.accent))
        } else if self.selected_set.contains(&node) {
            default.stroke(Stroke::new(1.5, self.palette.border_strong))
        } else {
            default
        }
    }

    fn show_header(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut Ui,
        snarl: &mut Snarl<TerrainNode>,
    ) {
        let title = snarl
            .get_node(node)
            .map(|n| n.display_title())
            .unwrap_or_else(|| "Node".to_string());
        let is_inspected = *self.inspected_sheet == self.active_sheet
            && self.inspected.map(|(id, _)| id == node).unwrap_or(false);
        let shift = ui.input(|i| i.modifiers.shift);
        let flags = self.flags_for(node);
        let is_compare = self
            .overlays
            .as_ref()
            .and_then(|ov| *ov.compare_node)
            .map(|(s, id, _)| s == self.active_sheet && id == node)
            .unwrap_or(false);
        let cook_ms = self
            .overlays
            .as_ref()
            .and_then(|ov| ov.cook_ms.get(&(self.active_sheet, node)).copied());
        let diag_msgs: Vec<(DiagnosticSeverity, String)> = self
            .overlays
            .as_ref()
            .map(|ov| {
                ov.diagnostics
                    .iter()
                    .filter(|d| d.sheet == self.active_sheet && d.node == node)
                    .map(|d| (d.severity, format!("[{}] {}", d.code, d.message)))
                    .collect()
            })
            .unwrap_or_default();

        ui.horizontal(|ui| {
            let label_resp = ui.add(
                egui::Label::new(
                    egui::RichText::new(title)
                        .strong()
                        .color(Color32::WHITE),
                )
                .sense(egui::Sense::click()),
            );
            if label_resp.clicked() {
                self.select_node(node, shift);
            }

            if !diag_msgs.is_empty() {
                let is_err = diag_msgs
                    .iter()
                    .any(|(s, _)| *s == DiagnosticSeverity::Error);
                let col = if is_err {
                    Color32::from_rgb(254, 202, 202)
                } else {
                    Color32::from_rgb(254, 240, 138)
                };
                let tip = diag_msgs
                    .iter()
                    .map(|(_, m)| m.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                ui.label(egui::RichText::new("[!]").strong().size(11.0).color(col))
                    .on_hover_text(tip);
            }

            if flags.bypassed {
                ui.label(
                    egui::RichText::new("[M]")
                        .size(10.5)
                        .color(Color32::from_rgb(254, 215, 170)),
                )
                .on_hover_text("Bypassed / Muted (M)");
            }
            if flags.frozen {
                ui.label(
                    egui::RichText::new("[F]")
                        .size(10.5)
                        .color(Color32::from_rgb(165, 243, 252)),
                )
                .on_hover_text("Frozen / Cache-Locked (L)");
            }
            if is_compare {
                ui.label(
                    egui::RichText::new("[A]")
                        .size(10.5)
                        .color(Color32::from_rgb(253, 224, 71)),
                )
                .on_hover_text("Compare A reference (C)");
            }
            if flags.mark_export {
                ui.label(
                    egui::RichText::new("[E]")
                        .size(10.5)
                        .color(Color32::from_rgb(167, 243, 208)),
                )
                .on_hover_text("Marked for Export (E)");
            }

            if let Some(ms) = cook_ms {
                if ms >= 0.05 {
                    ui.label(
                        egui::RichText::new(format!("{ms:.1}ms"))
                            .size(10.0)
                            .color(Color32::from_rgba_unmultiplied(255, 255, 255, 185)),
                    );
                }
            }

            let eye_text = if is_inspected { "[Eye*]" } else { "[Eye]" };
            let eye_btn = egui::Button::new(
                egui::RichText::new(eye_text)
                    .size(11.0)
                    .color(if is_inspected {
                        Color32::from_rgb(254, 240, 138)
                    } else {
                        Color32::from_rgba_unmultiplied(255, 255, 255, 210)
                    }),
            )
            .frame(false);
            if ui
                .add(eye_btn)
                .on_hover_text("Display / Pin 3D Viewport to this node (D)")
                .clicked()
            {
                self.select_node(node, false);
                *self.inspected_sheet = self.active_sheet;
                *self.inspected = Some((node, 0));
            }
        });
    }

    fn has_footer(&mut self, node: &TerrainNode) -> bool {
        let _ = node;
        self.overlays
            .as_ref()
            .map(|ov| ov.show_thumbnails && !ov.thumbnails.is_empty())
            .unwrap_or(false)
    }

    fn show_footer(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut Ui,
        _snarl: &mut Snarl<TerrainNode>,
    ) {
        if let Some(tex) = self
            .overlays
            .as_ref()
            .filter(|ov| ov.show_thumbnails)
            .and_then(|ov| ov.thumbnails.get(&(self.active_sheet, node)).copied())
        {
            ui.vertical_centered(|ui| {
                ui.image((tex, vec2(48.0, 48.0)));
            });
        }
    }

    fn inputs(&mut self, node: &TerrainNode) -> usize {
        node.input_specs().len()
    }

    fn show_input(
        &mut self,
        pin: &InPin,
        ui: &mut Ui,
        snarl: &mut Snarl<TerrainNode>,
    ) -> impl SnarlPin + 'static {
        let spec = snarl
            .get_node(pin.id.node)
            .and_then(|n| n.input_specs().get(pin.id.input).cloned());

        let (label, color) = if let Some(s) = spec {
            let text = if s.optional {
                format!("{} (opt)", s.name)
            } else {
                s.name
            };
            (text, s.socket.color())
        } else {
            ("In".to_string(), Color32::GRAY)
        };

        let shift = ui.input(|i| i.modifiers.shift);
        let resp = ui.add(egui::Label::new(label).sense(egui::Sense::click()));
        if resp.clicked() {
            self.select_node(pin.id.node, shift);
        }
        let local_pin = Pos2::new(ui.max_rect().left() + 3.5, resp.rect.center().y);
        if let Some(map) = self.in_pin_screen_pos.as_deref_mut() {
            map.insert(pin.id, self.to_global * local_pin);
        }
        PinInfo::circle().with_fill(color)
    }

    fn outputs(&mut self, node: &TerrainNode) -> usize {
        node.output_specs().len()
    }

    fn show_output(
        &mut self,
        pin: &OutPin,
        ui: &mut Ui,
        snarl: &mut Snarl<TerrainNode>,
    ) -> impl SnarlPin + 'static {
        let spec = snarl
            .get_node(pin.id.node)
            .and_then(|n| n.output_specs().get(pin.id.output).cloned());

        let is_inspected_pin = *self.inspected_sheet == self.active_sheet
            && *self.inspected == Some((pin.id.node, pin.id.output));

        let (label, color) = if let Some(s) = spec {
            (s.name, s.socket.color())
        } else {
            ("Out".to_string(), Color32::GRAY)
        };

        let text = if is_inspected_pin {
            egui::RichText::new(format!("{label} *")).strong()
        } else {
            egui::RichText::new(label)
        };

        let label_resp = ui
            .add(egui::Label::new(text).sense(egui::Sense::click()))
            .on_hover_text("Click to inspect this output pin in 3D");
        if label_resp.clicked() {
            self.select_node(pin.id.node, false);
            *self.inspected_sheet = self.active_sheet;
            *self.inspected = Some((pin.id.node, pin.id.output));
        }

        let local_pin = Pos2::new(
            ui.max_rect().right() - 3.5,
            label_resp.rect.center().y,
        );
        self.out_pin_screen_pos
            .insert(pin.id, self.to_global * local_pin);

        PinInfo::circle().with_fill(color)
    }

    fn current_transform(&mut self, to_global: &mut TSTransform, _snarl: &mut Snarl<TerrainNode>) {
        if let Some(locked) = self.lock_transform {
            *to_global = locked;
        }
        self.to_global = *to_global;
    }

    fn final_node_rect(
        &mut self,
        node: NodeId,
        rect: Rect,
        ui: &mut Ui,
        _snarl: &mut Snarl<TerrainNode>,
    ) {
        self.node_screen_rects
            .insert(node, self.to_global.mul_rect(rect));
        let pressed_or_clicked =
            ui.input(|i| i.pointer.primary_pressed() || i.pointer.primary_clicked());
        if pressed_or_clicked {
            let over_rect = ui.rect_contains_pointer(rect)
                || ui
                    .input(|i| i.pointer.interact_pos())
                    .map(|p| rect.contains(self.to_global.inverse() * p))
                    .unwrap_or(false);
            if over_rect {
                let shift = ui.input(|i| i.modifiers.shift);
                self.select_node(node, shift);
                ui.ctx().request_repaint();
            }
        }
    }

    fn connect(&mut self, from: &OutPin, to: &InPin, snarl: &mut Snarl<TerrainNode>) {
        if can_connect(snarl, from.id, to.id) {
            snarl.drop_inputs(to.id);
            snarl.connect(from.id, to.id);
            *self.graph_changed = true;
        }
    }

    fn disconnect(&mut self, from: &OutPin, to: &InPin, snarl: &mut Snarl<TerrainNode>) {
        snarl.disconnect(from.id, to.id);
        *self.graph_changed = true;
    }

    fn drop_outputs(&mut self, pin: &OutPin, snarl: &mut Snarl<TerrainNode>) {
        snarl.drop_outputs(pin.id);
        *self.graph_changed = true;
    }

    fn drop_inputs(&mut self, pin: &InPin, snarl: &mut Snarl<TerrainNode>) {
        snarl.drop_inputs(pin.id);
        *self.graph_changed = true;
    }

    fn has_graph_menu(&mut self, _pos: Pos2, _snarl: &mut Snarl<TerrainNode>) -> bool {
        true
    }

    fn show_graph_menu(&mut self, pos: Pos2, ui: &mut Ui, snarl: &mut Snarl<TerrainNode>) {
        ui.label(egui::RichText::new("Add Node").strong());
        ui.separator();
        for cat in [
            NodeCategory::Primitive,
            NodeCategory::Modifier,
            NodeCategory::Erosion,
            NodeCategory::Mask,
            NodeCategory::Color,
            NodeCategory::Workflow,
            NodeCategory::Output,
        ] {
            ui.menu_button(cat.label(), |ui| {
                for entry in TerrainNode::catalog()
                    .iter()
                    .filter(|e| e.category == cat)
                {
                    let label = format!("{}  [{}]", entry.name, entry.shortcode);
                    if ui.button(label).clicked() {
                        let id = snarl.insert_node(pos, (entry.make)());
                        self.select_node(id, false);
                        *self.graph_changed = true;
                        ui.close();
                    }
                }
            });
        }
    }

    fn has_dropped_wire_menu(&mut self, _src_pins: AnyPins, _snarl: &mut Snarl<TerrainNode>) -> bool {
        true
    }

    fn show_dropped_wire_menu(
        &mut self,
        pos: Pos2,
        ui: &mut Ui,
        src_pins: AnyPins,
        snarl: &mut Snarl<TerrainNode>,
    ) {
        *self.dropped_wire_menu_shown = true;
        let (from_out, src_socket) = match src_pins {
            AnyPins::Out(pins) => {
                let sock = pins.first().and_then(|p| {
                    snarl
                        .get_node(p.node)
                        .and_then(|n| n.output_specs().get(p.output).map(|s| s.socket))
                });
                (true, sock)
            }
            AnyPins::In(pins) => {
                let sock = pins.first().and_then(|p| {
                    snarl
                        .get_node(p.node)
                        .and_then(|n| n.input_specs().get(p.input).map(|s| s.socket))
                });
                (false, sock)
            }
        };

        ui.label(egui::RichText::new("Add Connected Node").strong());

        let search_id = ui.scope_id().with("dropped_wire_search");
        let mut query = ui.data_mut(|d| d.get_temp::<String>(search_id).unwrap_or_default());
        let te = ui.add(
            egui::TextEdit::singleline(&mut query)
                .hint_text("Search node or shortcode...")
                .desired_width(220.0),
        );
        if !te.has_focus() && query.is_empty() {
            te.request_focus();
        }
        let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter));
        ui.data_mut(|d| d.insert_temp(search_id, query.clone()));

        let q = query.trim().to_lowercase();
        let mut chosen: Option<fn() -> TerrainNode> = None;
        let mut first_match: Option<fn() -> TerrainNode> = None;

        ui.separator();
        egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
            for entry in TerrainNode::catalog() {
                let proto = (entry.make)();
                let compatible = match src_socket {
                    Some(sock) => {
                        if from_out {
                            proto.input_specs().iter().any(|s| sock.is_compatible_with(s.socket))
                        } else {
                            proto.output_specs().iter().any(|s| s.socket.is_compatible_with(sock))
                        }
                    }
                    None => true,
                };
                if !compatible {
                    continue;
                }
                if !q.is_empty()
                    && !entry.name.to_lowercase().contains(&q)
                    && entry.shortcode != q
                    && !entry.category.label().to_lowercase().contains(&q)
                {
                    continue;
                }
                if first_match.is_none() {
                    first_match = Some(entry.make);
                }
                let label = format!("{}  [{}]  —  {}", entry.name, entry.shortcode, entry.category.label());
                if ui.button(label).clicked() {
                    chosen = Some(entry.make);
                }
            }
        });

        if chosen.is_none() && enter_pressed {
            chosen = first_match;
        }

        if let Some(make_fn) = chosen {
            let new_node = make_fn();
            let new_id = snarl.insert_node(pos, new_node);

            match src_pins {
                AnyPins::Out(out_pins) => {
                    for &out_pin in out_pins {
                        if let Some(out_sock) = snarl
                            .get_node(out_pin.node)
                            .and_then(|n| n.output_specs().get(out_pin.output).map(|s| s.socket))
                        {
                            let in_idx = snarl.get_node(new_id).and_then(|n| {
                                n.input_specs()
                                    .iter()
                                    .position(|s| out_sock.is_compatible_with(s.socket))
                            });
                            if let Some(idx) = in_idx {
                                let target = InPinId {
                                    node: new_id,
                                    input: idx,
                                };
                                if can_connect(snarl, out_pin, target) {
                                    snarl.connect(out_pin, target);
                                }
                            }
                        }
                    }
                }
                AnyPins::In(in_pins) => {
                    for &in_pin in in_pins {
                        if let Some(in_sock) = snarl
                            .get_node(in_pin.node)
                            .and_then(|n| n.input_specs().get(in_pin.input).map(|s| s.socket))
                        {
                            let out_idx = snarl.get_node(new_id).and_then(|n| {
                                n.output_specs()
                                    .iter()
                                    .position(|s| s.socket.is_compatible_with(in_sock))
                            });
                            if let Some(idx) = out_idx {
                                let source = OutPinId {
                                    node: new_id,
                                    output: idx,
                                };
                                if can_connect(snarl, source, in_pin) {
                                    snarl.drop_inputs(in_pin);
                                    snarl.connect(source, in_pin);
                                }
                            }
                        }
                    }
                }
            }

            self.select_node(new_id, false);
            *self.graph_changed = true;
            ui.data_mut(|d| d.remove::<String>(search_id));
            ui.ctx().request_repaint();
            ui.close();
        }
    }

    fn has_node_menu(&mut self, _node: &TerrainNode) -> bool {
        true
    }

    fn show_node_menu(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut Ui,
        snarl: &mut Snarl<TerrainNode>,
    ) {
        if ui.button("Display / Inspect in 3D (D)").clicked() {
            self.select_node(node, false);
            *self.inspected_sheet = self.active_sheet;
            *self.inspected = Some((node, 0));
            ui.close();
        }
        let sheet = self.active_sheet;
        let key = GraphDoc::node_flag_key(sheet, node);
        if let Some(ov) = self.overlays.as_mut() {
            let mut flags = ov.node_flags.get(&key).cloned().unwrap_or_default();
            if ui
                .checkbox(&mut flags.bypassed, "Bypass / Mute (M)")
                .changed()
            {
                ov.node_flags.insert(key.clone(), flags.clone());
                *self.graph_changed = true;
                ui.close();
            }
            if ui
                .checkbox(&mut flags.frozen, "Freeze / Cache-Lock (L)")
                .changed()
            {
                ov.node_flags.insert(key.clone(), flags.clone());
                *self.graph_changed = true;
                ui.close();
            }
            if ui
                .checkbox(&mut flags.mark_export, "Mark for Export (E)")
                .changed()
            {
                ov.node_flags.insert(key.clone(), flags.clone());
                *self.graph_changed = true;
                ui.close();
            }
            let is_cmp = ov
                .compare_node
                .map(|(s, id, _)| s == sheet && id == node)
                .unwrap_or(false);
            if ui
                .button(if is_cmp {
                    "Clear Compare A (C)"
                } else {
                    "Set Compare A (C)"
                })
                .clicked()
            {
                *ov.compare_node = if is_cmp {
                    None
                } else {
                    Some((sheet, node, 0))
                };
                *self.graph_changed = true;
                ui.close();
            }
            ui.menu_button("Color Tag", |ui| {
                let tags: [(&str, Option<[u8; 3]>); 7] = [
                    ("Default", None),
                    ("Slate", Some([71, 85, 105])),
                    ("Red", Some([185, 28, 28])),
                    ("Amber", Some([180, 83, 9])),
                    ("Emerald", Some([4, 120, 87])),
                    ("Cyan", Some([14, 116, 144])),
                    ("Violet", Some([109, 40, 217])),
                ];
                for (name, col) in tags {
                    if ui.button(name).clicked() {
                        flags.custom_color = col;
                        ov.node_flags.insert(key.clone(), flags.clone());
                        *self.graph_changed = true;
                        ui.close();
                    }
                }
            });
        }
        if matches!(snarl.get_node(node), Some(TerrainNode::Group { .. })) {
            if ui.button("Expand Group").clicked() {
                *self.expand_requested = Some(node);
                ui.close();
            }
            if ui.button("Save Macro (.tmacro.json)").clicked() {
                *self.save_macro_requested = Some(node);
                ui.close();
            }
        }
        if ui.button("Delete Node").clicked() {
            if *self.selected == Some(node) {
                *self.selected = None;
            }
            self.selected_set.remove(&node);
            if *self.inspected_sheet == self.active_sheet
                && self.inspected.map(|(id, _)| id == node).unwrap_or(false)
            {
                *self.inspected = None;
            }
            snarl.remove_node(node);
            *self.graph_changed = true;
            ui.close();
        }
    }
}
