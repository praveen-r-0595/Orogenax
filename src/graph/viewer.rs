use std::collections::{BTreeMap, HashMap, HashSet};

use eframe::egui::emath::TSTransform;
use eframe::egui::{self, pos2, vec2, Color32, Pos2, Rect, Stroke, Style, Ui, Vec2};
use egui_snarl::ui::{
    AnyPins, BackgroundPattern, NodeLayout, PinWireInfo, SnarlPin, SnarlStyle, SnarlViewer,
    SnarlWidget, WireStyle,
};
use egui_snarl::{InPin, InPinId, NodeId, OutPin, OutPinId, Snarl};

use super::diagnostics::{DiagnosticSeverity, NodeDiagnostic};
use super::node::{NodeCategory, TerrainNode};
use super::ops::{
    align_nodes, dissolve_reroute_node, distribute_nodes, estimate_node_size,
    hit_test_wire_screen, insert_reroute_on_wire, knife_cut_wires, optimize_and_arrange_snarl,
    snap_nodes_to_grid, try_auto_splice_node, AlignAxis, DistributeAxis,
};
use super::{can_connect, propagate_reroute_socket, GraphBackdrop, GraphDoc, NodeFlags};
use crate::ui::icons::{self, Icon};
use crate::ui::theme::{self, StudioPalette};

#[derive(Clone, Copy)]
enum PinKindId {
    In(InPinId),
    Out(OutPinId),
}

#[derive(Clone, Default)]
struct PinScreenCache {
    inputs: HashMap<InPinId, Pos2>,
    outputs: HashMap<OutPinId, Pos2>,
}

pub struct StudioPin {
    pin: PinKindId,
    color: Color32,
    optional: bool,
    connected: bool,
    inspected: bool,
    is_reroute: bool,
    bg_color: Color32,
    canvas_bg: Color32,
    scale: f32,
    to_global: TSTransform,
}

impl StudioPin {
    pub const PIN_HIT_SIZE: f32 = 26.0;
}

impl SnarlPin for StudioPin {
    fn pin_rect(&self, x: f32, y0: f32, y1: f32, _size: f32) -> Rect {
        let y = f32::midpoint(y0, y1);
        if self.is_reroute {
            Rect::from_center_size(pos2(x, y), vec2(9.0 * self.scale, 16.0 * self.scale))
        } else {
            let hit = Self::PIN_HIT_SIZE * self.scale;
            Rect::from_center_size(pos2(x, y), vec2(hit, hit))
        }
    }

    fn draw(
        self,
        snarl_style: &SnarlStyle,
        _style: &egui::Style,
        rect: Rect,
        painter: &egui::Painter,
    ) -> PinWireInfo {
        let center = rect.center();
        let screen_center = self.to_global * center;
        let data_id = egui::Id::unique("orogenax-pin-screen-cache");
        painter.ctx().data_mut(|d| {
            let cache = d.get_temp_mut_or_default::<PinScreenCache>(data_id);
            match self.pin {
                PinKindId::In(id) => {
                    cache.inputs.insert(id, screen_center);
                }
                PinKindId::Out(id) => {
                    cache.outputs.insert(id, screen_center);
                }
            }
        });

        let s = self.scale;
        if self.is_reroute {
            let hovered = rect.width() > 9.0 * s * 1.05;
            if hovered {
                painter.circle_filled(center, 6.2 * s, self.color.gamma_multiply(0.24));
                painter.circle_filled(center, 3.0 * s, self.color);
            }
            return PinWireInfo {
                color: self.color,
                style: snarl_style.wire_style.unwrap_or(WireStyle::Bezier5),
            };
        }

        let hovered = rect.width() > Self::PIN_HIT_SIZE * s * 1.05;
        let dot_r = (if hovered { 5.4 } else { 4.3 }) * s;

        if hovered {
            painter.circle_filled(center, 9.2 * s, self.color.gamma_multiply(0.24));
            painter.circle_stroke(
                center,
                9.2 * s,
                Stroke::new(1.0 * s, self.color.gamma_multiply(0.72)),
            );
        }

        // Opaque canvas cutout disc so node borders / selection strokes break cleanly around edge pins
        painter.circle_filled(center, dot_r + 1.8 * s, self.canvas_bg);

        if self.optional && !self.connected {
            painter.circle_filled(center, dot_r, self.bg_color);
            painter.circle_stroke(center, dot_r, Stroke::new(1.6 * s, self.color));
        } else {
            painter.circle_filled(center, dot_r, self.color);
            let ring_col = if self.inspected {
                Color32::WHITE
            } else {
                self.bg_color
            };
            let ring_w = (if self.inspected { 1.6 } else { 1.0 }) * s;
            painter.circle_stroke(center, dot_r, Stroke::new(ring_w, ring_col));
        }

        PinWireInfo {
            color: self.color,
            style: snarl_style.wire_style.unwrap_or(WireStyle::Bezier5),
        }
    }
}

pub struct GraphOverlayData<'a> {
    pub node_flags: &'a mut BTreeMap<String, NodeFlags>,
    pub compare_node: &'a mut Option<(usize, NodeId, usize)>,
    pub diagnostics: &'a [NodeDiagnostic],
    pub cook_ms: &'a HashMap<(usize, NodeId), f32>,
    pub thumbnails: &'a HashMap<(usize, NodeId), egui::TextureId>,
    pub backdrops: &'a mut Vec<GraphBackdrop>,
    pub show_thumbnails: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum SnapGuide {
    Vertical { x: f32, y0: f32, y1: f32 },
    Horizontal { y: f32, x0: f32, x1: f32 },
}

pub struct SnarlCanvasState {
    pub node_screen_rects: HashMap<NodeId, Rect>,
    pub out_pin_screen_pos: HashMap<OutPinId, Pos2>,
    pub in_pin_screen_pos: HashMap<InPinId, Pos2>,
    pub dropped_wire_menu_shown: bool,
    pub context_menu_screen_pos: Option<Pos2>,
    pub dropped_wire_screen_pos: Option<Pos2>,
    pub last_canvas_rect: Rect,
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
    pub snap_to_grid: bool,
    pub grid_step: f32,
    pub smart_guides: bool,
    pub layout_changed: bool,
    pub dragging_node: Option<NodeId>,
    pub drag_start_positions: HashMap<NodeId, Pos2>,
    pub drag_last_anchor_pos: Option<Pos2>,
    pub drag_raw_delta: Vec2,
    pub pending_solo_select: Option<NodeId>,
    pub active_guides: Vec<SnapGuide>,
    pub dragging_backdrop: Option<(usize, Pos2, [f32; 2], [f32; 2])>,
    pub lock_transform_frames: u8,
    pub pending_fit_all: bool,
    pub pending_optimize_arrange: bool,
    pub pending_dive_group: Option<NodeId>,
    pub pending_copy: bool,
    pub pending_cut: bool,
    pub pending_paste_pos: Option<Pos2>,
    pub pending_duplicate: bool,
}

impl Default for SnarlCanvasState {
    fn default() -> Self {
        Self {
            node_screen_rects: HashMap::new(),
            out_pin_screen_pos: HashMap::new(),
            in_pin_screen_pos: HashMap::new(),
            dropped_wire_menu_shown: false,
            context_menu_screen_pos: None,
            dropped_wire_screen_pos: None,
            last_canvas_rect: Rect::NOTHING,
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
            snap_to_grid: true,
            grid_step: 16.0,
            smart_guides: true,
            layout_changed: false,
            dragging_node: None,
            drag_start_positions: HashMap::new(),
            drag_last_anchor_pos: None,
            drag_raw_delta: Vec2::ZERO,
            pending_solo_select: None,
            active_guides: Vec::new(),
            dragging_backdrop: None,
            lock_transform_frames: 0,
            pending_fit_all: false,
            pending_optimize_arrange: false,
            pending_dive_group: None,
            pending_copy: false,
            pending_cut: false,
            pending_paste_pos: None,
            pending_duplicate: false,
        }
    }
}

impl SnarlCanvasState {
    pub fn is_dragging_nodes(&self) -> bool {
        self.dragging_node.is_some() || self.dragging_backdrop.is_some()
    }

    pub fn node_graph_sizes(&self) -> HashMap<NodeId, Vec2> {
        let scale = self.last_transform.scaling.max(0.1);
        self.node_screen_rects
            .iter()
            .map(|(&id, r)| (id, r.size() / scale))
            .collect()
    }

    pub fn visible_center_graph_pos(&self, stagger_idx: usize) -> Pos2 {
        let stagger = ((stagger_idx % 6) as f32) * 24.0;
        if self.last_canvas_rect.is_positive() {
            let screen_pt = self.last_canvas_rect.center()
                + vec2(-80.0 + stagger, -40.0 + stagger * 0.75);
            self.last_transform.inverse() * screen_pt
        } else {
            pos2(240.0 + stagger, 120.0 + stagger * 0.75)
        }
    }
}

pub fn compute_fit_all_transform(
    snarl: &Snarl<TerrainNode>,
    node_sizes: &HashMap<NodeId, Vec2>,
    canvas_rect: Rect,
    min_scale: f32,
    max_fit_scale: f32,
    padding: f32,
    show_thumbnails: bool,
) -> Option<TSTransform> {
    if !canvas_rect.is_positive() {
        return None;
    }
    let mut bb = Rect::NOTHING;
    for (id, node) in snarl.node_ids() {
        let Some(info) = snarl.get_node_info(id) else {
            continue;
        };
        let sz = node_sizes
            .get(&id)
            .copied()
            .filter(|s| s.x > 1.0 && s.y > 1.0)
            .unwrap_or_else(|| estimate_node_size(node, show_thumbnails));
        let r = Rect::from_min_size(info.pos, sz);
        bb = if bb.is_positive() { bb.union(r) } else { r };
    }
    if !bb.is_positive() {
        return None;
    }
    let avail = (canvas_rect.size() - Vec2::splat(padding * 2.0)).max(Vec2::splat(64.0));
    let scale = (avail.x / bb.width().max(1.0))
        .min(avail.y / bb.height().max(1.0))
        .clamp(min_scale.max(0.1), max_fit_scale.max(min_scale.max(0.1)));
    let translation = canvas_rect.center().to_vec2() - bb.center().to_vec2() * scale;
    Some(TSTransform::new(translation, scale))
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
    mut overlays: Option<GraphOverlayData<'_>>,
) {
    let prev_dropped_menu = canvas.dropped_wire_menu_shown;
    canvas.dropped_wire_menu_shown = false;
    canvas.layout_changed = false;
    canvas.active_guides.clear();
    let canvas_rect = ui.available_rect_before_wrap();
    canvas.last_canvas_rect = canvas_rect;

    let (
        primary_pressed,
        primary_down,
        primary_released,
        secondary_pressed,
        secondary_clicked,
        middle_down,
        alt_down,
        shift_down,
        press_pos,
        latest_pos,
    ) = ui.input(|i| {
        (
            i.pointer.primary_pressed(),
            i.pointer.primary_down(),
            i.pointer.primary_released(),
            i.pointer.secondary_pressed(),
            i.pointer.secondary_clicked(),
            i.pointer.middle_down(),
            i.modifiers.alt,
            i.modifiers.shift,
            i.pointer.press_origin().or_else(|| i.pointer.interact_pos()),
            i.pointer.latest_pos().or_else(|| i.pointer.interact_pos()),
        )
    });

    if secondary_pressed || secondary_clicked {
        if let Some(sp) = press_pos.or(latest_pos) {
            if canvas_rect.contains(sp) {
                canvas.context_menu_screen_pos = Some(sp);
            }
        }
    }
    if primary_released && !prev_dropped_menu {
        if let Some(sp) = latest_pos {
            if canvas_rect.contains(sp) {
                canvas.dropped_wire_screen_pos = Some(sp);
            }
        }
    }

    let palette = theme::palette_for_ui(ui);

    // Paint backdrops behind graph nodes & detect backdrop header / close hit
    let mut hovered_backdrop_close: Option<usize> = None;
    let mut hit_backdrop_header: Option<(usize, [f32; 2], [f32; 2])> = None;
    if let Some(ref ov) = overlays {
        let painter = ui.painter_at(canvas_rect);
        for (bd_idx, bd) in ov.backdrops.iter().enumerate() {
            if bd.sheet != active_sheet {
                continue;
            }
            let r_graph = Rect::from_min_max(pos2(bd.min[0], bd.min[1]), pos2(bd.max[0], bd.max[1]));
            let r_screen = canvas.last_transform.mul_rect(r_graph);
            let col = Color32::from_rgb(bd.color[0], bd.color[1], bd.color[2]);
            painter.rect(
                r_screen,
                6.0,
                Color32::from_rgba_unmultiplied(bd.color[0], bd.color[1], bd.color[2], 26),
                Stroke::new(1.2, col),
                egui::StrokeKind::Inside,
            );
            let header_r = Rect::from_min_max(
                r_screen.left_top(),
                pos2(r_screen.right(), (r_screen.top() + 24.0).min(r_screen.bottom())),
            );
            painter.rect_filled(
                header_r,
                egui::CornerRadius {
                    nw: 6,
                    ne: 6,
                    sw: 0,
                    se: 0,
                },
                Color32::from_rgba_unmultiplied(bd.color[0], bd.color[1], bd.color[2], 52),
            );
            painter.text(
                header_r.left_center() + vec2(8.0, 0.0),
                egui::Align2::LEFT_CENTER,
                &bd.title,
                egui::FontId::proportional(11.5),
                col,
            );
            let close_r = Rect::from_center_size(
                pos2(header_r.right() - 12.0, header_r.center().y),
                vec2(16.0, 16.0),
            );
            let close_hover = latest_pos.map(|p| close_r.contains(p)).unwrap_or(false);
            let (x_fam, x_ch) = icons::glyph(Icon::X);
            painter.text(
                close_r.center(),
                egui::Align2::CENTER_CENTER,
                x_ch,
                egui::FontId::new(11.0, egui::FontFamily::Name(x_fam.into())),
                if close_hover { Color32::WHITE } else { col },
            );
            if let Some(pos) = press_pos {
                if close_r.contains(pos) {
                    hovered_backdrop_close = Some(bd_idx);
                } else if header_r.contains(pos) {
                    hit_backdrop_header = Some((bd_idx, bd.min, bd.max));
                }
            }
        }
    }

    let mut backdrop_closed = false;
    if primary_pressed && !middle_down && !alt_down && !egui::Popup::is_any_open(ui.ctx()) {
        if let Some(rm_idx) = hovered_backdrop_close {
            if let Some(ref mut ov) = overlays {
                if rm_idx < ov.backdrops.len() {
                    ov.backdrops.remove(rm_idx);
                    canvas.layout_changed = true;
                    backdrop_closed = true;
                }
            }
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

    let mut wire_double_clicked = false;
    let primary_double_clicked =
        ui.input(|i| i.pointer.button_double_clicked(egui::PointerButton::Primary));
    if primary_double_clicked && !over_minimap && !egui::Popup::is_any_open(ui.ctx()) {
        if let Some(pos) = press_pos.or(latest_pos) {
            if let Some((nid, _)) = canvas
                .node_screen_rects
                .iter()
                .find(|(id, r)| {
                    r.expand(6.0).contains(pos)
                        && matches!(snarl.get_node(**id), Some(TerrainNode::Group { .. }))
                })
            {
                canvas.pending_dive_group = Some(*nid);
                wire_double_clicked = true;
            }
        }
    }
    if primary_double_clicked
        && !wire_double_clicked
        && !backdrop_closed
        && !middle_down
        && !alt_down
        && !over_minimap
        && !egui::Popup::is_any_open(ui.ctx())
    {
        if let Some(pos) = press_pos.or(latest_pos) {
            if canvas_rect.contains(pos) {
                let over_node = canvas
                    .node_screen_rects
                    .iter()
                    .any(|(_, r)| r.expand(6.0).contains(pos));
                let reroute_pin_r = 5.5 * canvas.last_transform.scaling.clamp(0.6, 1.5);
                let over_pin = canvas.out_pin_screen_pos.iter().any(|(id, p)| {
                    let r = if matches!(snarl.get_node(id.node), Some(TerrainNode::Reroute { .. })) {
                        reroute_pin_r
                    } else {
                        18.0
                    };
                    p.distance(pos) <= r
                }) || canvas.in_pin_screen_pos.iter().any(|(id, p)| {
                    let r = if matches!(snarl.get_node(id.node), Some(TerrainNode::Reroute { .. })) {
                        reroute_pin_r
                    } else {
                        18.0
                    };
                    p.distance(pos) <= r
                });
                if !over_node && !over_pin {
                    let wire_style = style.wire_style.unwrap_or(WireStyle::Bezier5);
                    let frame_size_screen =
                        style.wire_frame_size.unwrap_or(48.0) * canvas.last_transform.scaling;
                    let upscale = style.upscale_wire_frame.unwrap_or(true);
                    let downscale = style.downscale_wire_frame.unwrap_or(true);
                    if let Some((out_pin, in_pin)) = hit_test_wire_screen(
                        snarl,
                        &canvas.out_pin_screen_pos,
                        &canvas.in_pin_screen_pos,
                        pos,
                        wire_style,
                        frame_size_screen,
                        upscale,
                        downscale,
                        12.0,
                    ) {
                        let mut gp = canvas.last_transform.inverse() * pos;
                        if canvas.snap_to_grid && !alt_down {
                            let step = canvas.grid_step.max(1.0);
                            gp.x = (gp.x / step).round() * step;
                            gp.y = (gp.y / step).round() * step;
                        }
                        if let Some(rid) = insert_reroute_on_wire(snarl, out_pin, in_pin, gp) {
                            selected_set.clear();
                            selected_set.insert(rid);
                            *selected = Some(rid);
                            *graph_changed = true;
                            canvas.layout_changed = true;
                            canvas.marquee_start = None;
                            canvas.marquee_current = None;
                            canvas.dragging_node = None;
                            wire_double_clicked = true;
                            canvas.lock_transform_frames = 2;
                            ui.ctx().request_repaint();
                        }
                    }
                }
            }
        }
    }

    if !wire_double_clicked
        && !backdrop_closed
        && canvas.knife_start.is_none()
        && canvas.marquee_start.is_none()
        && canvas.dragging_backdrop.is_none()
        && primary_pressed
        && !middle_down
        && !alt_down
        && !over_minimap
        && !egui::Popup::is_any_open(ui.ctx())
    {
        if let Some(pos) = press_pos {
            let reroute_pin_r = 5.5 * canvas.last_transform.scaling.clamp(0.6, 1.5);
            let over_pin = canvas.out_pin_screen_pos.iter().any(|(id, p)| {
                let r = if matches!(snarl.get_node(id.node), Some(TerrainNode::Reroute { .. })) {
                    reroute_pin_r
                } else {
                    20.0
                };
                p.distance(pos) <= r
            }) || canvas.in_pin_screen_pos.iter().any(|(id, p)| {
                let r = if matches!(snarl.get_node(id.node), Some(TerrainNode::Reroute { .. })) {
                    reroute_pin_r
                } else {
                    20.0
                };
                p.distance(pos) <= r
            });
            if !over_pin {
                let over_node = canvas
                    .node_screen_rects
                    .iter()
                    .find(|(_, r)| r.expand(6.0).contains(pos))
                    .map(|(id, _)| *id);
                if let Some(nid) = over_node {
                    canvas.dragging_node = Some(nid);
                    canvas.drag_raw_delta = Vec2::ZERO;
                    canvas.drag_start_positions.clear();
                    if !shift_down {
                        if selected_set.contains(&nid) {
                            canvas.pending_solo_select = Some(nid);
                            *selected = Some(nid);
                            for &id in selected_set.iter() {
                                if let Some(info) = snarl.get_node_info(id) {
                                    canvas.drag_start_positions.insert(id, info.pos);
                                }
                            }
                        } else {
                            canvas.pending_solo_select = None;
                            selected_set.clear();
                            selected_set.insert(nid);
                            *selected = Some(nid);
                            if let Some(info) = snarl.get_node_info(nid) {
                                canvas.drag_start_positions.insert(nid, info.pos);
                            }
                        }
                    } else {
                        canvas.pending_solo_select = None;
                    }
                    canvas.drag_last_anchor_pos = canvas.drag_start_positions.get(&nid).copied();
                } else if let Some((bd_idx, bd_min, bd_max)) = hit_backdrop_header {
                    let g_press = canvas.last_transform.inverse() * pos;
                    let bd_rect = Rect::from_min_max(
                        pos2(bd_min[0], bd_min[1]),
                        pos2(bd_max[0], bd_max[1]),
                    )
                    .expand(12.0);
                    let sizes = canvas.node_graph_sizes();
                    canvas.drag_start_positions.clear();
                    for (id, _) in snarl.node_ids() {
                        if let Some(info) = snarl.get_node_info(id) {
                            let sz = sizes.get(&id).copied().unwrap_or(vec2(160.0, 80.0));
                            let center = info.pos + sz * 0.5;
                            if bd_rect.contains(info.pos) || bd_rect.contains(center) {
                                canvas.drag_start_positions.insert(id, info.pos);
                            }
                        }
                    }
                    canvas.dragging_backdrop = Some((bd_idx, g_press, bd_min, bd_max));
                    canvas.drag_raw_delta = Vec2::ZERO;
                } else if canvas_rect.contains(pos) {
                    canvas.marquee_start = Some(pos);
                    canvas.marquee_current = Some(pos);
                    canvas.marquee_locked_transform = Some(canvas.last_transform);
                }
            }
        }
    } else if canvas.marquee_start.is_some() && primary_down {
        if let Some(pos) = latest_pos {
            canvas.marquee_current = Some(pos);
        }
    }

    let crisp_scale = if style.crisp_magnified_text.unwrap_or(false) {
        style.max_scale.unwrap_or(theme::SNARL_CRISP_SCALE).max(1.0)
    } else {
        1.0
    };

    let lock_frames_active = canvas.lock_transform_frames > 0;
    if canvas.lock_transform_frames > 0 {
        canvas.lock_transform_frames -= 1;
    }
    let mut fit_tx: Option<TSTransform> = None;
    if canvas.pending_fit_all {
        canvas.pending_fit_all = false;
        let sizes = canvas.node_graph_sizes();
        let min_s = style.min_scale.unwrap_or(0.25);
        fit_tx = compute_fit_all_transform(
            snarl,
            &sizes,
            canvas_rect,
            min_s,
            1.05,
            48.0,
            canvas.show_thumbnails,
        );
        if let Some(tx) = fit_tx {
            canvas.last_transform = tx;
            ui.ctx().request_repaint();
        }
    }

    let lock_tx = if let Some(tx) = fit_tx {
        Some(tx)
    } else if lock_frames_active
        || wire_double_clicked
        || canvas.knife_start.is_some()
        || canvas.dragging_backdrop.is_some()
    {
        Some(canvas.last_transform)
    } else {
        canvas.marquee_locked_transform
    };

    if crisp_scale != 1.0 {
        let all_ids: Vec<NodeId> = snarl.node_ids().map(|(id, _)| id).collect();
        for id in all_ids {
            if let Some(info) = snarl.get_node_info_mut(id) {
                info.pos *= crisp_scale;
            }
        }
    }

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
        context_menu_screen_pos: canvas.context_menu_screen_pos,
        dropped_wire_screen_pos: canvas.dropped_wire_screen_pos,
        lock_transform: lock_tx
            .map(|t| TSTransform::new(t.translation, t.scaling / crisp_scale)),
        to_global: TSTransform::new(
            canvas.last_transform.translation,
            canvas.last_transform.scaling / crisp_scale,
        ),
        crisp_scale,
        dark_mode: ui.visuals().dark_mode,
        palette,
        overlays,
    };

    widget.show(snarl, &mut viewer, ui);
    if crisp_scale != 1.0 {
        let all_ids: Vec<NodeId> = snarl.node_ids().map(|(id, _)| id).collect();
        for id in all_ids {
            if let Some(info) = snarl.get_node_info_mut(id) {
                info.pos = pos2(info.pos.x / crisp_scale, info.pos.y / crisp_scale);
            }
        }
    }
    canvas.last_transform = TSTransform::new(
        viewer.to_global.translation,
        viewer.to_global.scaling * crisp_scale,
    );
    let mut overlays = viewer.overlays;
    canvas
        .node_screen_rects
        .retain(|id, _| snarl.get_node(*id).is_some());
    canvas
        .out_pin_screen_pos
        .retain(|pin, _| snarl.get_node(pin.node).is_some());
    canvas
        .in_pin_screen_pos
        .retain(|pin, _| snarl.get_node(pin.node).is_some());

    let ctx_layout_id = egui::Id::unique("orogenax-ctx-layout-changed");
    if ui.ctx().data(|d| d.get_temp::<bool>(ctx_layout_id).unwrap_or(false)) {
        ui.ctx().data_mut(|d| d.remove::<bool>(ctx_layout_id));
        canvas.layout_changed = true;
    }

    let ctx_opt_arrange_id = egui::Id::unique("orogenax-ctx-optimize-arrange");
    if ui.ctx().data(|d| d.get_temp::<bool>(ctx_opt_arrange_id).unwrap_or(false)) {
        ui.ctx().data_mut(|d| d.remove::<bool>(ctx_opt_arrange_id));
        let stats = optimize_and_arrange_snarl(snarl, &canvas.node_graph_sizes(), canvas.grid_step);
        if stats.nodes_arranged > 0 || stats.reroutes_cleaned > 0 {
            canvas.layout_changed = true;
        }
        if stats.reroutes_cleaned > 0 {
            *graph_changed = true;
            selected_set.retain(|id| snarl.get_node(*id).is_some());
            if selected.is_some_and(|id| snarl.get_node(id).is_none()) {
                *selected = None;
            }
        }
        canvas.pending_fit_all = true;
        ui.ctx().request_repaint();
    }

    let ctx_fit_all_id = egui::Id::unique("orogenax-ctx-fit-all");
    if ui.ctx().data(|d| d.get_temp::<bool>(ctx_fit_all_id).unwrap_or(false)) {
        ui.ctx().data_mut(|d| d.remove::<bool>(ctx_fit_all_id));
        canvas.pending_fit_all = true;
        ui.ctx().request_repaint();
    }

    let ctx_dive_id = egui::Id::unique("orogenax-ctx-dive-group");
    if let Some(gid) = ui.ctx().data(|d| d.get_temp::<NodeId>(ctx_dive_id)) {
        ui.ctx().data_mut(|d| d.remove::<NodeId>(ctx_dive_id));
        canvas.pending_dive_group = Some(gid);
        ui.ctx().request_repaint();
    }

    let ctx_copy_id = egui::Id::unique("orogenax-ctx-copy");
    if ui.ctx().data(|d| d.get_temp::<bool>(ctx_copy_id).unwrap_or(false)) {
        ui.ctx().data_mut(|d| d.remove::<bool>(ctx_copy_id));
        canvas.pending_copy = true;
    }
    let ctx_cut_id = egui::Id::unique("orogenax-ctx-cut");
    if ui.ctx().data(|d| d.get_temp::<bool>(ctx_cut_id).unwrap_or(false)) {
        ui.ctx().data_mut(|d| d.remove::<bool>(ctx_cut_id));
        canvas.pending_cut = true;
    }
    let ctx_paste_id = egui::Id::unique("orogenax-ctx-paste-pos");
    if let Some(pp) = ui.ctx().data(|d| d.get_temp::<Pos2>(ctx_paste_id)) {
        ui.ctx().data_mut(|d| d.remove::<Pos2>(ctx_paste_id));
        canvas.pending_paste_pos = Some(pp);
    }
    let ctx_dup_id = egui::Id::unique("orogenax-ctx-duplicate");
    if ui.ctx().data(|d| d.get_temp::<bool>(ctx_dup_id).unwrap_or(false)) {
        ui.ctx().data_mut(|d| d.remove::<bool>(ctx_dup_id));
        canvas.pending_duplicate = true;
    }

    // Active multi-node group drag, 16px grid snap & magnetic smart alignment guides
    if primary_down {
        if let Some(drag_id) = canvas.dragging_node {
            if !canvas.drag_start_positions.is_empty() {
                let start_anchor = canvas.drag_start_positions.get(&drag_id).copied();
                let curr_anchor = snarl.get_node_info(drag_id).map(|i| i.pos);
                let prev_anchor = canvas.drag_last_anchor_pos;
                if let (Some(sa), Some(ca), Some(pa)) = (start_anchor, curr_anchor, prev_anchor) {
                    canvas.drag_raw_delta += ca - pa;
                    let desired = sa + canvas.drag_raw_delta;

                    let mut target = desired;
                    if !alt_down && canvas.drag_raw_delta.length() > 1.5 {
                        let sizes = canvas.node_graph_sizes();
                        let a_sz = sizes.get(&drag_id).copied().unwrap_or(vec2(160.0, 80.0));
                        let mut matched_x: Option<(f32, f32, f32)> = None;
                        let mut matched_y: Option<(f32, f32, f32)> = None;

                        if canvas.smart_guides {
                            let thresh = 8.0f32;
                            let mut best_dx = thresh + 0.01;
                            let mut best_dy = thresh + 0.01;
                            let a_xs = [desired.x, desired.x + a_sz.x * 0.5, desired.x + a_sz.x];
                            let a_ys = [desired.y, desired.y + a_sz.y * 0.5, desired.y + a_sz.y];
                            let mut matched_pin_y: Option<(f32, f32, f32)> = None;

                            if matches!(snarl.get_node(drag_id), Some(TerrainNode::Reroute { .. })) {
                                let inv_tx = canvas.last_transform.inverse();
                                let a_cy = desired.y + a_sz.y * 0.5;
                                for (op, ip) in snarl.wires() {
                                    let peer_scr = if ip.node == drag_id {
                                        canvas.out_pin_screen_pos.get(&op).copied()
                                    } else if op.node == drag_id {
                                        canvas.in_pin_screen_pos.get(&ip).copied()
                                    } else {
                                        None
                                    };
                                    if let Some(p_scr) = peer_scr {
                                        let p_g = inv_tx * p_scr;
                                        let diff = p_g.y - a_cy;
                                        if diff.abs() < best_dy {
                                            best_dy = diff.abs();
                                            let x0 = desired.x.min(p_g.x) - 18.0;
                                            let x1 = (desired.x + a_sz.x).max(p_g.x) + 18.0;
                                            matched_y = None;
                                            matched_pin_y = Some((p_g.y, x0, x1));
                                            target.y = desired.y + diff;
                                        }
                                    }
                                }
                            }

                            for (other_id, _) in snarl.node_ids() {
                                if canvas.drag_start_positions.contains_key(&other_id) {
                                    continue;
                                }
                                let Some(o_pos) = snarl.get_node_info(other_id).map(|i| i.pos)
                                else {
                                    continue;
                                };
                                let o_sz = sizes.get(&other_id).copied().unwrap_or(vec2(160.0, 80.0));
                                let o_xs = [o_pos.x, o_pos.x + o_sz.x * 0.5, o_pos.x + o_sz.x];
                                let o_ys = [o_pos.y, o_pos.y + o_sz.y * 0.5, o_pos.y + o_sz.y];

                                for &ax in &a_xs {
                                    for &ox in &o_xs {
                                        let diff = ox - ax;
                                        if diff.abs() < best_dx {
                                            best_dx = diff.abs();
                                            let y0 = desired.y.min(o_pos.y) - 18.0;
                                            let y1 = (desired.y + a_sz.y).max(o_pos.y + o_sz.y) + 18.0;
                                            matched_x = Some((desired.x + diff, y0, y1));
                                            target.x = desired.x + diff;
                                        }
                                    }
                                }
                                for &ay in &a_ys {
                                    for &oy in &o_ys {
                                        let diff = oy - ay;
                                        if diff.abs() < best_dy {
                                            best_dy = diff.abs();
                                            let x0 = desired.x.min(o_pos.x) - 18.0;
                                            let x1 = (desired.x + a_sz.x).max(o_pos.x + o_sz.x) + 18.0;
                                            matched_pin_y = None;
                                            matched_y = Some((desired.y + diff, x0, x1));
                                            target.y = desired.y + diff;
                                        }
                                    }
                                }
                            }

                            if let Some((gx_anchor, y0, y1)) = matched_x {
                                let mut guide_x = gx_anchor;
                                let shift_x = gx_anchor - desired.x;
                                for &ax in &a_xs {
                                    let shifted = ax + shift_x;
                                    for (other_id, _) in snarl.node_ids() {
                                        if canvas.drag_start_positions.contains_key(&other_id) {
                                            continue;
                                        }
                                        if let Some(o_pos) = snarl.get_node_info(other_id).map(|i| i.pos) {
                                            let o_sz = sizes.get(&other_id).copied().unwrap_or(vec2(160.0, 80.0));
                                            for ox in [o_pos.x, o_pos.x + o_sz.x * 0.5, o_pos.x + o_sz.x] {
                                                if (shifted - ox).abs() < 0.1 {
                                                    guide_x = ox;
                                                }
                                            }
                                        }
                                    }
                                }
                                canvas.active_guides.push(SnapGuide::Vertical { x: guide_x, y0, y1 });
                            }
                            if let Some((guide_y, x0, x1)) = matched_pin_y {
                                canvas.active_guides.push(SnapGuide::Horizontal { y: guide_y, x0, x1 });
                            } else if let Some((gy_anchor, x0, x1)) = matched_y {
                                let mut guide_y = gy_anchor;
                                let shift_y = gy_anchor - desired.y;
                                for &ay in &a_ys {
                                    let shifted = ay + shift_y;
                                    for (other_id, _) in snarl.node_ids() {
                                        if canvas.drag_start_positions.contains_key(&other_id) {
                                            continue;
                                        }
                                        if let Some(o_pos) = snarl.get_node_info(other_id).map(|i| i.pos) {
                                            let o_sz = sizes.get(&other_id).copied().unwrap_or(vec2(160.0, 80.0));
                                            for oy in [o_pos.y, o_pos.y + o_sz.y * 0.5, o_pos.y + o_sz.y] {
                                                if (shifted - oy).abs() < 0.1 {
                                                    guide_y = oy;
                                                }
                                            }
                                        }
                                    }
                                }
                                canvas.active_guides.push(SnapGuide::Horizontal { y: guide_y, x0, x1 });
                            }
                        }

                        if canvas.snap_to_grid {
                            let step = canvas.grid_step.max(1.0);
                            if matched_x.is_none() {
                                target.x = (desired.x / step).round() * step;
                            }
                            if matched_y.is_none() && target.y == desired.y {
                                target.y = (desired.y / step).round() * step;
                            }
                        }
                    }

                    let final_delta = target - sa;
                    for (&id, &orig) in &canvas.drag_start_positions {
                        if let Some(info) = snarl.get_node_info_mut(id) {
                            info.pos = orig + final_delta;
                        }
                    }
                    canvas.drag_last_anchor_pos = Some(target);
                }
            }
        } else if let Some((bd_idx, g_press, orig_min, orig_max)) = canvas.dragging_backdrop {
            if let Some(curr) = latest_pos {
                let g_curr = canvas.last_transform.inverse() * curr;
                let mut delta = g_curr - g_press;
                canvas.drag_raw_delta = delta;
                if canvas.snap_to_grid && !alt_down && delta.length() > 1.5 {
                    let step = canvas.grid_step.max(1.0);
                    delta.x = (delta.x / step).round() * step;
                    delta.y = (delta.y / step).round() * step;
                }
                if let Some(ref mut ov) = overlays {
                    if let Some(bd) = ov.backdrops.get_mut(bd_idx) {
                        bd.min = [orig_min[0] + delta.x, orig_min[1] + delta.y];
                        bd.max = [orig_max[0] + delta.x, orig_max[1] + delta.y];
                    }
                }
                for (&id, &orig) in &canvas.drag_start_positions {
                    if let Some(info) = snarl.get_node_info_mut(id) {
                        info.pos = orig + delta;
                    }
                }
            }
        }

        if !canvas.active_guides.is_empty() {
            let painter = ui.painter_at(canvas_rect);
            let guide_stroke = Stroke::new(1.1, palette.accent.gamma_multiply(0.85));
            for guide in &canvas.active_guides {
                match *guide {
                    SnapGuide::Vertical { x, y0, y1 } => {
                        let p0 = canvas.last_transform * pos2(x, y0);
                        let p1 = canvas.last_transform * pos2(x, y1);
                        painter.line_segment([p0, p1], guide_stroke);
                    }
                    SnapGuide::Horizontal { y, x0, x1 } => {
                        let p0 = canvas.last_transform * pos2(x0, y);
                        let p1 = canvas.last_transform * pos2(x1, y);
                        painter.line_segment([p0, p1], guide_stroke);
                    }
                }
            }
        }
    }

    // Handle drop-node-onto-wire auto-splice & finalize drag / solo click on release
    if !primary_down {
        if let Some(drag_id) = canvas.dragging_node.take() {
            let moved = canvas.drag_raw_delta.length() > 2.5;
            let was_group = canvas.drag_start_positions.len() > 1;
            if moved {
                canvas.layout_changed = true;
                if !was_group {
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
            } else if canvas.pending_solo_select == Some(drag_id) && !shift_down {
                selected_set.clear();
                selected_set.insert(drag_id);
                *selected = Some(drag_id);
            }
            canvas.drag_start_positions.clear();
            canvas.drag_last_anchor_pos = None;
            canvas.drag_raw_delta = Vec2::ZERO;
            canvas.pending_solo_select = None;
        }
        if canvas.dragging_backdrop.take().is_some() {
            if canvas.drag_raw_delta.length() > 2.5 {
                canvas.layout_changed = true;
            }
            canvas.drag_start_positions.clear();
            canvas.drag_raw_delta = Vec2::ZERO;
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

fn blend_rgb(base: Color32, tint: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let r = (base.r() as f32 * (1.0 - t) + tint.r() as f32 * t).round() as u8;
    let g = (base.g() as f32 * (1.0 - t) + tint.g() as f32 * t).round() as u8;
    let b = (base.b() as f32 * (1.0 - t) + tint.b() as f32 * t).round() as u8;
    Color32::from_rgba_unmultiplied(r, g, b, base.a())
}

pub struct TerrainSnarlViewer<'a, 'ov> {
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
    pub context_menu_screen_pos: Option<Pos2>,
    pub dropped_wire_screen_pos: Option<Pos2>,
    pub lock_transform: Option<TSTransform>,
    pub to_global: TSTransform,
    pub crisp_scale: f32,
    pub dark_mode: bool,
    pub palette: StudioPalette,
    pub overlays: Option<GraphOverlayData<'ov>>,
}

impl<'a, 'ov> TerrainSnarlViewer<'a, 'ov> {
    fn is_reroute(snarl: &Snarl<TerrainNode>, node: NodeId) -> bool {
        matches!(snarl.get_node(node), Some(TerrainNode::Reroute { .. }))
    }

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

impl<'a, 'ov> SnarlViewer<TerrainNode> for TerrainSnarlViewer<'a, 'ov> {
    fn title(&mut self, node: &TerrainNode) -> String {
        node.display_title()
    }

    fn has_node_style(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        snarl: &Snarl<TerrainNode>,
    ) -> bool {
        Self::is_reroute(snarl, node)
    }

    fn apply_node_style(
        &mut self,
        style: &mut Style,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        snarl: &Snarl<TerrainNode>,
    ) {
        if Self::is_reroute(snarl, node) {
            style.spacing.item_spacing = Vec2::ZERO;
            style.spacing.interact_size = Vec2::ZERO;
        }
    }

    fn node_layout(
        &mut self,
        default: NodeLayout,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        snarl: &Snarl<TerrainNode>,
    ) -> NodeLayout {
        if Self::is_reroute(snarl, node) {
            NodeLayout::coil().with_min_pin_row_height(16.0 * self.crisp_scale.max(1.0))
        } else {
            default
        }
    }

    fn header_frame(
        &mut self,
        default: egui::Frame,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        snarl: &Snarl<TerrainNode>,
    ) -> egui::Frame {
        if Self::is_reroute(snarl, node) {
            return egui::Frame::NONE;
        }
        let flags = self.flags_for(node);
        let has_custom = flags.custom_color.is_some();
        let accent = if let Some([r, g, b]) = flags.custom_color {
            Color32::from_rgb(r, g, b)
        } else {
            snarl
                .get_node(node)
                .map(|n| n.category().header_color())
                .unwrap_or(self.palette.border_strong)
        };
        let mut t = match (has_custom, self.dark_mode) {
            (true, true) => 0.34,
            (true, false) => 0.22,
            (false, true) => 0.20,
            (false, false) => 0.14,
        };
        if flags.bypassed {
            t *= 0.45;
        }
        let fill = blend_rgb(self.palette.bg_elevated, accent, t);
        default.fill(fill)
    }

    fn node_frame(
        &mut self,
        default: egui::Frame,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        snarl: &Snarl<TerrainNode>,
    ) -> egui::Frame {
        if Self::is_reroute(snarl, node) {
            return egui::Frame::NONE;
        }
        let s = self.crisp_scale.max(1.0);
        match self.node_diag_severity(node) {
            Some(DiagnosticSeverity::Error) => {
                return default.stroke(Stroke::new(2.0 * s, Color32::from_rgb(239, 68, 68)));
            }
            Some(DiagnosticSeverity::Warning) => {
                return default.stroke(Stroke::new(1.8 * s, Color32::from_rgb(245, 158, 11)));
            }
            None => {}
        }

        if *self.selected == Some(node) {
            default.stroke(Stroke::new(1.75 * s, self.palette.accent))
        } else if self.selected_set.contains(&node) {
            default.stroke(Stroke::new(
                1.4 * s,
                self.palette.accent.gamma_multiply(0.82),
            ))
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
        if Self::is_reroute(snarl, node) {
            return;
        }
        let s = self.crisp_scale.max(1.0);
        let (title, cat_icon, cat_color, node_desc) = snarl
            .get_node(node)
            .map(|n| {
                let cat = n.category();
                (
                    n.display_title(),
                    icons::category_icon(cat),
                    cat.header_color(),
                    n.description(),
                )
            })
            .unwrap_or_else(|| {
                (
                    "Node".to_string(),
                    Icon::Box,
                    self.palette.border_strong,
                    "Terrain graph node.",
                )
            });
        let flags = self.flags_for(node);
        let accent_color = if let Some([r, g, b]) = flags.custom_color {
            Color32::from_rgb(r, g, b)
        } else {
            cat_color
        };
        let is_inspected = *self.inspected_sheet == self.active_sheet
            && self.inspected.map(|(id, _)| id == node).unwrap_or(false);
        let is_compare = self
            .overlays
            .as_ref()
            .and_then(|ov| *ov.compare_node)
            .map(|(sh, id, _)| sh == self.active_sheet && id == node)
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
            ui.spacing_mut().item_spacing.x = 5.0 * s;

            let (bar_rect, _) =
                ui.allocate_exact_size(vec2(3.0 * s, 13.0 * s), egui::Sense::hover());
            let bar_col = if flags.bypassed {
                accent_color.gamma_multiply(0.45)
            } else {
                accent_color
            };
            ui.painter().rect_filled(
                bar_rect,
                egui::CornerRadius::same((1.5 * s).round().max(1.0) as u8),
                bar_col,
            );

            let mut icon_col = blend_rgb(
                accent_color,
                self.palette.text_primary,
                if self.dark_mode { 0.35 } else { 0.0 },
            );
            if flags.bypassed {
                icon_col = icon_col.gamma_multiply(0.55);
            }
            ui.add(
                egui::Label::new(icons::rich(cat_icon, 12.5 * s, icon_col)).selectable(false),
            )
            .on_hover_text(node_desc);
            let title_col = if flags.bypassed {
                self.palette.text_muted
            } else {
                self.palette.text_primary
            };
            ui.add(
                egui::Label::new(
                    egui::RichText::new(title)
                        .font(icons::semibold_font_id(12.5 * s))
                        .color(title_col),
                )
                .selectable(false),
            )
            .on_hover_text(node_desc);

            if !diag_msgs.is_empty() {
                let is_err = diag_msgs
                    .iter()
                    .any(|(sev, _)| *sev == DiagnosticSeverity::Error);
                let (d_icon, col) = match (is_err, self.dark_mode) {
                    (true, true) => (Icon::AlertCircle, Color32::from_rgb(248, 113, 113)),
                    (true, false) => (Icon::AlertCircle, Color32::from_rgb(220, 38, 38)),
                    (false, true) => (Icon::AlertTriangle, Color32::from_rgb(251, 191, 36)),
                    (false, false) => (Icon::AlertTriangle, Color32::from_rgb(217, 119, 6)),
                };
                let tip = diag_msgs
                    .iter()
                    .map(|(_, m)| m.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                ui.add(egui::Label::new(icons::rich(d_icon, 11.5 * s, col)).selectable(false))
                    .on_hover_text(tip);
            }

            if flags.bypassed {
                let col = if self.dark_mode {
                    Color32::from_rgb(251, 146, 60)
                } else {
                    Color32::from_rgb(194, 65, 12)
                };
                ui.add(egui::Label::new(icons::rich(Icon::VolumeX, 11.5 * s, col)).selectable(false))
                    .on_hover_text("Bypassed / Muted (M)");
            }
            if flags.frozen {
                let col = if self.dark_mode {
                    Color32::from_rgb(103, 232, 249)
                } else {
                    Color32::from_rgb(14, 116, 144)
                };
                ui.add(egui::Label::new(icons::rich(Icon::Snowflake, 11.5 * s, col)).selectable(false))
                    .on_hover_text("Frozen / Cache-Locked (L)");
            }
            if is_compare {
                let col = if self.dark_mode {
                    Color32::from_rgb(250, 204, 21)
                } else {
                    Color32::from_rgb(161, 98, 7)
                };
                ui.add(egui::Label::new(icons::rich(Icon::Columns, 11.5 * s, col)).selectable(false))
                    .on_hover_text("Compare A reference (C)");
            }
            if flags.mark_export {
                let col = if self.dark_mode {
                    Color32::from_rgb(52, 211, 153)
                } else {
                    Color32::from_rgb(4, 120, 87)
                };
                ui.add(egui::Label::new(icons::rich(Icon::Download, 11.5 * s, col)).selectable(false))
                    .on_hover_text("Marked for Export (E)");
            }

            if let Some(ms) = cook_ms {
                if ms >= 1.0 {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!("{ms:.0}ms"))
                                .size(9.5 * s)
                                .color(self.palette.text_muted),
                        )
                        .selectable(false),
                    );
                }
            }

            let (eye_rect, eye_resp) =
                ui.allocate_exact_size(vec2(14.0 * s, 14.0 * s), egui::Sense::click());
            let eye_col = if is_inspected {
                if self.dark_mode {
                    Color32::from_rgb(245, 194, 66)
                } else {
                    Color32::from_rgb(180, 120, 10)
                }
            } else if eye_resp.hovered() {
                self.palette.text_primary
            } else {
                self.palette.text_muted.gamma_multiply(0.45)
            };
            let (_, eye_ch) = icons::glyph(Icon::Eye);
            ui.painter().text(
                eye_rect.center(),
                egui::Align2::CENTER_CENTER,
                eye_ch,
                icons::font_id(Icon::Eye, 12.0 * s),
                eye_col,
            );
            if eye_resp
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
        if matches!(node, TerrainNode::Reroute { .. }) {
            return false;
        }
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
        let s = self.crisp_scale.max(1.0);
        if let Some(tex) = self
            .overlays
            .as_ref()
            .filter(|ov| ov.show_thumbnails)
            .and_then(|ov| ov.thumbnails.get(&(self.active_sheet, node)).copied())
        {
            ui.vertical_centered(|ui| {
                let thumb_sz = vec2(52.0 * s, 52.0 * s);
                let resp = ui.image((tex, thumb_sz));
                ui.painter().rect_stroke(
                    resp.rect,
                    egui::CornerRadius::same((3.0 * s).round().max(1.0) as u8),
                    Stroke::new(1.0 * s, self.palette.border_subtle),
                    egui::StrokeKind::Inside,
                );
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
        let s = self.crisp_scale.max(1.0);
        let spec = snarl
            .get_node(pin.id.node)
            .and_then(|n| n.input_specs().get(pin.id.input).cloned());

        let (label, color, optional) = if let Some(sp) = spec {
            (sp.name, sp.socket.color(), sp.optional)
        } else {
            ("In".to_string(), Color32::GRAY, false)
        };

        if Self::is_reroute(snarl, pin.id.node) {
            let (rect, _) = ui.allocate_exact_size(vec2(7.0 * s, 16.0 * s), egui::Sense::hover());
            let local_pin = Pos2::new(ui.max_rect().left(), rect.center().y);
            if let Some(map) = self.in_pin_screen_pos.as_deref_mut() {
                map.insert(pin.id, self.to_global * local_pin);
            }
            return StudioPin {
                pin: PinKindId::In(pin.id),
                color,
                optional,
                connected: !pin.remotes.is_empty(),
                inspected: false,
                is_reroute: true,
                bg_color: self.palette.bg_surface,
                canvas_bg: self.palette.bg_canvas,
                scale: s,
                to_global: self.to_global,
            };
        }

        let text = if optional && pin.remotes.is_empty() {
            egui::RichText::new(label.clone())
                .size(11.5 * s)
                .color(self.palette.text_muted)
        } else {
            egui::RichText::new(label.clone())
                .size(11.5 * s)
                .color(self.palette.text_primary)
        };
        let mut resp = ui.add(egui::Label::new(text).selectable(false));
        if optional {
            resp = resp.on_hover_text(format!("{label} (optional)"));
        }
        let local_pin = Pos2::new(ui.max_rect().left() - 2.0 * s, resp.rect.center().y);
        if let Some(map) = self.in_pin_screen_pos.as_deref_mut() {
            map.insert(pin.id, self.to_global * local_pin);
        }
        StudioPin {
            pin: PinKindId::In(pin.id),
            color,
            optional,
            connected: !pin.remotes.is_empty(),
            inspected: false,
            is_reroute: false,
            bg_color: self.palette.bg_surface,
            canvas_bg: self.palette.bg_canvas,
            scale: s,
            to_global: self.to_global,
        }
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
        let s = self.crisp_scale.max(1.0);
        let spec = snarl
            .get_node(pin.id.node)
            .and_then(|n| n.output_specs().get(pin.id.output).cloned());

        let is_inspected_pin = *self.inspected_sheet == self.active_sheet
            && *self.inspected == Some((pin.id.node, pin.id.output));

        let (label, color) = if let Some(sp) = spec {
            (sp.name, sp.socket.color())
        } else {
            ("Out".to_string(), Color32::GRAY)
        };

        if Self::is_reroute(snarl, pin.id.node) {
            let (rect, _) = ui.allocate_exact_size(vec2(7.0 * s, 16.0 * s), egui::Sense::hover());
            let local_pin = Pos2::new(ui.max_rect().right(), rect.center().y);
            self.out_pin_screen_pos
                .insert(pin.id, self.to_global * local_pin);
            return StudioPin {
                pin: PinKindId::Out(pin.id),
                color,
                optional: false,
                connected: !pin.remotes.is_empty(),
                inspected: is_inspected_pin,
                is_reroute: true,
                bg_color: self.palette.bg_surface,
                canvas_bg: self.palette.bg_canvas,
                scale: s,
                to_global: self.to_global,
            };
        }

        let text = if is_inspected_pin {
            egui::RichText::new(label)
                .font(icons::semibold_font_id(11.5 * s))
                .color(self.palette.text_primary)
        } else {
            egui::RichText::new(label)
                .size(11.5 * s)
                .color(self.palette.text_primary)
        };

        let label_resp = ui
            .add(
                egui::Label::new(text)
                    .selectable(false)
                    .sense(egui::Sense::click()),
            )
            .on_hover_text("Click to inspect this output pin in 3D");
        if label_resp.clicked() {
            self.select_node(pin.id.node, false);
            *self.inspected_sheet = self.active_sheet;
            *self.inspected = Some((pin.id.node, pin.id.output));
        }

        let local_pin = Pos2::new(
            ui.max_rect().right() + 2.0 * s,
            label_resp.rect.center().y,
        );
        self.out_pin_screen_pos
            .insert(pin.id, self.to_global * local_pin);

        StudioPin {
            pin: PinKindId::Out(pin.id),
            color,
            optional: false,
            connected: !pin.remotes.is_empty(),
            inspected: is_inspected_pin,
            is_reroute: false,
            bg_color: self.palette.bg_surface,
            canvas_bg: self.palette.bg_canvas,
            scale: s,
            to_global: self.to_global,
        }
    }

    fn draw_background(
        &mut self,
        _background: Option<&BackgroundPattern>,
        viewport: &Rect,
        _snarl_style: &SnarlStyle,
        _style: &Style,
        painter: &egui::Painter,
        _snarl: &Snarl<TerrainNode>,
    ) {
        let s = self.crisp_scale.max(1.0);
        let view_scale = (self.to_global.scaling * s).max(0.05);
        let minor_step = 16.0 * s;
        let major_step = 80.0 * s;

        let line_alpha = if self.dark_mode { 0.85 } else { 0.75 };
        let line_stroke = Stroke::new(1.0 * s, self.palette.grid_line.gamma_multiply(line_alpha));
        let min_x = (viewport.min.x / major_step).floor() as i64;
        let max_x = (viewport.max.x / major_step).ceil() as i64;
        let min_y = (viewport.min.y / major_step).floor() as i64;
        let max_y = (viewport.max.y / major_step).ceil() as i64;
        if (max_x - min_x) <= 160 && (max_y - min_y) <= 160 {
            for ix in min_x..=max_x {
                let x = ix as f32 * major_step;
                painter.line_segment(
                    [pos2(x, viewport.min.y), pos2(x, viewport.max.y)],
                    line_stroke,
                );
            }
            for iy in min_y..=max_y {
                let y = iy as f32 * major_step;
                painter.line_segment(
                    [pos2(viewport.min.x, y), pos2(viewport.max.x, y)],
                    line_stroke,
                );
            }
        }

        let screen_minor = minor_step * self.to_global.scaling;
        if screen_minor >= 10.0 {
            let dmin_x = (viewport.min.x / minor_step).ceil() as i64;
            let dmax_x = (viewport.max.x / minor_step).floor() as i64;
            let dmin_y = (viewport.min.y / minor_step).ceil() as i64;
            let dmax_y = (viewport.max.y / minor_step).floor() as i64;
            let cols = (dmax_x - dmin_x + 1).max(0) as u64;
            let rows = (dmax_y - dmin_y + 1).max(0) as u64;
            if cols.saturating_mul(rows) <= 12_000 {
                let fade = ((screen_minor - 10.0) / 8.0).clamp(0.0, 1.0);
                let dot_col = self
                    .palette
                    .border_subtle
                    .gamma_multiply(fade * if self.dark_mode { 0.55 } else { 0.70 });
                let dot_r = (1.05 * s / view_scale.sqrt().clamp(0.75, 1.35)).max(0.75 * s);
                for ix in dmin_x..=dmax_x {
                    if ix.rem_euclid(5) == 0 {
                        continue;
                    }
                    let x = ix as f32 * minor_step;
                    for iy in dmin_y..=dmax_y {
                        if iy.rem_euclid(5) == 0 {
                            continue;
                        }
                        let y = iy as f32 * minor_step;
                        painter.circle_filled(pos2(x, y), dot_r, dot_col);
                    }
                }
            }
        }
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
        snarl: &mut Snarl<TerrainNode>,
    ) {
        self.node_screen_rects
            .insert(node, self.to_global.mul_rect(rect));
        let data_id = egui::Id::unique("orogenax-pin-screen-cache");
        let cached = ui.ctx().data_mut(|d| {
            d.get_temp::<PinScreenCache>(data_id)
        });
        if let Some(cache) = cached {
            for (&pin_id, &pos) in &cache.outputs {
                if pin_id.node == node {
                    self.out_pin_screen_pos.insert(pin_id, pos);
                }
            }
            if let Some(map) = self.in_pin_screen_pos.as_deref_mut() {
                for (&pin_id, &pos) in &cache.inputs {
                    if pin_id.node == node {
                        map.insert(pin_id, pos);
                    }
                }
            }
        }
        if let Some(TerrainNode::Reroute { socket }) = snarl.get_node(node) {
            let s = self.crisp_scale.max(1.0);
            let c = rect.center();
            let col = socket.color();
            let is_primary = *self.selected == Some(node);
            let is_sel = is_primary || self.selected_set.contains(&node);
            let p = ui.painter();
            p.line_segment(
                [rect.left_center(), rect.right_center()],
                Stroke::new(2.0 * s, col),
            );
            if is_sel {
                p.circle_stroke(
                    c,
                    7.6 * s,
                    Stroke::new(
                        if is_primary { 1.8 } else { 1.3 } * s,
                        self.palette.accent,
                    ),
                );
            }
            p.circle_filled(c, 5.0 * s, col);
            p.circle_stroke(
                c,
                5.0 * s,
                Stroke::new(
                    1.3 * s,
                    if is_sel {
                        Color32::WHITE
                    } else {
                        self.palette.bg_canvas
                    },
                ),
            );
        }
        let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
        if primary_pressed {
            let over_rect = ui.rect_contains_pointer(rect)
                || ui
                    .input(|i| i.pointer.interact_pos())
                    .map(|p| rect.contains(self.to_global.inverse() * p))
                    .unwrap_or(false);
            if over_rect {
                let shift = ui.input(|i| i.modifiers.shift);
                if !shift && self.selected_set.contains(&node) {
                    *self.selected = Some(node);
                } else {
                    self.select_node(node, shift);
                }
                ui.ctx().request_repaint();
            }
        }
    }

    fn connect(&mut self, from: &OutPin, to: &InPin, snarl: &mut Snarl<TerrainNode>) {
        if can_connect(snarl, from.id, to.id) {
            snarl.drop_inputs(to.id);
            snarl.connect(from.id, to.id);
            let from_sock = snarl
                .get_node(from.id.node)
                .and_then(|n| n.output_specs().get(from.id.output).map(|s| s.socket));
            let to_sock = snarl
                .get_node(to.id.node)
                .and_then(|n| n.input_specs().get(to.id.input).map(|s| s.socket));
            if Self::is_reroute(snarl, to.id.node) {
                if let Some(s) = from_sock {
                    propagate_reroute_socket(snarl, to.id.node, s);
                }
            } else if Self::is_reroute(snarl, from.id.node) {
                if let Some(s) = to_sock {
                    propagate_reroute_socket(snarl, from.id.node, s);
                }
            }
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
        icons::ensure_icon_fonts(ui.ctx());
        ui.label(egui::RichText::new("Add Node").strong());
        ui.separator();
        let all_entries: Vec<_> = TerrainNode::catalog().iter().copied().collect();
        if let Some(make_fn) =
            show_categorized_catalog_menu(ui, &all_entries, &self.palette, "graph-menu")
        {
            let insert_pos = self
                .context_menu_screen_pos
                .map(|sp| self.to_global.inverse() * sp)
                .unwrap_or(pos);
            let id = snarl.insert_node(insert_pos, make_fn());
            self.select_node(id, false);
            *self.graph_changed = true;
            ui.close();
        }
        ui.separator();
        if ui.button("Paste  (Ctrl+V)").clicked() {
            let paste_pos = self
                .context_menu_screen_pos
                .map(|sp| self.to_global.inverse() * sp)
                .unwrap_or(pos);
            let id = egui::Id::unique("orogenax-ctx-paste-pos");
            ui.ctx().data_mut(|d| d.insert_temp(id, paste_pos));
            ui.close();
        }
        if ui.button("Fit All Nodes  [Home]").clicked() {
            let id = egui::Id::unique("orogenax-ctx-fit-all");
            ui.ctx().data_mut(|d| d.insert_temp(id, true));
            ui.close();
        }
        if ui.button("Optimize & Arrange").clicked() {
            let id = egui::Id::unique("orogenax-ctx-optimize-arrange");
            ui.ctx().data_mut(|d| d.insert_temp(id, true));
            ui.close();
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
        icons::ensure_icon_fonts(ui.ctx());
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

        let search_id = ui.scope_id().with("dropped_wire_search");
        let mut query = ui.data_mut(|d| d.get_temp::<String>(search_id).unwrap_or_default());
        let mut enter_pressed = false;
        ui.input(|i| {
            for ev in &i.events {
                if let egui::Event::Text(text) = ev {
                    for ch in text.chars() {
                        if !ch.is_control() {
                            query.push(ch);
                        }
                    }
                }
            }
            if i.key_pressed(egui::Key::Backspace) {
                query.pop();
            }
            if i.key_pressed(egui::Key::Escape) {
                query.clear();
            }
            if i.key_pressed(egui::Key::Enter) {
                enter_pressed = true;
            }
        });
        ui.data_mut(|d| d.insert_temp(search_id, query.clone()));

        let compatible_entries: Vec<_> = TerrainNode::catalog()
            .iter()
            .filter(|entry| {
                let proto = (entry.make)();
                if matches!(proto, TerrainNode::Reroute { .. }) {
                    return true;
                }
                match src_socket {
                    Some(sock) => {
                        if from_out {
                            proto
                                .input_specs()
                                .iter()
                                .any(|s| sock.is_compatible_with(s.socket))
                        } else {
                            proto
                                .output_specs()
                                .iter()
                                .any(|s| s.socket.is_compatible_with(sock))
                        }
                    }
                    None => true,
                }
            })
            .collect();

        ui.label(egui::RichText::new("Add Connected Node").strong());
        ui.separator();

        let q = query.trim().to_lowercase();
        let mut chosen: Option<fn() -> TerrainNode> = None;

        if q.is_empty() {
            let compat_copied: Vec<_> = compatible_entries.iter().copied().copied().collect();
            chosen =
                show_categorized_catalog_menu(ui, &compat_copied, &self.palette, "dropped-wire");
        } else {
            let mut clear_filter = false;
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("Filter: {query}"))
                        .size(11.0)
                        .color(self.palette.text_muted),
                );
                if icons::small_icon_button(ui, Icon::X, false, "Clear filter").clicked() {
                    clear_filter = true;
                }
            });
            if clear_filter {
                query.clear();
                ui.data_mut(|d| d.remove::<String>(search_id));
            }
            ui.separator();

            let mut matches: Vec<_> = compatible_entries
                .into_iter()
                .filter(|entry| {
                    entry.name.to_lowercase().contains(&q)
                        || entry.shortcode.eq_ignore_ascii_case(&q)
                        || entry.category.label().to_lowercase().contains(&q)
                })
                .collect();
            matches.sort_by_key(|e| {
                if e.shortcode.eq_ignore_ascii_case(&q) {
                    0u8
                } else if e.name.to_lowercase().starts_with(&q) {
                    1u8
                } else {
                    2u8
                }
            });
            let first_match = matches.first().map(|e| e.make);

            egui::ScrollArea::vertical()
                .max_height(260.0)
                .id_salt("dropped-wire-filter")
                .show(ui, |ui| {
                    if matches.is_empty() {
                        ui.label(
                            egui::RichText::new("No matching compatible nodes")
                                .size(11.0)
                                .color(self.palette.text_muted),
                        );
                    } else {
                        for entry in matches {
                            let job = icons::icon_label_job(
                                icons::category_icon(entry.category),
                                12.0,
                                entry.category.header_color(),
                                &format!("{}  [{}]", entry.name, entry.shortcode),
                                12.0,
                                self.palette.text_primary,
                            );
                            if ui.button(job).on_hover_text(entry.description).clicked() {
                                chosen = Some(entry.make);
                            }
                        }
                    }
                });

            if chosen.is_none() && enter_pressed {
                chosen = first_match;
            }
        }

        if let Some(make_fn) = chosen {
            let new_node = make_fn();
            let insert_pos = self
                .dropped_wire_screen_pos
                .map(|sp| self.to_global.inverse() * sp)
                .unwrap_or(pos);
            let new_id = snarl.insert_node(insert_pos, new_node);
            if Self::is_reroute(snarl, new_id) {
                if let Some(sock) = src_socket {
                    propagate_reroute_socket(snarl, new_id, sock);
                }
            }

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
        let is_reroute = Self::is_reroute(snarl, node);
        if is_reroute {
            if ui.button("Dissolve Point (Keep Wire)").clicked() {
                if *self.selected == Some(node) {
                    *self.selected = None;
                }
                self.selected_set.remove(&node);
                if dissolve_reroute_node(snarl, node) {
                    *self.graph_changed = true;
                }
                ui.close();
            }
        } else {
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
                if ui.button("Edit Inside Macro").clicked() {
                    let ctx_dive_id = egui::Id::unique("orogenax-ctx-dive-group");
                    ui.ctx().data_mut(|d| d.insert_temp(ctx_dive_id, node));
                    ui.close();
                }
                if ui.button("Expand Group").clicked() {
                    *self.expand_requested = Some(node);
                    ui.close();
                }
                if ui.button("Save Macro (.tmacro.json)").clicked() {
                    *self.save_macro_requested = Some(node);
                    ui.close();
                }
            }
        }
        if self.selected_set.len() >= 2 {
            let scale = self.to_global.scaling.max(0.05);
            let step = 16.0 * self.crisp_scale.max(1.0);
            let sizes: HashMap<NodeId, Vec2> = self
                .node_screen_rects
                .iter()
                .map(|(&id, r)| (id, r.size() / scale))
                .collect();
            let ctx_layout_id = egui::Id::unique("orogenax-ctx-layout-changed");
            ui.menu_button("Align & Distribute", |ui| {
                for (lbl, axis) in [
                    ("Align Left", AlignAxis::Left),
                    ("Align Center H", AlignAxis::CenterX),
                    ("Align Right", AlignAxis::Right),
                    ("Align Top", AlignAxis::Top),
                    ("Align Center V", AlignAxis::CenterY),
                    ("Align Bottom", AlignAxis::Bottom),
                ] {
                    if ui.button(lbl).clicked() {
                        if align_nodes(snarl, self.selected_set, &sizes, axis) > 0 {
                            ui.ctx().data_mut(|d| d.insert_temp(ctx_layout_id, true));
                        }
                        ui.close();
                    }
                }
                if self.selected_set.len() >= 3 {
                    ui.separator();
                    if ui.button("Distribute Horizontally").clicked() {
                        if distribute_nodes(snarl, self.selected_set, &sizes, DistributeAxis::Horizontal) > 0 {
                            ui.ctx().data_mut(|d| d.insert_temp(ctx_layout_id, true));
                        }
                        ui.close();
                    }
                    if ui.button("Distribute Vertically").clicked() {
                        if distribute_nodes(snarl, self.selected_set, &sizes, DistributeAxis::Vertical) > 0 {
                            ui.ctx().data_mut(|d| d.insert_temp(ctx_layout_id, true));
                        }
                        ui.close();
                    }
                }
                ui.separator();
                if ui.button("Snap Selected to Grid").clicked() {
                    if snap_nodes_to_grid(snarl, self.selected_set, step) > 0 {
                        ui.ctx().data_mut(|d| d.insert_temp(ctx_layout_id, true));
                    }
                    ui.close();
                }
            });
        } else if ui.button("Snap to Grid").clicked() {
            let mut single = HashSet::new();
            single.insert(node);
            if snap_nodes_to_grid(snarl, &single, 16.0 * self.crisp_scale.max(1.0)) > 0 {
                let ctx_layout_id = egui::Id::unique("orogenax-ctx-layout-changed");
                ui.ctx().data_mut(|d| d.insert_temp(ctx_layout_id, true));
            }
            ui.close();
        }
        if !is_reroute && !matches!(snarl.get_node(node), Some(TerrainNode::Output)) {
            if ui.button("Copy  (Ctrl+C)").clicked() {
                if !self.selected_set.contains(&node) {
                    self.select_node(node, false);
                }
                let id = egui::Id::unique("orogenax-ctx-copy");
                ui.ctx().data_mut(|d| d.insert_temp(id, true));
                ui.close();
            }
            if ui.button("Cut  (Ctrl+X)").clicked() {
                if !self.selected_set.contains(&node) {
                    self.select_node(node, false);
                }
                let id = egui::Id::unique("orogenax-ctx-cut");
                ui.ctx().data_mut(|d| d.insert_temp(id, true));
                ui.close();
            }
            if ui.button("Duplicate  (Ctrl+D)").clicked() {
                if !self.selected_set.contains(&node) {
                    self.select_node(node, false);
                }
                let id = egui::Id::unique("orogenax-ctx-duplicate");
                ui.ctx().data_mut(|d| d.insert_temp(id, true));
                ui.close();
            }
            ui.separator();
        }
        let del_label = if is_reroute {
            "Delete Point & Cut Wire"
        } else {
            "Delete Node"
        };
        if ui.button(del_label).clicked() {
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

fn show_categorized_catalog_menu(
    ui: &mut Ui,
    entries: &[super::node::NodeCatalogEntry],
    palette: &StudioPalette,
    id_prefix: &'static str,
) -> Option<fn() -> TerrainNode> {
    let mut chosen: Option<fn() -> TerrainNode> = None;
    for &cat in NodeCategory::ALL {
        let cat_entries: Vec<_> = entries.iter().filter(|e| e.category == cat).collect();
        if cat_entries.is_empty() {
            continue;
        }
        let job = icons::icon_label_job(
            icons::category_icon(cat),
            13.0,
            cat.header_color(),
            &format!("{}  ({})", cat.label(), cat_entries.len()),
            12.5,
            palette.text_primary,
        );
        ui.menu_button(job, |ui| {
            let mut subgroups: Vec<&str> = Vec::new();
            for e in &cat_entries {
                if !e.subgroup.is_empty() && !subgroups.contains(&e.subgroup) {
                    subgroups.push(e.subgroup);
                }
            }
            if subgroups.len() > 1 {
                for sub in subgroups {
                    let sub_entries: Vec<_> =
                        cat_entries.iter().copied().filter(|e| e.subgroup == sub).collect();
                    ui.menu_button(format!("{sub}  ({})", sub_entries.len()), |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(380.0)
                            .id_salt((id_prefix, cat.label(), sub))
                            .show(ui, |ui| {
                                for entry in sub_entries {
                                    let label = format!("{}  [{}]", entry.name, entry.shortcode);
                                    if ui.button(label).on_hover_text(entry.description).clicked() {
                                        chosen = Some(entry.make);
                                        ui.close();
                                    }
                                }
                            });
                    });
                }
                for entry in cat_entries.iter().copied().filter(|e| e.subgroup.is_empty()) {
                    let label = format!("{}  [{}]", entry.name, entry.shortcode);
                    if ui.button(label).on_hover_text(entry.description).clicked() {
                        chosen = Some(entry.make);
                        ui.close();
                    }
                }
            } else {
                egui::ScrollArea::vertical()
                    .max_height(400.0)
                    .id_salt((id_prefix, cat.label()))
                    .show(ui, |ui| {
                        for entry in cat_entries {
                            let label = format!("{}  [{}]", entry.name, entry.shortcode);
                            if ui.button(label).on_hover_text(entry.description).clicked() {
                                chosen = Some(entry.make);
                                ui.close();
                            }
                        }
                    });
            }
        });
    }
    chosen
}
