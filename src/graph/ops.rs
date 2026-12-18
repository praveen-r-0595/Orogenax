use std::collections::{BTreeMap, HashMap, HashSet};

use eframe::egui::{pos2, Pos2, Rect, Vec2};
use egui_snarl::ui::WireStyle;
use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};

use super::node::{SocketType, TerrainNode};
use super::{can_connect, topo_order};

#[derive(Clone, Debug)]
pub struct GraphClipboard {
    pub nodes: Vec<(usize, Pos2, TerrainNode)>,
    pub wires: Vec<(usize, usize, usize, usize)>,
}

pub fn copy_nodes(snarl: &Snarl<TerrainNode>, selected: &HashSet<NodeId>) -> GraphClipboard {
    let mut ordered: Vec<NodeId> = selected
        .iter()
        .copied()
        .filter(|&id| {
            snarl
                .get_node(id)
                .map(|n| !matches!(n, TerrainNode::Output))
                .unwrap_or(false)
        })
        .collect();
    ordered.sort_by_key(|n| n.0);

    let mut id_to_idx: HashMap<NodeId, usize> = HashMap::new();
    let mut nodes = Vec::with_capacity(ordered.len());
    for (idx, id) in ordered.iter().enumerate() {
        if let Some(node) = snarl.get_node(*id) {
            let pos = snarl
                .get_node_info(*id)
                .map(|i| i.pos)
                .unwrap_or_else(|| pos2(200.0, 120.0));
            id_to_idx.insert(*id, idx);
            nodes.push((idx, pos, node.clone()));
        }
    }

    let mut wires = Vec::new();
    for (out_pin, in_pin) in snarl.wires() {
        if let (Some(&from_i), Some(&to_i)) =
            (id_to_idx.get(&out_pin.node), id_to_idx.get(&in_pin.node))
        {
            wires.push((from_i, out_pin.output, to_i, in_pin.input));
        }
    }

    GraphClipboard { nodes, wires }
}

pub fn paste_nodes(
    snarl: &mut Snarl<TerrainNode>,
    clip: &GraphClipboard,
    offset: Vec2,
) -> Vec<NodeId> {
    let mut idx_to_new: HashMap<usize, NodeId> = HashMap::new();
    let mut new_ids = Vec::with_capacity(clip.nodes.len());

    for (idx, pos, node) in &clip.nodes {
        let new_id = snarl.insert_node(*pos + offset, node.clone());
        idx_to_new.insert(*idx, new_id);
        new_ids.push(new_id);
    }

    for &(from_i, from_pin, to_i, to_pin) in &clip.wires {
        if let (Some(&from_node), Some(&to_node)) = (idx_to_new.get(&from_i), idx_to_new.get(&to_i))
        {
            let out_id = OutPinId {
                node: from_node,
                output: from_pin,
            };
            let in_id = InPinId {
                node: to_node,
                input: to_pin,
            };
            if can_connect(snarl, out_id, in_id) {
                snarl.connect(out_id, in_id);
            }
        }
    }

    new_ids
}

pub fn auto_layout_snarl(snarl: &mut Snarl<TerrainNode>) {
    let order = topo_order(snarl);
    if order.is_empty() {
        return;
    }

    let mut incoming: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for (out_pin, in_pin) in snarl.wires() {
        incoming
            .entry(in_pin.node)
            .or_default()
            .push(out_pin.node);
    }

    let mut layer_of: HashMap<NodeId, usize> = HashMap::new();
    let mut by_layer: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
    for id in order {
        let layer = incoming
            .get(&id)
            .into_iter()
            .flatten()
            .filter_map(|up| layer_of.get(up).copied())
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        layer_of.insert(id, layer);
        by_layer.entry(layer).or_default().push(id);
    }

    for (layer, mut ids) in by_layer {
        ids.sort_by_key(|n| {
            let y = snarl.get_node_info(*n).map(|i| i.pos.y).unwrap_or(0.0);
            (y.to_bits(), n.0)
        });
        for (row, id) in ids.into_iter().enumerate() {
            if let Some(info) = snarl.get_node_info_mut(id) {
                info.pos = pos2(32.0 + (layer as f32) * 240.0, 32.0 + (row as f32) * 144.0);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignAxis {
    Left,
    CenterX,
    Right,
    Top,
    CenterY,
    Bottom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistributeAxis {
    Horizontal,
    Vertical,
}

fn collect_target_nodes(snarl: &Snarl<TerrainNode>, selected: &HashSet<NodeId>) -> Vec<NodeId> {
    let mut ids: Vec<NodeId> = selected
        .iter()
        .copied()
        .filter(|id| snarl.get_node(*id).is_some())
        .collect();
    ids.sort_by_key(|id| id.0);
    ids
}

fn fallback_size(node_sizes: &HashMap<NodeId, Vec2>, id: NodeId) -> Vec2 {
    node_sizes
        .get(&id)
        .copied()
        .filter(|s| s.x > 1.0 && s.y > 1.0)
        .unwrap_or_else(|| Vec2::new(160.0, 80.0))
}

pub fn align_nodes(
    snarl: &mut Snarl<TerrainNode>,
    selected: &HashSet<NodeId>,
    node_sizes: &HashMap<NodeId, Vec2>,
    axis: AlignAxis,
) -> usize {
    let ids = collect_target_nodes(snarl, selected);
    if ids.len() < 2 {
        return 0;
    }

    let mut min_x = f32::INFINITY;
    let mut max_r = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_b = f32::NEG_INFINITY;
    for &id in &ids {
        if let Some(info) = snarl.get_node_info(id) {
            let sz = fallback_size(node_sizes, id);
            min_x = min_x.min(info.pos.x);
            max_r = max_r.max(info.pos.x + sz.x);
            min_y = min_y.min(info.pos.y);
            max_b = max_b.max(info.pos.y + sz.y);
        }
    }

    let cx = (min_x + max_r) * 0.5;
    let cy = (min_y + max_b) * 0.5;
    let mut changed = 0usize;
    for id in ids {
        let sz = fallback_size(node_sizes, id);
        if let Some(info) = snarl.get_node_info_mut(id) {
            let before = info.pos;
            match axis {
                AlignAxis::Left => info.pos.x = min_x,
                AlignAxis::CenterX => info.pos.x = cx - sz.x * 0.5,
                AlignAxis::Right => info.pos.x = max_r - sz.x,
                AlignAxis::Top => info.pos.y = min_y,
                AlignAxis::CenterY => info.pos.y = cy - sz.y * 0.5,
                AlignAxis::Bottom => info.pos.y = max_b - sz.y,
            }
            if (info.pos - before).length() > 1e-3 {
                changed += 1;
            }
        }
    }
    changed
}

pub fn distribute_nodes(
    snarl: &mut Snarl<TerrainNode>,
    selected: &HashSet<NodeId>,
    node_sizes: &HashMap<NodeId, Vec2>,
    axis: DistributeAxis,
) -> usize {
    let mut ids = collect_target_nodes(snarl, selected);
    if ids.len() < 3 {
        return 0;
    }

    ids.sort_by(|&a, &b| {
        let pa = snarl.get_node_info(a).map(|i| i.pos).unwrap_or_default();
        let pb = snarl.get_node_info(b).map(|i| i.pos).unwrap_or_default();
        let sa = fallback_size(node_sizes, a);
        let sb = fallback_size(node_sizes, b);
        let ka = match axis {
            DistributeAxis::Horizontal => pa.x + sa.x * 0.5,
            DistributeAxis::Vertical => pa.y + sa.y * 0.5,
        };
        let kb = match axis {
            DistributeAxis::Horizontal => pb.x + sb.x * 0.5,
            DistributeAxis::Vertical => pb.y + sb.y * 0.5,
        };
        ka.total_cmp(&kb).then_with(|| a.0.cmp(&b.0))
    });

    let center_of = |snarl: &Snarl<TerrainNode>, id: NodeId| -> f32 {
        let pos = snarl.get_node_info(id).map(|i| i.pos).unwrap_or_default();
        let sz = fallback_size(node_sizes, id);
        match axis {
            DistributeAxis::Horizontal => pos.x + sz.x * 0.5,
            DistributeAxis::Vertical => pos.y + sz.y * 0.5,
        }
    };

    let first_c = center_of(snarl, ids[0]);
    let last_c = center_of(snarl, ids[ids.len() - 1]);
    let denom = (ids.len() - 1) as f32;
    let mut changed = 0usize;

    for (idx, &id) in ids.iter().enumerate() {
        let target_c = first_c + (last_c - first_c) * (idx as f32 / denom);
        let sz = fallback_size(node_sizes, id);
        if let Some(info) = snarl.get_node_info_mut(id) {
            let before = info.pos;
            match axis {
                DistributeAxis::Horizontal => info.pos.x = target_c - sz.x * 0.5,
                DistributeAxis::Vertical => info.pos.y = target_c - sz.y * 0.5,
            }
            if (info.pos - before).length() > 1e-3 {
                changed += 1;
            }
        }
    }
    changed
}

pub fn snap_nodes_to_grid(
    snarl: &mut Snarl<TerrainNode>,
    selected: &HashSet<NodeId>,
    grid_step: f32,
) -> usize {
    let step = grid_step.max(1.0);
    let mut ids = collect_target_nodes(snarl, selected);
    if ids.is_empty() {
        ids = snarl.node_ids().map(|(id, _)| id).collect();
    }
    let mut changed = 0usize;
    for id in ids {
        if let Some(info) = snarl.get_node_info_mut(id) {
            let before = info.pos;
            info.pos.x = (info.pos.x / step).round() * step;
            info.pos.y = (info.pos.y / step).round() * step;
            if (info.pos - before).length() > 1e-3 {
                changed += 1;
            }
        }
    }
    changed
}

pub fn nudge_nodes(
    snarl: &mut Snarl<TerrainNode>,
    selected: &HashSet<NodeId>,
    delta: Vec2,
) -> usize {
    if delta.length_sq() <= 1e-6 {
        return 0;
    }
    let ids = collect_target_nodes(snarl, selected);
    let mut changed = 0usize;
    for id in ids {
        if let Some(info) = snarl.get_node_info_mut(id) {
            info.pos += delta;
            changed += 1;
        }
    }
    changed
}

pub fn segments_intersect(a: Pos2, b: Pos2, c: Pos2, d: Pos2) -> bool {
    let orient = |p: Pos2, q: Pos2, r: Pos2| -> f32 {
        (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
    };
    let on_seg = |p: Pos2, q: Pos2, r: Pos2| -> bool {
        r.x >= p.x.min(q.x) - 1e-3
            && r.x <= p.x.max(q.x) + 1e-3
            && r.y >= p.y.min(q.y) - 1e-3
            && r.y <= p.y.max(q.y) + 1e-3
    };

    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);

    if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
        && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
    {
        return true;
    }
    if o1.abs() < 1e-4 && on_seg(a, b, c) {
        return true;
    }
    if o2.abs() < 1e-4 && on_seg(a, b, d) {
        return true;
    }
    if o3.abs() < 1e-4 && on_seg(c, d, a) {
        return true;
    }
    if o4.abs() < 1e-4 && on_seg(c, d, b) {
        return true;
    }
    false
}

pub fn segment_intersects_rect(a: Pos2, b: Pos2, rect: Rect) -> bool {
    if rect.contains(a) || rect.contains(b) {
        return true;
    }
    let tl = rect.left_top();
    let tr = rect.right_top();
    let br = rect.right_bottom();
    let bl = rect.left_bottom();
    segments_intersect(a, b, tl, tr)
        || segments_intersect(a, b, tr, br)
        || segments_intersect(a, b, br, bl)
        || segments_intersect(a, b, bl, tl)
}

pub fn knife_cut_wires(
    snarl: &mut Snarl<TerrainNode>,
    cut_a: Pos2,
    cut_b: Pos2,
    out_pins: &HashMap<OutPinId, Pos2>,
    in_pins: &HashMap<InPinId, Pos2>,
) -> usize {
    let mut to_cut = Vec::new();
    for (out_pin, in_pin) in snarl.wires() {
        if let (Some(&p0), Some(&p1)) = (out_pins.get(&out_pin), in_pins.get(&in_pin)) {
            if segments_intersect(cut_a, cut_b, p0, p1) {
                to_cut.push((out_pin, in_pin));
            }
        }
    }
    let count = to_cut.len();
    for (out_pin, in_pin) in to_cut {
        snarl.disconnect(out_pin, in_pin);
    }
    count
}

pub fn try_auto_splice_node(
    snarl: &mut Snarl<TerrainNode>,
    node_id: NodeId,
    node_rect: Rect,
    out_pins: &HashMap<OutPinId, Pos2>,
    in_pins: &HashMap<InPinId, Pos2>,
) -> bool {
    let Some(node) = snarl.get_node(node_id) else {
        return false;
    };
    if node.input_specs().is_empty() || node.output_specs().is_empty() {
        return false;
    }
    let has_wires = snarl
        .wires()
        .any(|(o, i)| o.node == node_id || i.node == node_id);
    if has_wires {
        return false;
    }

    let candidate = snarl.wires().find(|(out_pin, in_pin)| {
        if out_pin.node == node_id || in_pin.node == node_id {
            return false;
        }
        let Some(&p0) = out_pins.get(out_pin) else {
            return false;
        };
        let Some(&p1) = in_pins.get(in_pin) else {
            return false;
        };
        if !segment_intersects_rect(p0, p1, node_rect) {
            return false;
        }
        can_connect(
            snarl,
            *out_pin,
            InPinId {
                node: node_id,
                input: 0,
            },
        ) && can_connect(
            snarl,
            OutPinId {
                node: node_id,
                output: 0,
            },
            *in_pin,
        )
    });

    if let Some((orig_out, orig_in)) = candidate {
        snarl.disconnect(orig_out, orig_in);
        snarl.connect(
            orig_out,
            InPinId {
                node: node_id,
                input: 0,
            },
        );
        snarl.connect(
            OutPinId {
                node: node_id,
                output: 0,
            },
            orig_in,
        );
        return true;
    }
    false
}

fn point_to_segment_dist_sq(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1e-6 {
        return (p - a).length_sq();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (p - proj).length_sq()
}

fn eval_bezier4(p: [Pos2; 4], t: f32) -> Pos2 {
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    let w0 = u2 * u;
    let w1 = 3.0 * u2 * t;
    let w2 = 3.0 * u * t2;
    let w3 = t2 * t;
    pos2(
        p[0].x * w0 + p[1].x * w1 + p[2].x * w2 + p[3].x * w3,
        p[0].y * w0 + p[1].y * w1 + p[2].y * w2 + p[3].y * w3,
    )
}

fn eval_bezier6(mut pts: [Pos2; 6], t: f32) -> Pos2 {
    for r in 1..6 {
        for i in 0..(6 - r) {
            pts[i] = pts[i].lerp(pts[i + 1], t);
        }
    }
    pts[0]
}

fn min_dist_sq_to_wire(
    from: Pos2,
    to: Pos2,
    cursor: Pos2,
    wire_style: WireStyle,
    frame_size_screen: f32,
    upscale: bool,
    downscale: bool,
) -> f32 {
    let length = (from - to).length();
    let mut fs = frame_size_screen.max(1.0);
    if upscale {
        fs = fs.max(length / 6.0);
    }
    if downscale {
        fs = fs.min(length / 6.0);
    }

    match wire_style {
        WireStyle::Line => point_to_segment_dist_sq(cursor, from, to),
        WireStyle::AxisAligned { .. } => {
            if from.x + fs <= to.x - fs {
                let mx = (from.x + to.x) * 0.5;
                let p1 = pos2(mx, from.y);
                let p2 = pos2(mx, to.y);
                point_to_segment_dist_sq(cursor, from, p1)
                    .min(point_to_segment_dist_sq(cursor, p1, p2))
                    .min(point_to_segment_dist_sq(cursor, p2, to))
            } else {
                let my = (from.y + to.y) * 0.5;
                let p1 = pos2(from.x + fs, from.y);
                let p2 = pos2(from.x + fs, my);
                let p3 = pos2(to.x - fs, my);
                let p4 = pos2(to.x - fs, to.y);
                point_to_segment_dist_sq(cursor, from, p1)
                    .min(point_to_segment_dist_sq(cursor, p1, p2))
                    .min(point_to_segment_dist_sq(cursor, p2, p3))
                    .min(point_to_segment_dist_sq(cursor, p3, p4))
                    .min(point_to_segment_dist_sq(cursor, p4, to))
            }
        }
        WireStyle::Bezier3 => {
            let ctrl = [
                from,
                pos2(from.x + fs, from.y),
                pos2(to.x - fs, to.y),
                to,
            ];
            let mut best = f32::INFINITY;
            let mut prev = from;
            for step in 1..=24 {
                let t = step as f32 / 24.0;
                let next = eval_bezier4(ctrl, t);
                best = best.min(point_to_segment_dist_sq(cursor, prev, next));
                prev = next;
            }
            best
        }
        WireStyle::Bezier5 => {
            let from_2 = pos2(from.x + fs, from.y);
            let to_2 = pos2(to.x - fs, to.y);
            let between = (from_2 - to_2).length();
            let (m1, m2) = if from_2.x <= to_2.x && between >= fs * 2.0 {
                (
                    from_2 + (to_2 - from_2).normalized() * fs,
                    to_2 + (from_2 - to_2).normalized() * fs,
                )
            } else if from_2.x <= to_2.x {
                (from_2.lerp(to_2, 0.33), from_2.lerp(to_2, 0.67))
            } else {
                let dy = to_2.y - from_2.y;
                let sign = if dy >= 0.0 { 1.0 } else { -1.0 };
                (pos2(from_2.x, from_2.y + sign * fs), pos2(to_2.x, to_2.y - sign * fs))
            };
            let ctrl = [from, from_2, m1, m2, to_2, to];
            let mut best = f32::INFINITY;
            let mut prev = from;
            for step in 1..=24 {
                let t = step as f32 / 24.0;
                let next = eval_bezier6(ctrl, t);
                best = best.min(point_to_segment_dist_sq(cursor, prev, next));
                prev = next;
            }
            best
        }
    }
}

/// Returns the closest wire `(OutPinId, InPinId)` under `cursor` in screen space within `hit_radius`.
#[allow(clippy::too_many_arguments)]
pub fn hit_test_wire_screen(
    snarl: &Snarl<TerrainNode>,
    out_pin_screen_pos: &HashMap<OutPinId, Pos2>,
    in_pin_screen_pos: &HashMap<InPinId, Pos2>,
    cursor: Pos2,
    wire_style: WireStyle,
    frame_size_screen: f32,
    upscale: bool,
    downscale: bool,
    hit_radius: f32,
) -> Option<(OutPinId, InPinId)> {
    let max_d2 = hit_radius * hit_radius;
    let mut best: Option<((OutPinId, InPinId), f32)> = None;
    for (out_pin, in_pin) in snarl.wires() {
        let Some(&from) = out_pin_screen_pos.get(&out_pin) else {
            continue;
        };
        let Some(&to) = in_pin_screen_pos.get(&in_pin) else {
            continue;
        };
        let d2 = min_dist_sq_to_wire(
            from,
            to,
            cursor,
            wire_style,
            frame_size_screen,
            upscale,
            downscale,
        );
        if d2 <= max_d2 && best.map(|(_, bd2)| d2 < bd2).unwrap_or(true) {
            best = Some(((out_pin, in_pin), d2));
        }
    }
    best.map(|(pair, _)| pair)
}

/// Splits an existing wire `(out_pin, in_pin)` by inserting a `TerrainNode::Reroute` centered at `center_pos`.
pub fn insert_reroute_on_wire(
    snarl: &mut Snarl<TerrainNode>,
    out_pin: OutPinId,
    in_pin: InPinId,
    center_pos: Pos2,
) -> Option<NodeId> {
    let socket = snarl
        .get_node(out_pin.node)?
        .output_specs()
        .get(out_pin.output)
        .map(|s| s.socket)
        .unwrap_or(SocketType::Heightfield);
    if snarl.get_node(in_pin.node).is_none() {
        return None;
    }
    snarl.disconnect(out_pin, in_pin);
    let rid = snarl.insert_node(
        center_pos - Vec2::new(12.0, 8.0),
        TerrainNode::Reroute { socket },
    );
    snarl.connect(
        out_pin,
        InPinId {
            node: rid,
            input: 0,
        },
    );
    snarl.connect(
        OutPinId {
            node: rid,
            output: 0,
        },
        in_pin,
    );
    Some(rid)
}

/// Dissolves a `TerrainNode::Reroute` node while re-bridging its upstream source to all downstream consumers.
pub fn dissolve_reroute_node(snarl: &mut Snarl<TerrainNode>, node: NodeId) -> bool {
    if !matches!(snarl.get_node(node), Some(TerrainNode::Reroute { .. })) {
        return false;
    }
    let upstream = snarl
        .wires()
        .find_map(|(op, ip)| (ip.node == node).then_some(op));
    let downstream: Vec<InPinId> = snarl
        .wires()
        .filter_map(|(op, ip)| (op.node == node).then_some(ip))
        .collect();
    snarl.remove_node(node);
    if let Some(src) = upstream {
        if snarl.get_node(src.node).is_some() {
            for dst in downstream {
                if snarl.get_node(dst.node).is_some() && can_connect(snarl, src, dst) {
                    snarl.connect(src, dst);
                }
            }
        }
    }
    true
}
