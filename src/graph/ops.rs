use std::collections::{BTreeMap, HashMap, HashSet};

use eframe::egui::{pos2, Pos2, Rect, Vec2};
use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};

use super::node::TerrainNode;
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
                info.pos = pos2(40.0 + (layer as f32) * 240.0, 40.0 + (row as f32) * 155.0);
            }
        }
    }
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
