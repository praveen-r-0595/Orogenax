pub mod diagnostics;
pub mod expr;
pub mod history;
pub mod macro_def;
pub mod modifiers;
pub mod node;
pub mod ops;
pub mod presets;
pub mod schema;
pub mod viewer;

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::Path;

use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};
use serde::{Deserialize, Serialize};

use crate::core::{WorldBounds, DEFAULT_WORLD_SEED};
pub use history::HistoryStack;
pub use macro_def::{collapse_to_group, expand_group, instantiate_macro, MacroDef};
pub use modifiers::{apply_inline_modifiers, eval_spline_curve, InlineModifier, ModifierCategory};
pub use node::*;
pub use presets::PresetKind;

fn default_world_seed() -> u64 {
    DEFAULT_WORLD_SEED
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphBookmark {
    pub name: String,
    pub sheet: usize,
    pub focus_node: Option<NodeId>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphMeta {
    pub variables: BTreeMap<String, f32>,
    pub param_exprs: BTreeMap<String, String>,
    pub graph_bookmarks: [Option<GraphBookmark>; 9],
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeFlags {
    pub bypassed: bool,
    pub frozen: bool,
    pub mark_export: bool,
    pub custom_color: Option<[u8; 3]>,
    pub modifiers: Vec<InlineModifier>,
    pub modifier_muted: Vec<bool>,
}

impl NodeFlags {
    pub fn active_modifiers(&self) -> Vec<InlineModifier> {
        self.modifiers
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.modifier_muted.get(*i).copied().unwrap_or(false))
            .map(|(_, m)| m.clone())
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphBackdrop {
    pub title: String,
    pub sheet: usize,
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub color: [u8; 3],
}

#[derive(Clone, Serialize, Deserialize)]
pub struct GraphSheet {
    pub name: String,
    pub snarl: Snarl<TerrainNode>,
}

/// Serializable graph document boundary (Undo/Redo snapshots this directly).
#[derive(Clone, Serialize, Deserialize)]
pub struct GraphDoc {
    pub snarl: Snarl<TerrainNode>,
    pub selected: Option<NodeId>,
    pub inspected: Option<(NodeId, usize)>,
    pub preview_res: u32,
    pub build_res: u32,
    #[serde(default)]
    pub extra_sheets: Vec<GraphSheet>,
    #[serde(default)]
    pub active_sheet: usize,
    #[serde(default)]
    pub inspected_sheet: usize,
    #[serde(default)]
    pub world_bounds: WorldBounds,
    #[serde(default = "default_world_seed")]
    pub world_seed: u64,
    #[serde(default)]
    pub node_flags: BTreeMap<String, NodeFlags>,
    #[serde(default)]
    pub compare_node: Option<(usize, NodeId, usize)>,
    #[serde(default)]
    pub backdrops: Vec<GraphBackdrop>,
    #[serde(default)]
    pub meta: GraphMeta,
}

impl Default for GraphDoc {
    fn default() -> Self {
        presets::build_preset(PresetKind::AlpinePeaks)
    }
}

impl GraphDoc {
    pub fn sheet_count(&self) -> usize {
        1 + self.extra_sheets.len()
    }

    pub fn node_flag_key(sheet: usize, id: NodeId) -> String {
        format!("{sheet}:{}", id.0)
    }

    pub fn node_flags(&self, sheet: usize, id: NodeId) -> NodeFlags {
        self.node_flags
            .get(&Self::node_flag_key(sheet, id))
            .cloned()
            .unwrap_or_default()
    }

    pub fn node_flags_mut(&mut self, sheet: usize, id: NodeId) -> &mut NodeFlags {
        self.node_flags
            .entry(Self::node_flag_key(sheet, id))
            .or_default()
    }

    pub fn sheet_name(&self, idx: usize) -> &str {
        if idx == 0 {
            "Main"
        } else {
            self.extra_sheets
                .get(idx - 1)
                .map(|s| s.name.as_str())
                .unwrap_or("Sheet")
        }
    }

    pub fn snarl_at(&self, idx: usize) -> Option<&Snarl<TerrainNode>> {
        if idx == 0 {
            Some(&self.snarl)
        } else {
            self.extra_sheets.get(idx - 1).map(|s| &s.snarl)
        }
    }

    pub fn snarl_at_mut(&mut self, idx: usize) -> Option<&mut Snarl<TerrainNode>> {
        if idx == 0 {
            Some(&mut self.snarl)
        } else {
            self.extra_sheets.get_mut(idx - 1).map(|s| &mut s.snarl)
        }
    }

    pub fn active_snarl(&self) -> &Snarl<TerrainNode> {
        self.snarl_at(self.active_sheet).unwrap_or(&self.snarl)
    }

    pub fn active_snarl_mut(&mut self) -> &mut Snarl<TerrainNode> {
        let idx = self.active_sheet;
        if idx == 0 || idx - 1 >= self.extra_sheets.len() {
            self.active_sheet = 0;
            &mut self.snarl
        } else {
            &mut self.extra_sheets[idx - 1].snarl
        }
    }

    pub fn add_sheet(&mut self, name: String) -> usize {
        self.extra_sheets.push(GraphSheet {
            name,
            snarl: Snarl::new(),
        });
        let new_idx = self.extra_sheets.len();
        self.active_sheet = new_idx;
        self.selected = None;
        new_idx
    }

    pub fn remove_sheet(&mut self, idx: usize) -> bool {
        if idx == 0 || idx - 1 >= self.extra_sheets.len() {
            return false;
        }
        self.extra_sheets.remove(idx - 1);
        if self.active_sheet >= self.sheet_count() {
            self.active_sheet = self.sheet_count() - 1;
        }
        if self.inspected_sheet == idx {
            self.inspected_sheet = 0;
            self.inspected = self.find_output_node().map(|id| (id, 0));
        } else if self.inspected_sheet > idx {
            self.inspected_sheet -= 1;
        }
        self.selected = None;
        true
    }

    pub fn all_portal_out_names(&self) -> Vec<(String, SocketType)> {
        let mut list = Vec::new();
        for s_idx in 0..self.sheet_count() {
            if let Some(snarl) = self.snarl_at(s_idx) {
                for (_, node) in snarl.node_ids() {
                    if let TerrainNode::PortalOut { name, socket } = node {
                        if !list.iter().any(|(n, _)| n == name) {
                            list.push((name.clone(), *socket));
                        }
                    }
                }
            }
        }
        list
    }

    pub fn find_output_node(&self) -> Option<NodeId> {
        self.snarl
            .node_ids()
            .find(|(id, node)| {
                matches!(node, TerrainNode::Output) && self.snarl.get_node(*id).is_some()
            })
            .map(|(id, _)| id)
    }

    pub fn find_output_node_global(&self) -> Option<(usize, NodeId)> {
        for s_idx in 0..self.sheet_count() {
            if let Some(snarl) = self.snarl_at(s_idx) {
                if let Some((id, _)) = snarl
                    .node_ids()
                    .find(|(_, node)| matches!(node, TerrainNode::Output))
                {
                    return Some((s_idx, id));
                }
            }
        }
        None
    }

    pub fn upstream_for_input(&self, node_id: NodeId, input_idx: usize) -> Option<OutPinId> {
        upstream_in_snarl(&self.snarl, node_id, input_idx)
    }

    pub fn global_topo_order(&self) -> Vec<(usize, NodeId)> {
        let mut in_degree: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut adj: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        let mut portal_outs: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();
        let mut portal_ins: Vec<(String, usize, usize)> = Vec::new();

        for s_idx in 0..self.sheet_count() {
            let Some(snarl) = self.snarl_at(s_idx) else {
                continue;
            };
            for (id, node) in snarl.node_ids() {
                let key = (s_idx, id.0);
                in_degree.insert(key, 0);
                adj.insert(key, Vec::new());
                match node {
                    TerrainNode::PortalOut { name, .. } => {
                        portal_outs.entry(name.clone()).or_default().push(key);
                    }
                    TerrainNode::PortalIn { name, .. } => {
                        portal_ins.push((name.clone(), s_idx, id.0));
                    }
                    _ => {}
                }
            }
        }

        let mut seen_edges: HashSet<((usize, usize), (usize, usize))> = HashSet::new();
        let mut add_edge = |from: (usize, usize), to: (usize, usize)| {
            if seen_edges.insert((from, to)) {
                if let Some(list) = adj.get_mut(&from) {
                    list.push(to);
                }
                if let Some(deg) = in_degree.get_mut(&to) {
                    *deg += 1;
                }
            }
        };

        for s_idx in 0..self.sheet_count() {
            if let Some(snarl) = self.snarl_at(s_idx) {
                for (out_pin, in_pin) in snarl.wires() {
                    add_edge((s_idx, out_pin.node.0), (s_idx, in_pin.node.0));
                }
            }
        }

        for (name, in_sheet, in_id) in portal_ins {
            if let Some(outs) = portal_outs.get(&name) {
                for &out_key in outs {
                    add_edge(out_key, (in_sheet, in_id));
                }
            }
        }

        for list in adj.values_mut() {
            list.sort_unstable();
        }

        let mut queue: VecDeque<(usize, usize)> = in_degree
            .iter()
            .filter_map(|(&k, &deg)| if deg == 0 { Some(k) } else { None })
            .collect();

        let mut order = Vec::with_capacity(in_degree.len());
        while let Some(curr) = queue.pop_front() {
            order.push((curr.0, NodeId(curr.1)));
            if let Some(neighbors) = adj.get(&curr) {
                for &next in neighbors {
                    if let Some(deg) = in_degree.get_mut(&next) {
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push_back(next);
                        }
                    }
                }
            }
        }
        order
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize graph: {e}"))?;
        std::fs::write(path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&data)
            .map_err(|e| format!("Failed to parse {}: {e}", path.display()))?;
        if val.get("schema_version").is_some() {
            crate::core::migrate_project_value(val).map(|p| p.graph)
        } else {
            serde_json::from_value(val)
                .map_err(|e| format!("Failed to parse {}: {e}", path.display()))
        }
    }
}

pub fn upstream_in_snarl(
    snarl: &Snarl<TerrainNode>,
    node_id: NodeId,
    input_idx: usize,
) -> Option<OutPinId> {
    let in_pin = InPinId {
        node: node_id,
        input: input_idx,
    };
    let pin = snarl.in_pin(in_pin);
    pin.remotes.first().copied()
}

/// Returns true if connecting `from_node -> to_node` would introduce a cycle.
pub fn would_create_cycle(snarl: &Snarl<TerrainNode>, from_node: NodeId, to_node: NodeId) -> bool {
    if from_node == to_node {
        return true;
    }
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    queue.push_back(to_node);

    while let Some(curr) = queue.pop_front() {
        if curr == from_node {
            return true;
        }
        if !visited.insert(curr) {
            continue;
        }
        for (out_pin, in_pin) in snarl.wires() {
            if out_pin.node == curr {
                queue.push_back(in_pin.node);
            }
        }
    }
    false
}

/// Checks socket type compatibility and cycle freedom for a proposed wire.
pub fn can_connect(snarl: &Snarl<TerrainNode>, from: OutPinId, to: InPinId) -> bool {
    if from.node == to.node {
        return false;
    }
    let Some(from_node) = snarl.get_node(from.node) else {
        return false;
    };
    let Some(to_node) = snarl.get_node(to.node) else {
        return false;
    };
    let out_specs = from_node.output_specs();
    let Some(out_spec) = out_specs.get(from.output) else {
        return false;
    };
    let in_specs = to_node.input_specs();
    let Some(in_spec) = in_specs.get(to.input) else {
        return false;
    };
    if !out_spec.socket.is_compatible_with(in_spec.socket) {
        let from_untyped_reroute = matches!(from_node, TerrainNode::Reroute { .. })
            && snarl.wires().all(|(_, ip)| ip.node != from.node);
        let to_untyped_reroute = matches!(to_node, TerrainNode::Reroute { .. })
            && snarl
                .wires()
                .all(|(op, ip)| op.node != to.node && ip.node != to.node);
        if !from_untyped_reroute && !to_untyped_reroute {
            return false;
        }
    }
    !would_create_cycle(snarl, from.node, to.node)
}

/// Propagates a resolved [`SocketType`] across a connected chain of [`TerrainNode::Reroute`] knots.
pub fn propagate_reroute_socket(
    snarl: &mut Snarl<TerrainNode>,
    start: NodeId,
    socket: node::SocketType,
) {
    let mut visited = HashSet::new();
    let mut stack = vec![start];
    let wires: Vec<(OutPinId, InPinId)> = snarl.wires().collect();
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let Some(n) = snarl.get_node_mut(nid) else {
            continue;
        };
        if let TerrainNode::Reroute { socket: s } = n {
            *s = socket;
            for &(op, ip) in &wires {
                if op.node == nid {
                    stack.push(ip.node);
                }
                if ip.node == nid {
                    stack.push(op.node);
                }
            }
        }
    }
}

/// Deterministic topological evaluation order for all nodes in a single snarl using Kahn's algorithm.
pub fn topo_order(snarl: &Snarl<TerrainNode>) -> Vec<NodeId> {
    let mut in_degree: BTreeMap<usize, usize> = BTreeMap::new();
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (id, _) in snarl.node_ids() {
        in_degree.insert(id.0, 0);
        adj.insert(id.0, Vec::new());
    }

    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();
    for (out_pin, in_pin) in snarl.wires() {
        if seen_edges.insert((out_pin.node.0, in_pin.node.0)) {
            if let Some(list) = adj.get_mut(&out_pin.node.0) {
                list.push(in_pin.node.0);
            }
            if let Some(deg) = in_degree.get_mut(&in_pin.node.0) {
                *deg += 1;
            }
        }
    }

    for list in adj.values_mut() {
        list.sort_unstable();
    }

    let mut queue: VecDeque<usize> = in_degree
        .iter()
        .filter_map(|(&id, &deg)| if deg == 0 { Some(id) } else { None })
        .collect();

    let mut order = Vec::with_capacity(in_degree.len());
    while let Some(node) = queue.pop_front() {
        order.push(NodeId(node));
        if let Some(neighbors) = adj.get(&node) {
            for &next in neighbors {
                if let Some(deg) = in_degree.get_mut(&next) {
                    *deg -= 1;
                    if *deg == 0 {
                        queue.push_back(next);
                    }
                }
            }
        }
    }
    order
}
