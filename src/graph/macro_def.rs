use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use eframe::egui::{pos2, Pos2};
use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};
use serde::{Deserialize, Serialize};

use super::node::{SocketType, TerrainNode};
use super::topo_order;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MacroInputBind {
    pub name: String,
    pub socket: SocketType,
    pub target_node: NodeId,
    pub target_input: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MacroOutputBind {
    pub name: String,
    pub socket: SocketType,
    pub source_node: NodeId,
    pub source_output: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExposedMacroParam {
    pub node_id: NodeId,
    pub param_key: String,
    pub label: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct MacroDef {
    pub name: String,
    pub inputs: Vec<MacroInputBind>,
    pub outputs: Vec<MacroOutputBind>,
    pub snarl: Snarl<TerrainNode>,
    #[serde(default)]
    pub exposed_params: Vec<ExposedMacroParam>,
}

pub fn user_macros_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("Orogenax")
        .join("macros")
}

pub fn list_user_macros() -> Vec<(String, PathBuf)> {
    let dir = user_macros_dir();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name_str = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        if name_str.ends_with(".tmacro.json") || name_str.ends_with(".json") {
            let label = name_str
                .strip_suffix(".tmacro.json")
                .or_else(|| name_str.strip_suffix(".json"))
                .unwrap_or(&name_str)
                .to_string();
            out.push((label, path));
        }
    }
    out.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
    out
}

impl MacroDef {
    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize macro: {e}"))?;
        std::fs::write(path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        serde_json::from_str(&data)
            .map_err(|e| format!("Failed to parse {}: {e}", path.display()))
    }

    pub fn to_group_node(&self) -> Result<TerrainNode, String> {
        let def_json = serde_json::to_string(self).map_err(|e| e.to_string())?;
        let inputs = self
            .inputs
            .iter()
            .map(|i| (i.name.clone(), i.socket))
            .collect();
        let outputs = self
            .outputs
            .iter()
            .map(|o| (o.name.clone(), o.socket))
            .collect();
        Ok(TerrainNode::Group {
            name: self.name.clone(),
            def_json,
            inputs,
            outputs,
        })
    }
}

pub fn instantiate_macro(
    snarl: &mut Snarl<TerrainNode>,
    def: &MacroDef,
    pos: Pos2,
) -> Result<NodeId, String> {
    let node = def.to_group_node()?;
    Ok(snarl.insert_node(pos, node))
}

pub fn collapse_to_group(
    snarl: &mut Snarl<TerrainNode>,
    selected: &HashSet<NodeId>,
    name: String,
) -> Result<NodeId, String> {
    if selected.is_empty() {
        return Err("Select at least one node to group".to_string());
    }
    for &id in selected {
        let Some(node) = snarl.get_node(id) else {
            return Err("Selected node no longer exists".to_string());
        };
        if matches!(node, TerrainNode::Output) {
            return Err("Cannot collapse the Output node into a Group".to_string());
        }
    }

    // Collect wires into, inside, and out of selection
    let mut internal_wires: Vec<(OutPinId, InPinId)> = Vec::new();
    let mut incoming_wires: Vec<(OutPinId, InPinId)> = Vec::new();
    let mut outgoing_wires: Vec<(OutPinId, InPinId)> = Vec::new();

    for (out_pin, in_pin) in snarl.wires() {
        let from_in = selected.contains(&out_pin.node);
        let to_in = selected.contains(&in_pin.node);
        match (from_in, to_in) {
            (true, true) => internal_wires.push((out_pin, in_pin)),
            (false, true) => incoming_wires.push((out_pin, in_pin)),
            (true, false) => outgoing_wires.push((out_pin, in_pin)),
            (false, false) => {}
        }
    }

    // Compute node centroid via Snarl's node info if available, else clean default
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    let mut count = 0usize;
    for &id in selected {
        if let Some(info) = snarl.get_node_info(id) {
            sum_x += info.pos.x;
            sum_y += info.pos.y;
            count += 1;
        }
    }
    let centroid = if count > 0 {
        pos2(sum_x / count as f32, sum_y / count as f32)
    } else {
        pos2(240.0, 120.0)
    };

    // Build internal macro snarl
    let mut macro_snarl = Snarl::new();
    let mut old_to_new: HashMap<NodeId, NodeId> = HashMap::new();
    let order = topo_order(snarl);
    let mut ordered_selected: Vec<NodeId> = order
        .into_iter()
        .filter(|id| selected.contains(id))
        .collect();
    for &id in selected {
        if !ordered_selected.contains(&id) {
            ordered_selected.push(id);
        }
    }

    for &old_id in &ordered_selected {
        let node = snarl.get_node(old_id).unwrap().clone();
        let rel_pos = snarl
            .get_node_info(old_id)
            .map(|i| pos2(i.pos.x - centroid.x + 200.0, i.pos.y - centroid.y + 120.0))
            .unwrap_or_else(|| pos2(100.0, 100.0));
        let new_id = macro_snarl.insert_node(rel_pos, node);
        old_to_new.insert(old_id, new_id);
    }

    for (out_pin, in_pin) in &internal_wires {
        let new_out = OutPinId {
            node: old_to_new[&out_pin.node],
            output: out_pin.output,
        };
        let new_in = InPinId {
            node: old_to_new[&in_pin.node],
            input: in_pin.input,
        };
        macro_snarl.connect(new_out, new_in);
    }

    // Input bindings (sorted deterministically)
    incoming_wires.sort_by_key(|(_, i)| (i.node.0, i.input));
    let mut input_binds = Vec::new();
    let mut parent_in_rebinds: Vec<(OutPinId, usize)> = Vec::new();
    for (idx, (ext_out, int_in)) in incoming_wires.iter().enumerate() {
        let target_node = old_to_new[&int_in.node];
        let spec = snarl
            .get_node(int_in.node)
            .and_then(|n| n.input_specs().get(int_in.input).cloned());
        let (pin_name, socket) = spec
            .map(|s| (format!("{}.{}", snarl.get_node(int_in.node).unwrap().title(), s.name), s.socket))
            .unwrap_or_else(|| (format!("In{idx}"), SocketType::Heightfield));
        input_binds.push(MacroInputBind {
            name: pin_name,
            socket,
            target_node,
            target_input: int_in.input,
        });
        parent_in_rebinds.push((*ext_out, idx));
    }

    // Output bindings (deduplicate same internal OutPinId feeding multiple external inputs)
    outgoing_wires.sort_by_key(|(o, i)| (o.node.0, o.output, i.node.0, i.input));
    let mut output_binds = Vec::new();
    let mut out_pin_to_idx: HashMap<OutPinId, usize> = HashMap::new();
    let mut parent_out_rebinds: Vec<(usize, InPinId)> = Vec::new();

    for (int_out, ext_in) in &outgoing_wires {
        let group_out_idx = if let Some(&idx) = out_pin_to_idx.get(int_out) {
            idx
        } else {
            let source_node = old_to_new[&int_out.node];
            let spec = snarl
                .get_node(int_out.node)
                .and_then(|n| n.output_specs().get(int_out.output).cloned());
            let (pin_name, socket) = spec
                .map(|s| (format!("{}.{}", snarl.get_node(int_out.node).unwrap().title(), s.name), s.socket))
                .unwrap_or_else(|| (format!("Out{}", output_binds.len()), SocketType::Heightfield));
            let idx = output_binds.len();
            output_binds.push(MacroOutputBind {
                name: pin_name,
                socket,
                source_node,
                source_output: int_out.output,
            });
            out_pin_to_idx.insert(*int_out, idx);
            idx
        };
        parent_out_rebinds.push((group_out_idx, *ext_in));
    }

    // If no external outgoing wire exists, expose output 0 of the last selected node that has outputs
    if output_binds.is_empty() {
        for &old_id in ordered_selected.iter().rev() {
            if let Some(n) = snarl.get_node(old_id) {
                let specs = n.output_specs();
                if let Some(s) = specs.first() {
                    output_binds.push(MacroOutputBind {
                        name: s.name.clone(),
                        socket: s.socket,
                        source_node: old_to_new[&old_id],
                        source_output: 0,
                    });
                    break;
                }
            }
        }
    }

    let def = MacroDef {
        name,
        inputs: input_binds,
        outputs: output_binds,
        snarl: macro_snarl,
        exposed_params: Vec::new(),
    };
    let group_node = def.to_group_node()?;

    // Remove selected nodes and insert group node
    for &id in selected {
        snarl.remove_node(id);
    }
    let group_id = snarl.insert_node(centroid, group_node);

    for (ext_out, group_in_idx) in parent_in_rebinds {
        snarl.connect(
            ext_out,
            InPinId {
                node: group_id,
                input: group_in_idx,
            },
        );
    }
    for (group_out_idx, ext_in) in parent_out_rebinds {
        snarl.connect(
            OutPinId {
                node: group_id,
                output: group_out_idx,
            },
            ext_in,
        );
    }

    Ok(group_id)
}

pub fn expand_group(
    snarl: &mut Snarl<TerrainNode>,
    group_id: NodeId,
) -> Result<Vec<NodeId>, String> {
    let def_json = match snarl.get_node(group_id) {
        Some(TerrainNode::Group { def_json, .. }) => def_json.clone(),
        _ => return Err("Selected node is not a Group".to_string()),
    };
    let def: MacroDef =
        serde_json::from_str(&def_json).map_err(|e| format!("Invalid Group data: {e}"))?;

    let group_pos = snarl
        .get_node_info(group_id)
        .map(|i| i.pos)
        .unwrap_or_else(|| pos2(240.0, 120.0));

    // Record external incoming and outgoing wires attached to group_id
    let mut ext_in: HashMap<usize, Vec<OutPinId>> = HashMap::new();
    let mut ext_out: HashMap<usize, Vec<InPinId>> = HashMap::new();
    for (out_pin, in_pin) in snarl.wires() {
        if in_pin.node == group_id {
            ext_in.entry(in_pin.input).or_default().push(out_pin);
        }
        if out_pin.node == group_id {
            ext_out.entry(out_pin.output).or_default().push(in_pin);
        }
    }

    snarl.remove_node(group_id);

    let mut internal_to_parent: HashMap<NodeId, NodeId> = HashMap::new();
    let mut inserted = Vec::new();
    for (int_id, node) in def.snarl.node_ids() {
        let rel = def
            .snarl
            .get_node_info(int_id)
            .map(|i| pos2(group_pos.x + i.pos.x - 200.0, group_pos.y + i.pos.y - 120.0))
            .unwrap_or(group_pos);
        let new_id = snarl.insert_node(rel, node.clone());
        internal_to_parent.insert(int_id, new_id);
        inserted.push(new_id);
    }

    for (out_pin, in_pin) in def.snarl.wires() {
        if let (Some(&new_from), Some(&new_to)) = (
            internal_to_parent.get(&out_pin.node),
            internal_to_parent.get(&in_pin.node),
        ) {
            snarl.connect(
                OutPinId {
                    node: new_from,
                    output: out_pin.output,
                },
                InPinId {
                    node: new_to,
                    input: in_pin.input,
                },
            );
        }
    }

    for (idx, bind) in def.inputs.iter().enumerate() {
        if let (Some(sources), Some(&new_target)) =
            (ext_in.get(&idx), internal_to_parent.get(&bind.target_node))
        {
            for &src_out in sources {
                snarl.connect(
                    src_out,
                    InPinId {
                        node: new_target,
                        input: bind.target_input,
                    },
                );
            }
        }
    }

    for (idx, bind) in def.outputs.iter().enumerate() {
        if let (Some(targets), Some(&new_src)) =
            (ext_out.get(&idx), internal_to_parent.get(&bind.source_node))
        {
            for &dst_in in targets {
                snarl.connect(
                    OutPinId {
                        node: new_src,
                        output: bind.source_output,
                    },
                    dst_in,
                );
            }
        }
    }

    Ok(inserted)
}
