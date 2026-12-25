use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use eframe::egui::{self, pos2, Rect};
use egui_snarl::{InPinId, NodeId, OutPinId};
use serde_json::{json, Value};

use crate::engine::buffers::read_scalar_field;
use crate::engine::GpuEngine;
use crate::export::heightmap::compute_min_max;
use crate::export::{export_game_pack, ExportSettings};
use crate::graph::node::TerrainNode;
use crate::graph::presets::{build_preset, PresetKind};
use crate::graph::{can_connect, GraphDoc, HistoryStack};
use crate::ui::theme::ThemeMode;
use crate::viewport::camera::OrbitCamera;
use crate::viewport::{ShadingMode, ViewportRenderer, ViewportSettings};

pub struct ToolContext<'a> {
    pub doc: &'a mut GraphDoc,
    pub history: &'a mut HistoryStack,
    pub selected_set: &'a mut HashSet<NodeId>,
    pub active_preset: &'a mut Option<PresetKind>,
    pub engine: &'a mut GpuEngine,
    pub viewport: &'a mut ViewportRenderer,
    pub camera: &'a mut OrbitCamera,
    pub vp_settings: &'a mut ViewportSettings,
    pub last_eval_ms: &'a mut f32,
    pub dirty_eval: &'a mut bool,
    pub status_msg: &'a mut Option<String>,
    pub node_screen_rects: &'a HashMap<NodeId, Rect>,
    pub theme_mode: &'a mut ThemeMode,
    pub is_live_gui: bool,
}

pub struct McpEngineState {
    pub doc: GraphDoc,
    pub history: HistoryStack,
    pub selected_set: HashSet<NodeId>,
    pub active_preset: Option<PresetKind>,
    pub engine: GpuEngine,
    pub viewport: ViewportRenderer,
    pub camera: OrbitCamera,
    pub vp_settings: ViewportSettings,
    pub last_eval_ms: f32,
    pub dirty_eval: bool,
    pub status_msg: Option<String>,
    pub node_screen_rects: HashMap<NodeId, Rect>,
    pub theme_mode: ThemeMode,
}

impl McpEngineState {
    pub fn new() -> Result<Self, String> {
        let mut engine = GpuEngine::new_headless()?;
        let viewport = ViewportRenderer::new(engine.device.clone(), engine.queue.clone());
        let doc = build_preset(PresetKind::AlpinePeaks);
        let mut selected_set = HashSet::new();
        if let Some(s) = doc.selected {
            selected_set.insert(s);
        }
        let eval = engine.evaluate(&doc, doc.preview_res);
        Ok(Self {
            doc,
            history: HistoryStack::default(),
            selected_set,
            active_preset: Some(PresetKind::AlpinePeaks),
            engine,
            viewport,
            camera: OrbitCamera::default(),
            vp_settings: ViewportSettings::default(),
            last_eval_ms: eval.eval_ms,
            dirty_eval: false,
            status_msg: None,
            node_screen_rects: HashMap::new(),
            theme_mode: ThemeMode::Dark,
        })
    }

    pub fn as_context(&mut self) -> ToolContext<'_> {
        ToolContext {
            doc: &mut self.doc,
            history: &mut self.history,
            selected_set: &mut self.selected_set,
            active_preset: &mut self.active_preset,
            engine: &mut self.engine,
            viewport: &mut self.viewport,
            camera: &mut self.camera,
            vp_settings: &mut self.vp_settings,
            last_eval_ms: &mut self.last_eval_ms,
            dirty_eval: &mut self.dirty_eval,
            status_msg: &mut self.status_msg,
            node_screen_rects: &self.node_screen_rects,
            theme_mode: &mut self.theme_mode,
            is_live_gui: false,
        }
    }
}

pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "matgen_status",
            "description": "Inspect current MatGen graph state, preset, resolution, selection, eval timing, and viewport mode.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "matgen_load_preset",
            "description": "Load a built-in terrain preset graph.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {
                        "type": "string",
                        "enum": ["alpine", "canyon", "volcano"],
                        "description": "Preset identifier: alpine, canyon, or volcano"
                    }
                },
                "required": ["preset"]
            }
        },
        {
            "name": "matgen_list_nodes",
            "description": "List all nodes (id, title, position, screen_rect, pins, parameters) and wires in the active graph sheet.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "matgen_add_node",
            "description": "Insert a terrain node by name or shortcode and optionally auto-connect from or to an existing node pin.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "description": "Node name or shortcode (e.g. 'terrace', 'tr', 'perlin', 'pn', 'hydraulic', 'he')" },
                    "pos": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                    "connect_from": {
                        "type": "object",
                        "properties": {
                            "node": { "type": "integer" },
                            "pin": { "type": "integer", "default": 0 }
                        },
                        "required": ["node"]
                    },
                    "connect_to": {
                        "type": "object",
                        "properties": {
                            "node": { "type": "integer" },
                            "pin": { "type": "integer", "default": 0 }
                        },
                        "required": ["node"]
                    }
                },
                "required": ["kind"]
            }
        },
        {
            "name": "matgen_connect",
            "description": "Connect an output pin to a compatible input pin in the active sheet.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "from_node": { "type": "integer" },
                    "from_pin": { "type": "integer", "default": 0 },
                    "to_node": { "type": "integer" },
                    "to_pin": { "type": "integer", "default": 0 }
                },
                "required": ["from_node", "to_node"]
            }
        },
        {
            "name": "matgen_delete_node",
            "description": "Delete a non-Output node by numeric id from the active sheet.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node": { "type": "integer" }
                },
                "required": ["node"]
            }
        },
        {
            "name": "matgen_select_node",
            "description": "Select a node for inspector editing and optionally pin it in the 3D viewport.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node": { "type": "integer" },
                    "inspect": { "type": "boolean", "default": false },
                    "pin": { "type": "integer", "default": 0 }
                },
                "required": ["node"]
            }
        },
        {
            "name": "matgen_set_param",
            "description": "Patch parameters on an existing node (e.g. seed, scale, strength, iterations) and re-evaluate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "node": { "type": "integer" },
                    "patch": { "type": "object", "description": "Map of parameter fields to update on the node" }
                },
                "required": ["node", "patch"]
            }
        },
        {
            "name": "matgen_evaluate",
            "description": "Evaluate the current graph on GPU and return timing plus output heightfield min/max/mean.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "resolution": { "type": "integer", "description": "Optional preview resolution override (e.g. 256, 512, 1024)" }
                }
            }
        },
        {
            "name": "matgen_render_viewport",
            "description": "Render the 3D PBR terrain viewport via wgpu and save a PNG screenshot to the given path.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Output PNG file path" },
                    "width": { "type": "integer", "default": 800 },
                    "height": { "type": "integer", "default": 500 },
                    "shading": { "type": "string", "enum": ["lit", "clay", "mask", "normals"] },
                    "yaw": { "type": "number" },
                    "pitch": { "type": "number" },
                    "distance": { "type": "number" },
                    "water": { "type": "boolean" },
                    "contours": { "type": "boolean" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "matgen_export_pack",
            "description": "Export heightmap/splat/normal/albedo/mesh universal game pack to an output directory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "out_dir": { "type": "string" },
                    "resolution": { "type": "integer", "default": 512 },
                    "export_obj": { "type": "boolean", "default": true },
                    "export_glb": { "type": "boolean", "default": true }
                },
                "required": ["out_dir"]
            }
        },
        {
            "name": "matgen_undo_redo",
            "description": "Perform undo or redo on the graph history stack.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["undo", "redo"] }
                },
                "required": ["action"]
            }
        },
        {
            "name": "matgen_set_theme",
            "description": "Switch the MatGen studio theme between dark and light monochrome modes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "theme": {
                        "type": "string",
                        "enum": ["dark", "light"],
                        "description": "Target theme: dark or light"
                    }
                },
                "required": ["theme"]
            }
        }
    ])
}

fn find_catalog_entry(query: &str) -> Option<crate::graph::node::NodeCatalogEntry> {
    let q = query.trim().to_lowercase();
    TerrainNode::catalog()
        .iter()
        .find(|e| e.shortcode.eq_ignore_ascii_case(&q) || e.name.to_lowercase() == q)
        .or_else(|| {
            TerrainNode::catalog()
                .iter()
                .find(|e| e.name.to_lowercase().contains(&q))
        })
        .copied()
}

fn ensure_evaluated(ctx: &mut ToolContext<'_>) {
    if *ctx.dirty_eval {
        let eval = ctx.engine.evaluate(ctx.doc, ctx.doc.preview_res);
        *ctx.last_eval_ms = eval.eval_ms;
        *ctx.dirty_eval = false;
    }
}

pub fn execute_tool(ctx: &mut ToolContext<'_>, tool: &str, args: &Value) -> Result<Value, String> {
    match tool {
        "matgen_status" => {
            ensure_evaluated(ctx);
            let snarl = ctx.doc.active_snarl();
            Ok(json!({
                "live_gui": ctx.is_live_gui,
                "preset": ctx.active_preset.map(|p| p.label()),
                "active_sheet": ctx.doc.active_sheet,
                "sheet_name": ctx.doc.sheet_name(ctx.doc.active_sheet),
                "sheet_count": ctx.doc.sheet_count(),
                "node_count": snarl.node_ids().count(),
                "wire_count": snarl.wires().count(),
                "selected_node": ctx.doc.selected.map(|n| n.0),
                "inspected": ctx.doc.inspected.map(|(n, p)| json!({ "node": n.0, "pin": p })),
                "preview_res": ctx.doc.preview_res,
                "build_res": ctx.doc.build_res,
                "world_seed": ctx.doc.world_seed,
                "world_bounds": ctx.doc.world_bounds,
                "last_eval_ms": *ctx.last_eval_ms,
                "shading": ctx.vp_settings.shading.label(),
                "theme": ctx.theme_mode.label().to_lowercase(),
                "viewport_size": ctx.viewport.size(),
            }))
        }

        "matgen_load_preset" => {
            let name = args
                .get("preset")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing string field 'preset'".to_string())?;
            let q = name.trim().to_lowercase().replace(['_', '-'], " ");
            let preset = match q.as_str() {
                "alpine" => PresetKind::AlpinePeaks,
                "canyon" => PresetKind::ErodedCanyon,
                "volcano" | "volcanic" => PresetKind::VolcanicCrater,
                "fjord" | "glacier" => PresetKind::GlacialFjord,
                "mars" => PresetKind::MartianCraterHighlands,
                "dunes" | "desert" | "sahara" => PresetKind::SaharaDuneSea,
                "mesa" | "mesas" => PresetKind::RedRockMesas,
                "badlands" => PresetKind::PaintedBadlands,
                _ => PresetKind::all()
                    .iter()
                    .copied()
                    .find(|p| p.label().to_lowercase().replace('&', "and") == q || p.label().to_lowercase() == q)
                    .ok_or_else(|| format!("Unknown preset '{name}'"))?,
            };

            ctx.history.push_discrete(ctx.doc.clone());
            *ctx.doc = build_preset(preset);
            ctx.selected_set.clear();
            if let Some(s) = ctx.doc.selected {
                ctx.selected_set.insert(s);
            }
            *ctx.active_preset = Some(preset);
            ctx.engine.clear_cache();
            *ctx.dirty_eval = true;
            *ctx.status_msg = Some(format!("MCP loaded preset: {}", preset.label()));
            ensure_evaluated(ctx);

            Ok(json!({
                "preset": preset.label(),
                "node_count": ctx.doc.active_snarl().node_ids().count(),
                "eval_ms": *ctx.last_eval_ms,
            }))
        }

        "matgen_list_nodes" => {
            let snarl = ctx.doc.active_snarl();
            let nodes: Vec<Value> = snarl
                .nodes_ids_data()
                .map(|(id, data)| {
                    let screen_rect = ctx.node_screen_rects.get(&id).map(|r| {
                        json!([r.min.x, r.min.y, r.max.x, r.max.y])
                    });
                    let inputs: Vec<Value> = data
                        .value
                        .input_specs()
                        .iter()
                        .enumerate()
                        .map(|(i, s)| json!({ "index": i, "name": s.name, "optional": s.optional, "socket": format!("{:?}", s.socket) }))
                        .collect();
                    let outputs: Vec<Value> = data
                        .value
                        .output_specs()
                        .iter()
                        .enumerate()
                        .map(|(i, s)| json!({ "index": i, "name": s.name, "socket": format!("{:?}", s.socket) }))
                        .collect();
                    let params = serde_json::to_value(&data.value).unwrap_or(Value::Null);
                    json!({
                        "id": id.0,
                        "title": data.value.display_title(),
                        "pos": [data.pos.x, data.pos.y],
                        "screen_rect": screen_rect,
                        "inputs": inputs,
                        "outputs": outputs,
                        "params": params,
                    })
                })
                .collect();
            let wires: Vec<Value> = snarl
                .wires()
                .map(|(out_pin, in_pin)| {
                    json!({
                        "from_node": out_pin.node.0,
                        "from_pin": out_pin.output,
                        "to_node": in_pin.node.0,
                        "to_pin": in_pin.input,
                    })
                })
                .collect();
            Ok(json!({
                "sheet": ctx.doc.active_sheet,
                "nodes": nodes,
                "wires": wires,
            }))
        }

        "matgen_add_node" => {
            let kind = args
                .get("kind")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing string field 'kind'".to_string())?;
            let entry = find_catalog_entry(kind)
                .ok_or_else(|| format!("Unknown node kind or shortcode '{kind}'"))?;

            let before = ctx.doc.clone();
            let new_node = (entry.make)();
            let default_pos = {
                let n = ctx.doc.active_snarl().node_ids().count() as f32;
                pos2(240.0 + (n * 36.0) % 480.0, 120.0 + (n * 28.0) % 240.0)
            };
            let pos = if let Some(arr) = args.get("pos").and_then(|v| v.as_array()) {
                if arr.len() == 2 {
                    pos2(
                        arr[0].as_f64().unwrap_or(default_pos.x as f64) as f32,
                        arr[1].as_f64().unwrap_or(default_pos.y as f64) as f32,
                    )
                } else {
                    default_pos
                }
            } else {
                default_pos
            };

            let snarl = ctx.doc.active_snarl_mut();
            let new_id = snarl.insert_node(pos, new_node);

            let mut connected = Vec::new();
            if let Some(cf) = args.get("connect_from") {
                let src_node = NodeId(
                    cf.get("node")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| "connect_from.node must be integer".to_string())?
                        as usize,
                );
                let src_pin = cf.get("pin").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let out_pin = OutPinId {
                    node: src_node,
                    output: src_pin,
                };
                if let Some(out_sock) = snarl
                    .get_node(src_node)
                    .and_then(|n| n.output_specs().get(src_pin).map(|s| s.socket))
                {
                    if let Some(in_idx) = snarl.get_node(new_id).and_then(|n| {
                        n.input_specs()
                            .iter()
                            .position(|s| out_sock.is_compatible_with(s.socket))
                    }) {
                        let in_pin = InPinId {
                            node: new_id,
                            input: in_idx,
                        };
                        if can_connect(snarl, out_pin, in_pin) {
                            snarl.connect(out_pin, in_pin);
                            connected.push(json!({
                                "from_node": out_pin.node.0,
                                "from_pin": out_pin.output,
                                "to_node": in_pin.node.0,
                                "to_pin": in_pin.input,
                            }));
                        }
                    }
                }
            }

            if let Some(ct) = args.get("connect_to") {
                let dst_node = NodeId(
                    ct.get("node")
                        .and_then(|v| v.as_u64())
                        .ok_or_else(|| "connect_to.node must be integer".to_string())?
                        as usize,
                );
                let dst_pin = ct.get("pin").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let in_pin = InPinId {
                    node: dst_node,
                    input: dst_pin,
                };
                if let Some(in_sock) = snarl
                    .get_node(dst_node)
                    .and_then(|n| n.input_specs().get(dst_pin).map(|s| s.socket))
                {
                    if let Some(out_idx) = snarl.get_node(new_id).and_then(|n| {
                        n.output_specs()
                            .iter()
                            .position(|s| s.socket.is_compatible_with(in_sock))
                    }) {
                        let out_pin = OutPinId {
                            node: new_id,
                            output: out_idx,
                        };
                        if can_connect(snarl, out_pin, in_pin) {
                            snarl.drop_inputs(in_pin);
                            snarl.connect(out_pin, in_pin);
                            connected.push(json!({
                                "from_node": out_pin.node.0,
                                "from_pin": out_pin.output,
                                "to_node": in_pin.node.0,
                                "to_pin": in_pin.input,
                            }));
                        }
                    }
                }
            }

            ctx.history.push_discrete(before);
            ctx.selected_set.clear();
            ctx.selected_set.insert(new_id);
            ctx.doc.selected = Some(new_id);
            *ctx.dirty_eval = true;
            *ctx.status_msg = Some(format!("Added {} (#{})", entry.name, new_id.0));
            ensure_evaluated(ctx);

            Ok(json!({
                "id": new_id.0,
                "name": entry.name,
                "shortcode": entry.shortcode,
                "pos": [pos.x, pos.y],
                "connected": connected,
                "eval_ms": *ctx.last_eval_ms,
            }))
        }

        "matgen_connect" => {
            let from_node = NodeId(
                args.get("from_node")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "Missing from_node".to_string())? as usize,
            );
            let from_pin = args.get("from_pin").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let to_node = NodeId(
                args.get("to_node")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "Missing to_node".to_string())? as usize,
            );
            let to_pin = args.get("to_pin").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

            let out_id = OutPinId {
                node: from_node,
                output: from_pin,
            };
            let in_id = InPinId {
                node: to_node,
                input: to_pin,
            };

            let before = ctx.doc.clone();
            let snarl = ctx.doc.active_snarl_mut();
            if !can_connect(snarl, out_id, in_id) {
                return Err("Pins cannot be connected (missing pin, socket mismatch, or cycle)".to_string());
            }
            snarl.drop_inputs(in_id);
            snarl.connect(out_id, in_id);
            ctx.history.push_discrete(before);
            *ctx.dirty_eval = true;
            ensure_evaluated(ctx);
            Ok(json!({ "connected": true, "eval_ms": *ctx.last_eval_ms }))
        }

        "matgen_delete_node" => {
            let id = NodeId(
                args.get("node")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "Missing node id".to_string())? as usize,
            );
            let snarl = ctx.doc.active_snarl();
            if snarl.get_node(id).is_none() {
                return Err(format!("Node {} not found", id.0));
            }

            let before = ctx.doc.clone();
            if ctx.doc.selected == Some(id) {
                ctx.doc.selected = None;
            }
            ctx.selected_set.remove(&id);
            if ctx.doc.inspected_sheet == ctx.doc.active_sheet
                && ctx.doc.inspected.map(|(n, _)| n == id).unwrap_or(false)
            {
                ctx.doc.inspected = None;
            }
            ctx.doc.active_snarl_mut().remove_node(id);
            ctx.history.push_discrete(before);
            *ctx.dirty_eval = true;
            ensure_evaluated(ctx);
            Ok(json!({ "deleted": id.0, "eval_ms": *ctx.last_eval_ms }))
        }

        "matgen_select_node" => {
            let id = NodeId(
                args.get("node")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "Missing node id".to_string())? as usize,
            );
            let title = ctx
                .doc
                .active_snarl()
                .get_node(id)
                .ok_or_else(|| format!("Node {} not found", id.0))?
                .display_title();

            ctx.selected_set.clear();
            ctx.selected_set.insert(id);
            ctx.doc.selected = Some(id);
            if args.get("inspect").and_then(|v| v.as_bool()).unwrap_or(false) {
                let pin = args.get("pin").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                ctx.doc.inspected_sheet = ctx.doc.active_sheet;
                ctx.doc.inspected = Some((id, pin));
                *ctx.dirty_eval = true;
                ensure_evaluated(ctx);
            }
            Ok(json!({
                "selected": id.0,
                "title": title,
                "inspected": ctx.doc.inspected.map(|(n, p)| json!({ "node": n.0, "pin": p })),
            }))
        }

        "matgen_set_param" => {
            let id = NodeId(
                args.get("node")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "Missing node id".to_string())? as usize,
            );
            let patch = args
                .get("patch")
                .and_then(|v| v.as_object())
                .ok_or_else(|| "Missing object field 'patch'".to_string())?;

            let current = ctx
                .doc
                .active_snarl()
                .get_node(id)
                .ok_or_else(|| format!("Node {} not found", id.0))?
                .clone();

            let mut val = serde_json::to_value(&current)
                .map_err(|e| format!("Serialize node error: {e}"))?;
            let variant_map = val
                .as_object_mut()
                .and_then(|root| root.values_mut().next())
                .and_then(|inner| inner.as_object_mut())
                .ok_or_else(|| "Node has no editable parameter object".to_string())?;

            for (k, v) in patch {
                if !variant_map.contains_key(k) {
                    return Err(format!("Unknown parameter '{k}' on {}", current.display_title()));
                }
                variant_map.insert(k.clone(), v.clone());
            }

            let updated: TerrainNode = serde_json::from_value(val)
                .map_err(|e| format!("Invalid parameter value: {e}"))?;

            let before = ctx.doc.clone();
            if let Some(slot) = ctx.doc.active_snarl_mut().get_node_mut(id) {
                *slot = updated;
            }
            ctx.history.push_discrete(before);
            *ctx.dirty_eval = true;
            ensure_evaluated(ctx);

            let params = serde_json::to_value(
                ctx.doc.active_snarl().get_node(id).unwrap(),
            )
            .unwrap_or(Value::Null);
            Ok(json!({ "id": id.0, "params": params, "eval_ms": *ctx.last_eval_ms }))
        }

        "matgen_evaluate" => {
            if let Some(res) = args.get("resolution").and_then(|v| v.as_u64()) {
                let r = (res as u32).clamp(128, 4096);
                if ctx.doc.preview_res != r {
                    ctx.doc.preview_res = r;
                    ctx.engine.clear_cache();
                }
            }
            let eval = ctx.engine.evaluate(ctx.doc, ctx.doc.preview_res);
            *ctx.last_eval_ms = eval.eval_ms;
            *ctx.dirty_eval = false;

            let (out_h, out_c, _) = ctx.engine.get_output_node_fields(ctx.doc);
            let stats = out_h.as_ref().map(|f| {
                let vals = read_scalar_field(&ctx.engine.device, &ctx.engine.queue, f);
                let (min_v, max_v) = compute_min_max(&vals);
                let mean = if vals.is_empty() {
                    0.0
                } else {
                    vals.iter().sum::<f32>() / (vals.len() as f32)
                };
                json!({ "width": f.width, "height": f.height, "min": min_v, "max": max_v, "mean": mean })
            });
            Ok(json!({
                "resolution": ctx.doc.preview_res,
                "eval_ms": eval.eval_ms,
                "cache_hits": eval.cache_hits,
                "nodes_dispatched": eval.nodes_dispatched,
                "has_color": out_c.is_some(),
                "height_stats": stats,
            }))
        }

        "matgen_render_viewport" => {
            let path_str = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing string field 'path'".to_string())?;
            if let Some(s) = args.get("shading").and_then(|v| v.as_str()) {
                ctx.vp_settings.shading = match s {
                    "clay" => ShadingMode::Clay,
                    "mask" => ShadingMode::MaskHeatmap,
                    "normals" => ShadingMode::Normals,
                    "albedo" => ShadingMode::MacroAlbedo,
                    "wireframe" => ShadingMode::Wireframe,
                    "2d" | "topdown" => ShadingMode::TopDown2D,
                    _ => ShadingMode::LitPbr,
                };
            }
            if let Some(v) = args.get("yaw").and_then(|v| v.as_f64()) {
                ctx.camera.yaw = v as f32;
            }
            if let Some(v) = args.get("pitch").and_then(|v| v.as_f64()) {
                ctx.camera.pitch = (v as f32).clamp(0.08, 1.48);
            }
            if let Some(v) = args.get("distance").and_then(|v| v.as_f64()) {
                ctx.camera.distance = (v as f32).clamp(0.6, 8.0);
            }
            if let Some(v) = args.get("water").and_then(|v| v.as_bool()) {
                ctx.vp_settings.water_enabled = v;
            }
            if let Some(v) = args.get("contours").and_then(|v| v.as_bool()) {
                ctx.vp_settings.contours = v;
            }

            if !ctx.is_live_gui {
                let w = args.get("width").and_then(|v| v.as_u64()).unwrap_or(800) as u32;
                let h = args.get("height").and_then(|v| v.as_u64()).unwrap_or(500) as u32;
                ctx.viewport.resize_headless([w, h]);
            }

            ensure_evaluated(ctx);
            let (insp_h, insp_c, insp_m, label) = ctx.engine.resolve_inspected_fields(ctx.doc);
            let dummy_s = ctx.engine.dummy_scalar_field(ctx.doc.preview_res);
            let dummy_c = ctx.engine.dummy_color_field(ctx.doc.preview_res);
            let h_field = insp_h.as_ref().unwrap_or(&dummy_s);

            ctx.viewport.render(
                ctx.camera,
                ctx.vp_settings,
                h_field,
                insp_c.as_ref(),
                insp_m.as_ref(),
                &dummy_s,
                &dummy_c,
            );
            let size = ctx.viewport.save_png(&PathBuf::from(path_str))?;
            Ok(json!({
                "path": path_str,
                "size": size,
                "source": label,
                "shading": ctx.vp_settings.shading.label(),
            }))
        }

        "matgen_export_pack" => {
            let out_dir = args
                .get("out_dir")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing string field 'out_dir'".to_string())?;
            let mut settings = ExportSettings::default();
            settings.resolution = args
                .get("resolution")
                .and_then(|v| v.as_u64())
                .unwrap_or(512) as u32;
            settings.export_obj = args
                .get("export_obj")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            settings.export_glb = args
                .get("export_glb")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);

            let report = export_game_pack(ctx.engine, ctx.doc, &PathBuf::from(out_dir), &settings)?;
            ctx.engine.clear_cache();
            *ctx.dirty_eval = true;
            ensure_evaluated(ctx);
            Ok(json!({
                "output_dir": report.output_dir,
                "files": report.files_written,
                "eval_ms": report.eval_ms,
            }))
        }

        "matgen_undo_redo" => {
            let action = args
                .get("action")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing string field 'action'".to_string())?;
            let applied = match action {
                "undo" => ctx.history.undo(ctx.doc),
                "redo" => ctx.history.redo(ctx.doc),
                other => return Err(format!("Expected 'undo' or 'redo', got '{other}'")),
            };
            if applied {
                ctx.selected_set.clear();
                if let Some(s) = ctx.doc.selected {
                    ctx.selected_set.insert(s);
                }
                *ctx.dirty_eval = true;
                ensure_evaluated(ctx);
            }
            Ok(json!({
                "action": action,
                "applied": applied,
                "node_count": ctx.doc.active_snarl().node_ids().count(),
            }))
        }

        "matgen_set_theme" => {
            let theme_str = args
                .get("theme")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing string field 'theme'".to_string())?;
            let mode = match theme_str.trim().to_lowercase().as_str() {
                "dark" => ThemeMode::Dark,
                "light" => ThemeMode::Light,
                other => return Err(format!("Expected 'dark' or 'light', got '{other}'")),
            };
            *ctx.theme_mode = mode;
            ctx.vp_settings.light_mode = mode == ThemeMode::Light;
            Ok(json!({
                "theme": mode.label().to_lowercase(),
                "light_mode": ctx.vp_settings.light_mode,
            }))
        }

        _ => Err(format!("Unknown MCP tool '{tool}'")),
    }
}

pub fn handle_jsonrpc_message<F>(msg: &Value, mut call_tool: F) -> Option<Value>
where
    F: FnMut(&str, &Value) -> Result<Value, String>,
{
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");

    // Notifications have no id and expect no reply.
    if id.is_none() && method.starts_with("notifications/") {
        return None;
    }

    let req_id = id.unwrap_or(Value::Null);
    let response = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "orogenax",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        }),
        "ping" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {}
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": tool_definitions()
            }
        }),
        "tools/call" => {
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let tool_args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match call_tool(tool_name, &tool_args) {
                Ok(val) => {
                    let text = serde_json::to_string_pretty(&val).unwrap_or_default();
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": text }],
                            "isError": false
                        }
                    })
                }
                Err(err) => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{ "type": "text", "text": err }],
                        "isError": true
                    }
                }),
            }
        }
        other => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {other}")
            }
        }),
    };
    Some(response)
}

pub fn handle_jsonrpc_headless(state: &mut McpEngineState, msg: &Value) -> Option<Value> {
    handle_jsonrpc_message(msg, |tool, args| {
        let mut ctx = state.as_context();
        execute_tool(&mut ctx, tool, args)
    })
}

pub fn proxy_rpc_call(port: u16, tool: &str, args: &Value) -> Result<Value, String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("Failed to connect to live MatGen on 127.0.0.1:{port}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .ok();
    let payload = serde_json::to_string(&json!({ "tool": tool, "args": args }))
        .map_err(|e| format!("Encode RPC payload failed: {e}"))?;
    let req = format!(
        "POST /rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Write RPC request failed: {e}"))?;

    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| format!("Read RPC response failed: {e}"))?;
    let (_, body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| "Malformed HTTP response from MatGen control server".to_string())?;
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| format!("Parse RPC JSON response failed: {e}"))?;
    if parsed.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
        Ok(parsed.get("result").cloned().unwrap_or(Value::Null))
    } else {
        Err(parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Unknown live GUI error")
            .to_string())
    }
}

pub fn run_mcp_stdio(control_port: Option<u16>) -> Result<(), String> {
    let mut headless = if control_port.is_none() {
        Some(McpEngineState::new()?)
    } else {
        None
    };

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                let _ = writeln!(out, "{err_resp}");
                let _ = out.flush();
                continue;
            }
        };

        let reply = if let Some(port) = control_port {
            handle_jsonrpc_message(&msg, |tool, args| proxy_rpc_call(port, tool, args))
        } else {
            let state = headless.as_mut().expect("headless state missing");
            handle_jsonrpc_headless(state, &msg)
        };

        if let Some(resp) = reply {
            writeln!(out, "{resp}").map_err(|e| format!("stdout write error: {e}"))?;
            out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
        }
    }
    Ok(())
}

pub struct ControlRequest {
    pub tool: String,
    pub args: Value,
    pub reply: mpsc::Sender<Result<Value, String>>,
}

pub struct ControlBridge {
    pub rx: mpsc::Receiver<ControlRequest>,
    pub repaint_ctx: Arc<Mutex<Option<egui::Context>>>,
    pub port: u16,
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &Value) {
    let json_str = serde_json::to_string(body).unwrap_or_else(|_| "{}".to_string());
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        json_str.len(),
        json_str
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn start_control_server(port: u16) -> Result<ControlBridge, String> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("Failed to bind control server on 127.0.0.1:{port}: {e}"))?;
    let (tx, rx) = mpsc::channel::<ControlRequest>();
    let repaint_ctx: Arc<Mutex<Option<egui::Context>>> = Arc::new(Mutex::new(None));
    let repaint_ref = repaint_ctx.clone();

    std::thread::Builder::new()
        .name("matgen-control-http".to_string())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                let tx_req = tx.clone();
                let repaint = repaint_ref.clone();
                std::thread::spawn(move || handle_http_conn(stream, &tx_req, &repaint));
            }
        })
        .map_err(|e| format!("Failed to spawn control server thread: {e}"))?;

    Ok(ControlBridge {
        rx,
        repaint_ctx,
        port,
    })
}

fn handle_http_conn(
    stream: TcpStream,
    tx: &mpsc::Sender<ControlRequest>,
    repaint_ctx: &Arc<Mutex<Option<egui::Context>>>,
) {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }

    let mut content_len: usize = 0;
    loop {
        let mut hline = String::new();
        if reader.read_line(&mut hline).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = hline.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_len = val.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_len.min(1024 * 1024)];
    if !body.is_empty() && reader.read_exact(&mut body).is_err() {
        let mut stream = reader.into_inner();
        write_http_json(
            &mut stream,
            "400 Bad Request",
            &json!({ "ok": false, "error": "Truncated HTTP request body" }),
        );
        return;
    }
    let mut stream = reader.into_inner();

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    let method = parts.first().copied().unwrap_or("");
    let path = parts.get(1).copied().unwrap_or("");

    if method == "GET" && path == "/health" {
        write_http_json(&mut stream, "200 OK", &json!({ "ok": true, "app": "orogenax" }));
        return;
    }

    if method != "POST" || path != "/rpc" {
        write_http_json(
            &mut stream,
            "404 Not Found",
            &json!({ "ok": false, "error": "Use GET /health or POST /rpc" }),
        );
        return;
    }

    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            write_http_json(
                &mut stream,
                "400 Bad Request",
                &json!({ "ok": false, "error": format!("Invalid JSON body: {e}") }),
            );
            return;
        }
    };

    let tool = match parsed.get("tool").and_then(|v| v.as_str()) {
        Some(t) => t.to_string(),
        None => {
            write_http_json(
                &mut stream,
                "400 Bad Request",
                &json!({ "ok": false, "error": "Missing string field 'tool'" }),
            );
            return;
        }
    };
    let args = parsed.get("args").cloned().unwrap_or_else(|| json!({}));

    let (reply_tx, reply_rx) = mpsc::channel();
    if tx
        .send(ControlRequest {
            tool,
            args,
            reply: reply_tx,
        })
        .is_err()
    {
        write_http_json(
            &mut stream,
            "503 Service Unavailable",
            &json!({ "ok": false, "error": "MatGen UI loop is closed" }),
        );
        return;
    }

    if let Ok(guard) = repaint_ctx.lock() {
        if let Some(ctx) = guard.as_ref() {
            ctx.request_repaint();
        }
    }

    match reply_rx.recv_timeout(Duration::from_secs(30)) {
        Ok(Ok(res)) => write_http_json(&mut stream, "200 OK", &json!({ "ok": true, "result": res })),
        Ok(Err(err)) => {
            write_http_json(&mut stream, "200 OK", &json!({ "ok": false, "error": err }))
        }
        Err(_) => write_http_json(
            &mut stream,
            "504 Gateway Timeout",
            &json!({ "ok": false, "error": "Timed out waiting for UI frame" }),
        ),
    }
}
