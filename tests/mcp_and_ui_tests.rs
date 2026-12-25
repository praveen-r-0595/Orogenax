use std::collections::{HashMap, HashSet};

use eframe::egui::{self, pos2, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use egui_snarl::ui::{SnarlStyle, SnarlWidget};
use egui_snarl::{InPinId, NodeId, OutPinId};
use serde_json::{json, Value};

use orogenax::app::{build_dock_layout, default_dock_state, LayoutPreset, StudioTab};
use orogenax::graph::node::TerrainNode;
use orogenax::graph::presets::{build_preset, PresetKind};
use orogenax::graph::viewer::{show_snarl_with_marquee, SnarlCanvasState, TerrainSnarlViewer};
use orogenax::mcp::{handle_jsonrpc_headless, McpEngineState};
use orogenax::ui::chrome::{self, ChromeState};
use orogenax::ui::inspector::{show_inspector, show_preview_pane, Preview2D};
use orogenax::ui::library::{show_node_library, NodeLibraryState};
use orogenax::ui::theme::{self, ThemeMode};
use orogenax::ui::viewport_bar::show_viewport_bar;
use orogenax::viewport::camera::OrbitCamera;
use orogenax::viewport::ViewportSettings;

fn run_snarl_frame(
    ctx: &egui::Context,
    raw: RawInput,
    doc: &mut orogenax::graph::GraphDoc,
    selected_set: &mut HashSet<NodeId>,
    node_rects: &mut HashMap<NodeId, Rect>,
    out_pins: &mut HashMap<OutPinId, Pos2>,
) -> bool {
    let mut dropped_shown = false;
    let mut graph_changed = false;
    let mut expand_req = None;
    let mut save_macro_req = None;
    let style = SnarlStyle::new();

    let mut out = ctx.run_ui(raw, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let mut viewer = TerrainSnarlViewer {
                selected: &mut doc.selected,
                selected_set,
                active_sheet: doc.active_sheet,
                inspected: &mut doc.inspected,
                inspected_sheet: &mut doc.inspected_sheet,
                graph_changed: &mut graph_changed,
                expand_requested: &mut expand_req,
                save_macro_requested: &mut save_macro_req,
                node_screen_rects: node_rects,
                out_pin_screen_pos: out_pins,
                in_pin_screen_pos: None,
                dropped_wire_menu_shown: &mut dropped_shown,
                context_menu_screen_pos: None,
                dropped_wire_screen_pos: None,
                lock_transform: None,
                to_global: egui::emath::TSTransform::IDENTITY,
                crisp_scale: 1.0,
                dark_mode: true,
                palette: theme::palette(ThemeMode::Dark),
                overlays: None,
            };
            SnarlWidget::new()
                .id_salt(("test-snarl", doc.active_sheet))
                .style(style)
                .show(&mut doc.snarl, &mut viewer, ui);
        });
    });
    out.textures_delta.clear();
    dropped_shown
}

fn base_input(time: f64, events: Vec<egui::Event>) -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), Vec2::new(1400.0, 800.0))),
        time: Some(time),
        events,
        ..Default::default()
    }
}

#[test]
fn test_dropped_wire_menu_egui_headless() {
    let ctx = egui::Context::default();
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    let initial_count = doc.snarl.node_ids().count();
    let mountain_id = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Mountain { .. }))
        .map(|(id, _)| id)
        .expect("Mountain node in AlpinePeaks");

    let mut selected_set = HashSet::new();
    let mut node_rects = HashMap::new();
    let mut out_pins = HashMap::new();

    // Warmup frames so SnarlWidget layout & out_pins settle
    for i in 0..3 {
        run_snarl_frame(
            &ctx,
            base_input(i as f64 * 0.05, vec![]),
            &mut doc,
            &mut selected_set,
            &mut node_rects,
            &mut out_pins,
        );
    }

    let mountain_rect = *node_rects
        .get(&mountain_id)
        .expect("Mountain node rect recorded");
    let pin_pos = *out_pins
        .get(&OutPinId {
            node: mountain_id,
            output: 0,
        })
        .expect("Mountain output pin screen pos recorded");
    // Empty canvas area below the graph nodes so snarl_resp is hovered
    let drop_pos = pos2(550.0, 520.0);
    assert!(
        node_rects.values().all(|r| !r.contains(drop_pos)),
        "drop_pos {drop_pos:?} must be outside all node rects (mountain={mountain_rect:?})"
    );

    // Move to pin
    run_snarl_frame(
        &ctx,
        base_input(0.20, vec![egui::Event::PointerMoved(pin_pos)]),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
    );
    // Press LMB on pin
    run_snarl_frame(
        &ctx,
        base_input(
            0.25,
            vec![egui::Event::PointerButton {
                pos: pin_pos,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
    );
    // Drag wire to empty space
    run_snarl_frame(
        &ctx,
        base_input(0.30, vec![egui::Event::PointerMoved(drop_pos)]),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
    );
    // Release wire in empty space
    let shown_on_release = run_snarl_frame(
        &ctx,
        base_input(
            0.35,
            vec![egui::Event::PointerButton {
                pos: drop_pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
    );
    let shown_next = run_snarl_frame(
        &ctx,
        base_input(0.40, vec![]),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
    );
    assert!(
        shown_on_release || shown_next,
        "Dropped-wire popup menu must open when wire is released on empty canvas"
    );

    // Type "terrace" into the popup search box, then press Enter on next frame
    let shown_after_text = run_snarl_frame(
        &ctx,
        base_input(0.45, vec![egui::Event::Text("terrace".to_string())]),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
    );
    assert!(
        shown_after_text,
        "Dropped-wire popup must stay open while typing filter query"
    );

    run_snarl_frame(
        &ctx,
        base_input(
            0.50,
            vec![egui::Event::Key {
                key: Key::Enter,
                physical_key: Some(Key::Enter),
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
    );
    // Give one extra frame if Enter selection happened during context menu pass
    run_snarl_frame(
        &ctx,
        base_input(0.55, vec![]),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
    );

    assert_eq!(
        doc.snarl.node_ids().count(),
        initial_count + 1,
        "Confirming 'terrace' in dropped-wire menu should insert a new node"
    );

    let new_id = doc.selected.expect("Newly dropped node should be selected");
    assert!(
        matches!(doc.snarl.get_node(new_id), Some(TerrainNode::Terrace { .. })),
        "Newly created node should be Terrace"
    );

    let connected = doc.snarl.wires().any(|(out_pin, in_pin)| {
        out_pin == OutPinId { node: mountain_id, output: 0 }
            && in_pin == InPinId { node: new_id, input: 0 }
    });
    assert!(
        connected,
        "Wire must auto-connect Mountain.Height -> new Terrace.In"
    );
}

#[test]
fn test_node_selection_and_inspector_seed_headless() {
    let ctx = egui::Context::default();
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    let perlin_id = doc.snarl.insert_node(pos2(20.0, 320.0), TerrainNode::default_perlin());
    doc.selected = None;

    let mut selected_set = HashSet::new();
    let mut node_rects = HashMap::new();
    let mut out_pins = HashMap::new();
    let mut preview = Preview2D::default();

    let draw_sel_frame = |raw: RawInput,
                          doc: &mut orogenax::graph::GraphDoc,
                          selected_set: &mut HashSet<NodeId>,
                          node_rects: &mut HashMap<NodeId, Rect>,
                          out_pins: &mut HashMap<OutPinId, Pos2>,
                          preview: &Preview2D| {
        let portals = doc.all_portal_out_names();
        let mut graph_changed = false;
        let mut expand_req = None;
        let mut save_macro_req = None;
        let mut dropped_shown = false;
        let mut out = ctx.run_ui(raw, |ui| {
            egui::Panel::right("test-inspector").show(ui, |ui| {
                let sel_id = doc.selected;
                let sel_node = sel_id.and_then(|id| doc.snarl.get_node_mut(id));
                let _ = show_inspector(ui, sel_id, sel_node, &portals, None, preview);
            });
            egui::CentralPanel::default().show(ui, |ui| {
                let mut viewer = TerrainSnarlViewer {
                    selected: &mut doc.selected,
                    selected_set,
                    active_sheet: doc.active_sheet,
                    inspected: &mut doc.inspected,
                    inspected_sheet: &mut doc.inspected_sheet,
                    graph_changed: &mut graph_changed,
                    expand_requested: &mut expand_req,
                    save_macro_requested: &mut save_macro_req,
                    node_screen_rects: node_rects,
                    out_pin_screen_pos: out_pins,
                    in_pin_screen_pos: None,
                    dropped_wire_menu_shown: &mut dropped_shown,
                    context_menu_screen_pos: None,
                    dropped_wire_screen_pos: None,
                    lock_transform: None,
                    to_global: egui::emath::TSTransform::IDENTITY,
                    crisp_scale: 1.0,
                    dark_mode: true,
                    palette: theme::palette(ThemeMode::Dark),
                    overlays: None,
                };
                SnarlWidget::new()
                    .id_salt(("test-sel", doc.active_sheet))
                    .show(&mut doc.snarl, &mut viewer, ui);
            });
        });
        out.textures_delta.clear();
    };

    for i in 0..3 {
        draw_sel_frame(
            base_input(i as f64 * 0.05, vec![]),
            &mut doc,
            &mut selected_set,
            &mut node_rects,
            &mut out_pins,
            &preview,
        );
    }

    let perlin_rect = *node_rects
        .get(&perlin_id)
        .expect("Perlin node screen rect recorded");
    let click_pos = perlin_rect.center();

    draw_sel_frame(
        base_input(
            0.2,
            vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        ),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
        &preview,
    );

    assert_eq!(doc.selected, Some(perlin_id));

    // Confirm Perlin inspector renders without error after selection
    preview.source_label = "Perlin".to_string();
    draw_sel_frame(
        base_input(0.25, vec![]),
        &mut doc,
        &mut selected_set,
        &mut node_rects,
        &mut out_pins,
        &preview,
    );
}

#[test]
fn test_mcp_jsonrpc_protocol_and_render_png() {
    let mut state = McpEngineState::new().expect("Headless MCP engine state required");

    let init_resp = handle_jsonrpc_headless(
        &mut state,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        }),
    )
    .expect("initialize returns response");
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "orogenax");

    let notif_resp = handle_jsonrpc_headless(
        &mut state,
        &json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
    );
    assert!(notif_resp.is_none());

    let tools_resp = handle_jsonrpc_headless(
        &mut state,
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    )
    .unwrap();
    let tools = tools_resp["result"]["tools"].as_array().unwrap();
    assert!(tools.len() >= 10);

    let parse_tool_json = |resp: Value| -> Value {
        assert_eq!(resp["result"]["isError"], false, "Tool returned error: {resp}");
        let txt = resp["result"]["content"][0]["text"].as_str().unwrap();
        serde_json::from_str(txt).unwrap()
    };

    // Load canyon preset
    let load_res = parse_tool_json(
        handle_jsonrpc_headless(
            &mut state,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "matgen_load_preset", "arguments": { "preset": "canyon" } }
            }),
        )
        .unwrap(),
    );
    assert_eq!(load_res["preset"], "Eroded Canyon");

    // List nodes & find a heightfield source
    let list_res = parse_tool_json(
        handle_jsonrpc_headless(
            &mut state,
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "matgen_list_nodes", "arguments": {} }
            }),
        )
        .unwrap(),
    );
    let first_node_id = list_res["nodes"][0]["id"].as_u64().unwrap();

    // Update seed on first primitive node if it has seed, else add a Perlin node and patch seed
    let add_perlin = parse_tool_json(
        handle_jsonrpc_headless(
            &mut state,
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "matgen_add_node",
                    "arguments": { "kind": "perlin", "pos": [120.0, 420.0] }
                }
            }),
        )
        .unwrap(),
    );
    let perlin_id = add_perlin["id"].as_u64().unwrap();

    let patch_res = parse_tool_json(
        handle_jsonrpc_headless(
            &mut state,
            &json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "matgen_set_param",
                    "arguments": { "node": perlin_id, "patch": { "seed": 999, "scale": 4.2 } }
                }
            }),
        )
        .unwrap(),
    );
    assert_eq!(patch_res["params"]["Perlin"]["seed"], 999);

    // Add connected Terrace node mirroring dropped wire
    let add_terrace = parse_tool_json(
        handle_jsonrpc_headless(
            &mut state,
            &json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "matgen_add_node",
                    "arguments": {
                        "kind": "terrace",
                        "connect_from": { "node": first_node_id, "pin": 0 }
                    }
                }
            }),
        )
        .unwrap(),
    );
    assert_eq!(add_terrace["connected"].as_array().unwrap().len(), 1);

    // Evaluate
    let eval_res = parse_tool_json(
        handle_jsonrpc_headless(
            &mut state,
            &json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": { "name": "matgen_evaluate", "arguments": { "resolution": 256 } }
            }),
        )
        .unwrap(),
    );
    assert!(eval_res["height_stats"]["max"].as_f64().unwrap() > 0.05);

    // Render 3D PBR viewport to PNG
    let tmp_dir = std::env::temp_dir().join("matgen_mcp_render_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let png_path = tmp_dir.join("viewport.png");

    let render_res = parse_tool_json(
        handle_jsonrpc_headless(
            &mut state,
            &json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "matgen_render_viewport",
                    "arguments": {
                        "path": png_path.to_string_lossy(),
                        "width": 512,
                        "height": 320,
                        "shading": "lit"
                    }
                }
            }),
        )
        .unwrap(),
    );
    assert_eq!(render_res["size"], json!([512, 320]));

    let img = image::open(&png_path).expect("Viewport PNG must load").to_rgb8();
    assert_eq!(img.dimensions(), (512, 320));
    let min_luma = img.pixels().map(|p| p[0].min(p[1]).min(p[2])).min().unwrap();
    let max_luma = img.pixels().map(|p| p[0].max(p[1]).max(p[2])).max().unwrap();
    assert!(
        max_luma > min_luma + 30,
        "Rendered terrain screenshot must have visible contrast ({min_luma}..{max_luma})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_marquee_drag_select_and_delete_output() {
    let ctx = egui::Context::default();
    theme::apply_modern_theme(&ctx);
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    let mountain_id = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Mountain { .. }))
        .map(|(id, _)| id)
        .unwrap();
    let ridged_id = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Ridged { .. }))
        .map(|(id, _)| id)
        .unwrap();

    let mut selected_set = HashSet::new();
    let mut canvas = SnarlCanvasState::default();
    let style = theme::snarl_style(ThemeMode::Dark);

    let run_marquee_frame = |raw: RawInput,
                             doc: &mut orogenax::graph::GraphDoc,
                             selected_set: &mut HashSet<NodeId>,
                             canvas: &mut SnarlCanvasState| {
        let mut graph_changed = false;
        let mut expand_req = None;
        let mut save_macro_req = None;
        let mut out = ctx.run_ui(raw, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                show_snarl_with_marquee(
                    ui,
                    &mut doc.snarl,
                    &style,
                    "test-marquee",
                    &mut doc.selected,
                    selected_set,
                    0,
                    &mut doc.inspected,
                    &mut doc.inspected_sheet,
                    canvas,
                    &mut graph_changed,
                    &mut expand_req,
                    &mut save_macro_req,
                    None,
                );
            });
        });
        out.textures_delta.clear();
    };

    for i in 0..3 {
        run_marquee_frame(
            base_input(i as f64 * 0.05, vec![]),
            &mut doc,
            &mut selected_set,
            &mut canvas,
        );
    }

    let r_mount = canvas.node_screen_rects[&mountain_id];
    let r_ridged = canvas.node_screen_rects[&ridged_id];
    let initial_transform = canvas.last_transform;

    // Pick empty corner above Mountain and drag across both Mountain and Ridged
    let start_pos = pos2(r_mount.min.x - 30.0, r_mount.min.y - 30.0);
    let end_pos = pos2(
        r_mount.max.x.max(r_ridged.max.x) + 10.0,
        r_ridged.max.y + 10.0,
    );
    assert!(
        canvas
            .node_screen_rects
            .values()
            .all(|r| !r.expand(10.0).contains(start_pos)),
        "Start pos {start_pos:?} must be on empty canvas"
    );

    run_marquee_frame(
        base_input(0.20, vec![egui::Event::PointerMoved(start_pos)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_marquee_frame(
        base_input(
            0.25,
            vec![egui::Event::PointerButton {
                pos: start_pos,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_marquee_frame(
        base_input(0.30, vec![egui::Event::PointerMoved(end_pos)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_marquee_frame(
        base_input(
            0.35,
            vec![egui::Event::PointerButton {
                pos: end_pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );

    assert!(
        selected_set.contains(&mountain_id) && selected_set.contains(&ridged_id),
        "Marquee drag must select both Mountain and Ridged (selected: {selected_set:?})"
    );
    assert!(
        (canvas.last_transform.translation - initial_transform.translation).length() < 1e-2,
        "Canvas must NOT pan during empty-space marquee box selection"
    );

    // Output node deletion & undo via MCP state
    let mut state = McpEngineState::new().expect("Headless MCP state");
    let out_id = state
        .doc
        .find_output_node()
        .expect("Output node present initially")
        .0;
    let del_resp = handle_jsonrpc_headless(
        &mut state,
        &json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": { "name": "matgen_delete_node", "arguments": { "node": out_id } }
        }),
    )
    .unwrap();
    assert_eq!(del_resp["result"]["isError"], false, "Output deletion must succeed: {del_resp}");
    assert!(state.doc.find_output_node().is_none(), "Output node must be removed");

    let eval_after = handle_jsonrpc_headless(
        &mut state,
        &json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": { "name": "matgen_evaluate", "arguments": {} }
        }),
    )
    .unwrap();
    assert_eq!(eval_after["result"]["isError"], false);

    let undo_resp = handle_jsonrpc_headless(
        &mut state,
        &json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": { "name": "matgen_undo_redo", "arguments": { "action": "undo" } }
        }),
    )
    .unwrap();
    assert_eq!(undo_resp["result"]["isError"], false);
    assert!(state.doc.find_output_node().is_some(), "Undo must restore deleted Output node");
}

#[test]
fn test_modern_dock_and_library_ui_headless() {
    let ctx = egui::Context::default();
    theme::apply_modern_theme(&ctx);
    let mut dock_state = default_dock_state();
    for tab in StudioTab::ALL {
        assert!(
            dock_state.find_tab(&tab).is_some(),
            "Default dock layout must include {:?}",
            tab
        );
    }

    let mut lib_state = NodeLibraryState::default();
    let mut vp_settings = ViewportSettings::default();
    let mut camera = OrbitCamera::default();
    let preview = Preview2D::default();

    struct MockDockViewer<'a> {
        lib_state: &'a mut NodeLibraryState,
        vp_settings: &'a mut ViewportSettings,
        camera: &'a mut OrbitCamera,
        preview: &'a Preview2D,
        viewport_avail_h: f32,
    }
    impl<'a> egui_dock::TabViewer for MockDockViewer<'a> {
        type Tab = StudioTab;
        fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
            egui::Id::unique(("mock-tab", *tab))
        }
        fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
            tab.label().into()
        }
        fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
            match tab {
                StudioTab::NodeLibrary => {
                    let _ = show_node_library(ui, self.lib_state);
                }
                StudioTab::Viewport3D => {
                    show_viewport_bar(ui, self.vp_settings, self.camera, "Output", false);
                    ui.separator();
                    self.viewport_avail_h = ui.available_height();
                }
                StudioTab::Preview2D => {
                    show_preview_pane(ui, self.preview);
                }
                _ => {
                    ui.label(tab.label());
                }
            }
        }
    }

    let mut top_bar_h = 0.0f32;
    let mut viewport_avail_h = 0.0f32;
    for i in 0..2 {
        let mut out = ctx.run_ui(base_input(i as f64 * 0.05, vec![]), |ui| {
            let top_resp = egui::Panel::top("mock-top").show(ui, |ui| {
                egui_flex::Flex::horizontal()
                    .w_full()
                    .wrap(true)
                    .align_items(egui_flex::FlexAlign::Center)
                    .gap(Vec2::new(6.0, 4.0))
                    .show(ui, |flex| {
                        flex.add_ui(egui_flex::item(), |ui| {
                            ui.strong("MatGen");
                        });
                        flex.add_ui(egui_flex::item().grow(1.0), |_| {});
                        flex.add_ui(egui_flex::item(), |ui| {
                            let _ = ui.button("Export Game Pack");
                        });
                    });
            });
            top_bar_h = top_resp.response.rect.height();

            let style = theme::dock_style(ui.style(), ThemeMode::Dark);
            egui::CentralPanel::default().show(ui, |ui| {
                let mut viewer = MockDockViewer {
                    lib_state: &mut lib_state,
                    vp_settings: &mut vp_settings,
                    camera: &mut camera,
                    preview: &preview,
                    viewport_avail_h: 0.0,
                };
                egui_dock::DockArea::new(&mut dock_state)
                    .style(style)
                    .show_inside(ui, &mut viewer);
                viewport_avail_h = viewer.viewport_avail_h;
            });
        });
        out.textures_delta.clear();
    }

    assert!(
        top_bar_h > 10.0 && top_bar_h < 80.0,
        "Top Flex toolbar must remain single-row compact (got {top_bar_h} px)"
    );
    assert!(
        viewport_avail_h > 200.0,
        "3D Viewport dock pane must keep >200px height after toolbar (got {viewport_avail_h} px)"
    );
}

fn assert_neutral_grey(name: &str, c: egui::Color32) {
    assert!(
        c.r() == c.g() && c.g() == c.b(),
        "{name} must be strictly neutral monochrome (got rgb({}, {}, {}))",
        c.r(),
        c.g(),
        c.b()
    );
}

#[test]
fn test_dark_light_themes_and_studio_chrome_headless() {
    for mode in [ThemeMode::Dark, ThemeMode::Light] {
        let p = theme::palette(mode);
        assert_neutral_grey("bg_chrome", p.bg_chrome);
        assert_neutral_grey("bg_menu", p.bg_menu);
        assert_neutral_grey("bg_base", p.bg_base);
        assert_neutral_grey("bg_canvas", p.bg_canvas);
        assert_neutral_grey("bg_surface", p.bg_surface);
        assert_neutral_grey("bg_card", p.bg_card);
        assert_neutral_grey("bg_elevated", p.bg_elevated);
        assert_neutral_grey("bg_track", p.bg_track);
        assert_neutral_grey("bg_hover", p.bg_hover);
        assert_neutral_grey("bg_active", p.bg_active);
        assert_neutral_grey("border_subtle", p.border_subtle);
        assert_neutral_grey("border_strong", p.border_strong);
        assert_neutral_grey("accent", p.accent);
        assert_neutral_grey("accent_primary", p.accent_primary);
        assert_neutral_grey("text_on_primary", p.text_on_primary);
        assert_neutral_grey("selection_fill", p.selection_fill);
        assert_neutral_grey("grid_line", p.grid_line);
        assert_neutral_grey("text_primary", p.text_primary);
        assert_neutral_grey("text_muted", p.text_muted);
    }

    let ctx = egui::Context::default();
    let mut dock_state = default_dock_state();
    let mut lib_state = NodeLibraryState::default();
    let mut vp_settings = ViewportSettings::default();
    let mut camera = OrbitCamera::default();
    let preview = Preview2D::default();

    struct ChromeDockViewer<'a> {
        lib_state: &'a mut NodeLibraryState,
        vp_settings: &'a mut ViewportSettings,
        camera: &'a mut OrbitCamera,
        preview: &'a Preview2D,
        viewport_avail_h: f32,
    }
    impl<'a> egui_dock::TabViewer for ChromeDockViewer<'a> {
        type Tab = StudioTab;
        fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
            egui::Id::unique(("chrome-test-tab", *tab))
        }
        fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
            tab.label().into()
        }
        fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
            match tab {
                StudioTab::NodeLibrary => {
                    let _ = show_node_library(ui, self.lib_state);
                }
                StudioTab::Viewport3D => {
                    show_viewport_bar(ui, self.vp_settings, self.camera, "Output", false);
                    ui.separator();
                    self.viewport_avail_h = ui.available_height();
                }
                StudioTab::Preview2D => show_preview_pane(ui, self.preview),
                _ => {
                    ui.label(tab.label());
                }
            }
        }
    }

    for (idx, mode) in [ThemeMode::Dark, ThemeMode::Light].into_iter().enumerate() {
        theme::apply_theme(&ctx, mode);
        let expected_egui_theme = if mode == ThemeMode::Dark {
            egui::Theme::Dark
        } else {
            egui::Theme::Light
        };
        assert_eq!(ctx.theme(), expected_egui_theme);
        assert_eq!(
            ctx.style_of(expected_egui_theme).visuals.dark_mode,
            mode == ThemeMode::Dark
        );

        let mut title_h = 0.0f32;
        let mut menu_h = 0.0f32;
        let mut status_h = 0.0f32;
        let mut viewport_h = 0.0f32;

        for frame_i in 0..2 {
            let mut out = ctx.run_ui(base_input((idx * 2 + frame_i) as f64 * 0.05, vec![]), |ui| {
                let state = ChromeState {
                    doc_title: "Alpine Peaks",
                    theme_mode: mode,
                    active_preset: Some(PresetKind::AlpinePeaks),
                    can_undo: false,
                    can_redo: false,
                    can_paste: false,
                    can_group: false,
                    node_count: 10,
                    wire_count: 9,
                    selected_count: 1,
                    sheet_name: "Main",
                    inspected_label: "Output",
                    preview_res: 512,
                    build_res: 2048,
                    active_layout: LayoutPreset::SplitGraph3D,
                    ui_scale_pct: 100,
                    eval_ms: 4.2,
                    cache_bytes: 16 * 1024 * 1024,
                    eval_progress: None,
                    status_msg: Some("Ready"),
                    open_tabs: [true; 7],
                    detached_tabs: [false; 7],
                };
                let mut actions = Vec::new();
                title_h = chrome::show_title_bar(ui, &state, &mut actions).rect.height();
                menu_h = chrome::show_menu_bar(ui, &state, &mut actions).rect.height();
                status_h = chrome::show_status_bar(ui, &state, &mut actions).rect.height();

                let p = theme::palette(mode);
                let style = theme::dock_style(ui.style(), mode);
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.fill(p.bg_base))
                    .show(ui, |ui| {
                        let mut viewer = ChromeDockViewer {
                            lib_state: &mut lib_state,
                            vp_settings: &mut vp_settings,
                            camera: &mut camera,
                            preview: &preview,
                            viewport_avail_h: 0.0,
                        };
                        egui_dock::DockArea::new(&mut dock_state)
                            .style(style)
                            .show_inside(ui, &mut viewer);
                        viewport_h = viewer.viewport_avail_h;
                    });
                chrome::handle_window_resize_and_border(&ctx, mode);
            });
            out.textures_delta.clear();
        }

        assert!(
            (title_h - 32.0).abs() <= 4.0,
            "{mode:?} title bar height must be ~32px (got {title_h})"
        );
        assert!(
            (menu_h - 28.0).abs() <= 4.0,
            "{mode:?} menu bar height must be ~28px (got {menu_h})"
        );
        assert!(
            (status_h - 24.0).abs() <= 4.0,
            "{mode:?} status bar height must be ~24px (got {status_h})"
        );
        assert!(
            viewport_h > 200.0,
            "{mode:?} viewport must remain >200px tall (got {viewport_h})"
        );
    }

    // Verify MCP theme switching + matgen_status reporting
    let mut mcp_state = McpEngineState::new().expect("MCP state");
    let switch_light = handle_jsonrpc_headless(
        &mut mcp_state,
        &json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": { "name": "matgen_set_theme", "arguments": { "theme": "light" } }
        }),
    )
    .unwrap();
    assert_eq!(switch_light["result"]["isError"], false);
    assert_eq!(mcp_state.theme_mode, ThemeMode::Light);
    assert!(mcp_state.vp_settings.light_mode);

    let status = handle_jsonrpc_headless(
        &mut mcp_state,
        &json!({
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": { "name": "matgen_status", "arguments": {} }
        }),
    )
    .unwrap();
    let status_json: Value =
        serde_json::from_str(status["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(status_json["theme"], "light");
}

#[test]
fn test_view05_layout_presets_and_vram_hud() {
    assert_eq!(LayoutPreset::ALL.len(), 6);
    for &preset in LayoutPreset::ALL {
        let dock = build_dock_layout(preset);
        for tab in StudioTab::ALL {
            assert!(
                dock.find_tab(&tab).is_some(),
                "LayoutPreset::{preset:?} must contain tab {tab:?}"
            );
        }
    }

    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut status_ok = false;
    let mut menu_ok = false;
    let mut out = ctx.run_ui(base_input(0.0, vec![]), |ui| {
        let state = ChromeState {
            doc_title: "Alpine Peaks",
            theme_mode: ThemeMode::Dark,
            active_preset: Some(PresetKind::AlpinePeaks),
            can_undo: false,
            can_redo: false,
            can_paste: false,
            can_group: false,
            node_count: 10,
            wire_count: 9,
            selected_count: 1,
            sheet_name: "Main",
            inspected_label: "Output",
            preview_res: 512,
            build_res: 2048,
            active_layout: LayoutPreset::SculptLookdev,
            ui_scale_pct: 125,
            eval_ms: 3.1,
            cache_bytes: 24 * 1024 * 1024,
            eval_progress: None,
            status_msg: Some("Ready"),
            open_tabs: [true; 7],
            detached_tabs: [false; 7],
        };
        let mut actions = Vec::new();
        let mresp = chrome::show_menu_bar(ui, &state, &mut actions);
        menu_ok = (mresp.rect.height() - 28.0).abs() <= 4.0;
        let resp = chrome::show_status_bar(ui, &state, &mut actions);
        status_ok = resp.rect.height() >= 20.0;
    });
    out.textures_delta.clear();
    assert!(menu_ok);
    assert!(status_ok);
}

#[test]
fn test_iconflow_all_lucide_icons_resolve() {
    use iconflow::{try_icon, Pack, Size, Style};
    use orogenax::ui::icons::{glyph, Icon};

    for &icon in Icon::ALL {
        let res = try_icon(Pack::Lucide, icon.lucide_name(), Style::Regular, Size::Regular);
        assert!(
            res.is_ok(),
            "Lucide icon slug '{}' for {:?} failed to resolve: {:?}",
            icon.lucide_name(),
            icon,
            res.err()
        );
        let (_, ch) = glyph(icon);
        assert_ne!(ch, '?', "Icon {:?} fell back to '?'", icon);
    }
}

#[test]
fn test_ui_non_selectable_labels_and_enlarged_pin_hit_zone() {
    use orogenax::graph::viewer::StudioPin;

    assert!(StudioPin::PIN_HIT_SIZE >= 24.0);

    let ctx = egui::Context::default();
    for (mode, e_theme) in [
        (ThemeMode::Dark, egui::Theme::Dark),
        (ThemeMode::Light, egui::Theme::Light),
    ] {
        theme::apply_theme(&ctx, mode);
        assert!(
            !ctx.style_of(e_theme).interaction.selectable_labels,
            "{mode:?} theme must disable selectable_labels globally"
        );
    }

    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    let mountain_id = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Mountain { .. }))
        .map(|(id, _)| id)
        .unwrap();

    let mut selected_set = HashSet::new();
    let mut canvas = SnarlCanvasState::default();
    let style = theme::snarl_style(ThemeMode::Dark);

    let run_frame = |raw: RawInput,
                         doc: &mut orogenax::graph::GraphDoc,
                         selected_set: &mut HashSet<NodeId>,
                         canvas: &mut SnarlCanvasState|
     -> bool {
        let mut graph_changed = false;
        let mut expand_req = None;
        let mut save_macro_req = None;
        let mut out = ctx.run_ui(raw, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                show_snarl_with_marquee(
                    ui,
                    &mut doc.snarl,
                    &style,
                    "test-enlarged-pin",
                    &mut doc.selected,
                    selected_set,
                    0,
                    &mut doc.inspected,
                    &mut doc.inspected_sheet,
                    canvas,
                    &mut graph_changed,
                    &mut expand_req,
                    &mut save_macro_req,
                    None,
                );
            });
        });
        out.textures_delta.clear();
        canvas.dropped_wire_menu_shown
    };

    for i in 0..3 {
        run_frame(
            base_input(i as f64 * 0.05, vec![]),
            &mut doc,
            &mut selected_set,
            &mut canvas,
        );
    }

    let pin_pos = *canvas
        .out_pin_screen_pos
        .get(&OutPinId {
            node: mountain_id,
            output: 0,
        })
        .expect("Mountain output pin pos recorded");
    // 9px offset from pin center: outside old 8px pin rect, inside new 26x26 StudioPin zone!
    let offset_pin_pos = pin_pos + Vec2::new(9.0, 0.0);
    let drop_pos = pos2(550.0, 520.0);

    run_frame(
        base_input(0.20, vec![egui::Event::PointerMoved(offset_pin_pos)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(
            0.25,
            vec![egui::Event::PointerButton {
                pos: offset_pin_pos,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(0.30, vec![egui::Event::PointerMoved(drop_pos)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    let shown_a = run_frame(
        base_input(
            0.35,
            vec![egui::Event::PointerButton {
                pos: drop_pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    let shown_b = run_frame(
        base_input(0.40, vec![]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    assert!(
        shown_a || shown_b,
        "Drag starting 9px from edge pin center must still open dropped-wire menu"
    );
}

#[test]
fn test_4k_preview_and_8k_build_support() {
    use orogenax::engine::GpuEngine;
    use orogenax::export::heightmap::compute_min_max;
    use orogenax::graph::GraphDoc;

    let mut doc = GraphDoc::default();
    doc.snarl = egui_snarl::Snarl::new();
    let perlin = doc
        .snarl
        .insert_node(pos2(80.0, 120.0), TerrainNode::default_perlin());
    let out = doc.snarl.insert_node(pos2(360.0, 120.0), TerrainNode::Output);
    doc.snarl.connect(
        OutPinId { node: perlin, output: 0 },
        InPinId { node: out, input: 0 },
    );
    doc.preview_res = 4096;
    doc.build_res = 8192;

    let mut engine = GpuEngine::new_headless().expect("Headless GPU adapter required");
    let eval_4k = engine.evaluate(&doc, 4096);
    assert!(eval_4k.nodes_dispatched >= 1);
    let (h_4k, _, _) = engine.get_output_node_fields(&doc);
    let h_4k = h_4k.expect("4K preview height output field");
    assert_eq!(h_4k.width, 4096);
    assert_eq!(h_4k.height, 4096);

    let h_8k = engine
        .evaluate_tiled_heightfield(&doc, 8192, 2048)
        .expect("8K tiled heightfield evaluation");
    assert_eq!(h_8k.len(), 8192 * 8192);
    let (mn, mx) = compute_min_max(&h_8k);
    assert!(mn.is_finite() && mx.is_finite() && mx > mn);

    let mut mcp_state = McpEngineState::new().expect("MCP state");
    mcp_state.doc = doc;
    let resp = handle_jsonrpc_headless(
        &mut mcp_state,
        &json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": { "name": "matgen_evaluate", "arguments": { "resolution": 4096 } }
        }),
    )
    .unwrap();
    assert_eq!(resp["result"]["isError"], false);
    let payload: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(payload["resolution"], 4096);
    assert_eq!(payload["height_stats"]["width"], 4096);
}

#[test]
fn test_graph_group_drag_snap_and_smart_guides_headless() {
    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    let mountain_id = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Mountain { .. }))
        .map(|(id, _)| id)
        .unwrap();
    let ridged_id = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Ridged { .. }))
        .map(|(id, _)| id)
        .unwrap();

    // Put Mountain & Ridged in selected_set
    let mut selected_set = HashSet::new();
    selected_set.insert(mountain_id);
    selected_set.insert(ridged_id);
    doc.selected = Some(mountain_id);

    // Move an unselected Perlin node away from AlpinePeaks nodes to test magnetic smart-guide snap unambiguously
    let perlin_id = doc.snarl.insert_node(pos2(720.0, 520.0), TerrainNode::default_perlin());

    let mut canvas = SnarlCanvasState::default();
    let style = theme::snarl_style(ThemeMode::Dark);

    let run_frame = |raw: RawInput,
                     doc: &mut orogenax::graph::GraphDoc,
                     selected_set: &mut HashSet<NodeId>,
                     canvas: &mut SnarlCanvasState| {
        let mut graph_changed = false;
        let mut expand_req = None;
        let mut save_macro_req = None;
        let mut out = ctx.run_ui(raw, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                show_snarl_with_marquee(
                    ui,
                    &mut doc.snarl,
                    &style,
                    "test-group-drag",
                    &mut doc.selected,
                    selected_set,
                    0,
                    &mut doc.inspected,
                    &mut doc.inspected_sheet,
                    canvas,
                    &mut graph_changed,
                    &mut expand_req,
                    &mut save_macro_req,
                    None,
                );
            });
        });
        out.textures_delta.clear();
    };

    for i in 0..3 {
        run_frame(
            base_input(i as f64 * 0.05, vec![]),
            &mut doc,
            &mut selected_set,
            &mut canvas,
        );
    }

    let m0 = doc.snarl.get_node_info(mountain_id).unwrap().pos;
    let r0 = doc.snarl.get_node_info(ridged_id).unwrap().pos;
    let m_rect = canvas.node_screen_rects[&mountain_id];
    let grab = m_rect.center();
    let move_to = grab + Vec2::new(82.0, 46.0);

    run_frame(
        base_input(0.20, vec![egui::Event::PointerMoved(grab)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(
            0.25,
            vec![egui::Event::PointerButton {
                pos: grab,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(0.30, vec![egui::Event::PointerMoved(move_to)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(
            0.35,
            vec![egui::Event::PointerButton {
                pos: move_to,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );

    let m1 = doc.snarl.get_node_info(mountain_id).unwrap().pos;
    let r1 = doc.snarl.get_node_info(ridged_id).unwrap().pos;
    let dm = m1 - m0;
    let dr = r1 - r0;

    assert!(
        dm.x > 60.0 && dm.y > 30.0,
        "Dragged anchor node Mountain must move cleanly (dm={dm:?})"
    );
    assert!(
        (dm - dr).length() < 1e-2,
        "Both selected nodes must move together with identical delta: dm={dm:?}, dr={dr:?}"
    );
    assert!(
        selected_set.contains(&mountain_id) && selected_set.contains(&ridged_id),
        "Group selection must stay intact after group drag"
    );
    assert!(canvas.layout_changed, "layout_changed must signal on drag completion");

    // Verify snapping when no guide overrides axis (grid_step = 16.0)
    // Now drag Perlin? Actually test smart-guide align by dragging Mountain close to Perlin Y (260.0)
    let perlin_y = doc.snarl.get_node_info(perlin_id).unwrap().pos.y;
    let m2_rect = canvas.node_screen_rects[&mountain_id];
    let grab2 = m2_rect.center();
    let scale = canvas.last_transform.scaling;
    let near_perlin_y = pos2(grab2.x, grab2.y + ((perlin_y - m1.y) + 4.0) * scale);
    run_frame(
        base_input(0.45, vec![egui::Event::PointerMoved(grab2)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(
            0.50,
            vec![egui::Event::PointerButton {
                pos: grab2,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(0.55, vec![egui::Event::PointerMoved(near_perlin_y)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    let m_aligned = doc.snarl.get_node_info(mountain_id).unwrap().pos;
    assert!(
        (m_aligned.y - perlin_y).abs() < 0.5,
        "Smart alignment guide must magnetically snap Mountain.y ({}) to Perlin.y ({perlin_y})",
        m_aligned.y
    );
    run_frame(
        base_input(
            0.60,
            vec![egui::Event::PointerButton {
                pos: near_perlin_y,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
}

#[test]
fn test_graph_align_distribute_snap_and_nudge() {
    use orogenax::graph::ops::{
        align_nodes, distribute_nodes, nudge_nodes, snap_nodes_to_grid, AlignAxis, DistributeAxis,
    };

    let mut snarl = egui_snarl::Snarl::new();
    let a = snarl.insert_node(pos2(23.0, 41.0), TerrainNode::default_perlin());
    let b = snarl.insert_node(pos2(211.0, 117.0), TerrainNode::default_perlin());
    let c = snarl.insert_node(pos2(387.0, 293.0), TerrainNode::default_perlin());

    let mut sel = HashSet::new();
    sel.insert(a);
    sel.insert(b);
    sel.insert(c);

    let mut sizes = HashMap::new();
    sizes.insert(a, Vec2::new(160.0, 80.0));
    sizes.insert(b, Vec2::new(160.0, 80.0));
    sizes.insert(c, Vec2::new(160.0, 80.0));

    // Snap to 16px grid
    snap_nodes_to_grid(&mut snarl, &sel, 16.0);
    assert_eq!(snarl.get_node_info(a).unwrap().pos, pos2(16.0, 48.0));
    assert_eq!(snarl.get_node_info(b).unwrap().pos, pos2(208.0, 112.0));
    assert_eq!(snarl.get_node_info(c).unwrap().pos, pos2(384.0, 288.0));

    // Nudge
    nudge_nodes(&mut snarl, &sel, Vec2::new(16.0, -16.0));
    assert_eq!(snarl.get_node_info(a).unwrap().pos, pos2(32.0, 32.0));

    // Distribute horizontally evenly between A (32) and C (400) -> B should land at 216
    distribute_nodes(&mut snarl, &sel, &sizes, DistributeAxis::Horizontal);
    let bx = snarl.get_node_info(b).unwrap().pos.x;
    assert!((bx - 216.0).abs() < 1e-3, "Expected B.x=216, got {bx}");

    // Align Top -> all Y == min_y (32.0)
    align_nodes(&mut snarl, &sel, &sizes, AlignAxis::Top);
    for id in [a, b, c] {
        assert!((snarl.get_node_info(id).unwrap().pos.y - 32.0).abs() < 1e-3);
    }

    // Distribute Vertically after restoring Y spread
    snarl.get_node_info_mut(b).unwrap().pos.y = 70.0;
    snarl.get_node_info_mut(c).unwrap().pos.y = 232.0;
    distribute_nodes(&mut snarl, &sel, &sizes, DistributeAxis::Vertical);
    let by = snarl.get_node_info(b).unwrap().pos.y;
    assert!((by - 132.0).abs() < 1e-3, "Expected B.y=132, got {by}");

    // Align Left -> all X == 32.0
    align_nodes(&mut snarl, &sel, &sizes, AlignAxis::Left);
    for id in [a, b, c] {
        assert!((snarl.get_node_info(id).unwrap().pos.x - 32.0).abs() < 1e-3);
    }

    // Align CenterX & Right & CenterY & Bottom smoke
    snarl.get_node_info_mut(c).unwrap().pos = pos2(432.0, 232.0);
    align_nodes(&mut snarl, &sel, &sizes, AlignAxis::Right);
    assert!((snarl.get_node_info(a).unwrap().pos.x - 432.0).abs() < 1e-3);
    align_nodes(&mut snarl, &sel, &sizes, AlignAxis::Bottom);
    assert!((snarl.get_node_info(a).unwrap().pos.y - 232.0).abs() < 1e-3);
    align_nodes(&mut snarl, &sel, &sizes, AlignAxis::CenterX);
    align_nodes(&mut snarl, &sel, &sizes, AlignAxis::CenterY);
}

#[test]
fn test_graph_crisp_high_dpi_style_and_layout_headless() {
    for mode in [ThemeMode::Dark, ThemeMode::Light] {
        let style = theme::snarl_style(mode);
        assert_eq!(style.crisp_magnified_text, Some(true));
        assert_eq!(style.max_scale, Some(theme::SNARL_CRISP_SCALE));
        let hf = style.header_frame.expect("header_frame must be explicitly set");
        assert_eq!(hf.corner_radius.sw, 0, "header_frame bottom-left corner must be flush");
        assert_eq!(hf.corner_radius.se, 0, "header_frame bottom-right corner must be flush");
        let nf = style.node_frame.expect("node_frame must be set");
        assert!(nf.shadow.blur > 0, "node_frame must have subtle elevation shadow");
    }

    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    let mountain_id = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Mountain { .. }))
        .map(|(id, _)| id)
        .unwrap();
    let combine_id = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Combine { .. }))
        .map(|(id, _)| id)
        .unwrap();

    let expected_m_pos = doc.snarl.get_node_info(mountain_id).unwrap().pos;
    let expected_c_pos = doc.snarl.get_node_info(combine_id).unwrap().pos;

    let mut selected_set = HashSet::new();
    let mut canvas = SnarlCanvasState::default();
    let style = theme::snarl_style(ThemeMode::Dark);

    for i in 0..3 {
        let mut graph_changed = false;
        let mut expand_req = None;
        let mut save_macro_req = None;
        let mut out = ctx.run_ui(base_input(i as f64 * 0.05, vec![]), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                show_snarl_with_marquee(
                    ui,
                    &mut doc.snarl,
                    &style,
                    "test-crisp-layout",
                    &mut doc.selected,
                    &mut selected_set,
                    0,
                    &mut doc.inspected,
                    &mut doc.inspected_sheet,
                    &mut canvas,
                    &mut graph_changed,
                    &mut expand_req,
                    &mut save_macro_req,
                    None,
                );
            });
        });
        out.textures_delta.clear();
    }

    assert_eq!(
        doc.snarl.get_node_info(mountain_id).unwrap().pos,
        expected_m_pos,
        "crisp_magnified_text scaling must preserve exact logical Mountain pos"
    );
    assert_eq!(
        doc.snarl.get_node_info(combine_id).unwrap().pos,
        expected_c_pos,
        "crisp_magnified_text scaling must preserve exact logical Combine pos"
    );

    let r_m = canvas.node_screen_rects[&mountain_id];
    let r_c = canvas.node_screen_rects[&combine_id];
    assert!(
        !r_m.intersects(r_c),
        "Mountain {r_m:?} and Combine {r_c:?} screen rects must not overlap"
    );
}

#[test]
fn test_blueprint_reroute_spline_double_click_drag_dissolve_and_gpu_passthrough() {
    use orogenax::engine::buffers::read_scalar_field;
    use orogenax::engine::GpuEngine;
    use orogenax::export::heightmap::compute_min_max;
    use orogenax::graph::node::SocketType;
    use orogenax::graph::ops::{
        dissolve_reroute_node, hit_test_wire_screen, insert_reroute_on_wire,
    };
    use orogenax::graph::propagate_reroute_socket;
    use orogenax::graph::GraphDoc;
    use orogenax::ui::theme::{apply_wire_style, GraphWireStyle};

    // 1. Wire style presets apply cleanly to SnarlStyle
    let mut test_style = theme::snarl_style(ThemeMode::Dark);
    for ws in GraphWireStyle::ALL {
        apply_wire_style(&mut test_style, *ws);
        assert_eq!(test_style.wire_style, Some(ws.to_snarl_wire_style()));
    }

    // 2. Build Mountain -> Output graph, verify GPU parity through Reroute & dissolve back
    let mut doc = GraphDoc::default();
    doc.snarl = egui_snarl::Snarl::new();
    let mountain = doc
        .snarl
        .insert_node(pos2(80.0, 160.0), TerrainNode::default_mountain());
    let out = doc.snarl.insert_node(pos2(440.0, 160.0), TerrainNode::Output);
    let m_out = OutPinId {
        node: mountain,
        output: 0,
    };
    let o_in = InPinId {
        node: out,
        input: 0,
    };
    doc.snarl.connect(m_out, o_in);

    let mut engine = GpuEngine::new_headless().expect("Headless GPU adapter");
    let _ = engine.evaluate(&doc, 256);
    let (h_base, _, _) = engine.get_output_node_fields(&doc);
    let base_vals = read_scalar_field(&engine.device, &engine.queue, &h_base.unwrap());
    let (bmin, bmax) = compute_min_max(&base_vals);

    let reroute_id = insert_reroute_on_wire(&mut doc.snarl, m_out, o_in, pos2(260.0, 168.0))
        .expect("insert_reroute_on_wire must split Mountain -> Output");
    assert!(matches!(
        doc.snarl.get_node(reroute_id),
        Some(TerrainNode::Reroute {
            socket: SocketType::Heightfield
        })
    ));
    let eval_rr = engine.evaluate(&doc, 256);
    assert_eq!(
        eval_rr.nodes_dispatched, 0,
        "Cached Mountain + pass-through Reroute must dispatch 0 extra GPU passes"
    );
    let (h_rr, _, _) = engine.get_output_node_fields(&doc);
    let rr_vals = read_scalar_field(&engine.device, &engine.queue, &h_rr.unwrap());
    let (rmin, rmax) = compute_min_max(&rr_vals);
    assert!((bmin - rmin).abs() < 1e-5 && (bmax - rmax).abs() < 1e-5);

    // Propagate Color socket across Reroute chain
    propagate_reroute_socket(&mut doc.snarl, reroute_id, SocketType::Color);
    assert!(matches!(
        doc.snarl.get_node(reroute_id),
        Some(TerrainNode::Reroute {
            socket: SocketType::Color
        })
    ));
    propagate_reroute_socket(&mut doc.snarl, reroute_id, SocketType::Heightfield);

    // Dissolve Reroute restores Mountain -> Output directly
    assert!(dissolve_reroute_node(&mut doc.snarl, reroute_id));
    assert!(doc.snarl.get_node(reroute_id).is_none());
    let direct: Vec<_> = doc.snarl.wires().collect();
    assert_eq!(direct, vec![(m_out, o_in)]);

    // 3. Headless egui double-click on wire + hit_test_wire_screen + drag Reroute knot
    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut selected_set = HashSet::new();
    let mut canvas = SnarlCanvasState::default();
    let style = theme::snarl_style(ThemeMode::Dark);

    let run_frame = |raw: RawInput,
                     doc: &mut GraphDoc,
                     selected_set: &mut HashSet<NodeId>,
                     canvas: &mut SnarlCanvasState| {
        let mut graph_changed = false;
        let mut expand_req = None;
        let mut save_macro_req = None;
        let mut out = ctx.run_ui(raw, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                show_snarl_with_marquee(
                    ui,
                    &mut doc.snarl,
                    &style,
                    "test-reroute-dbl",
                    &mut doc.selected,
                    selected_set,
                    0,
                    &mut doc.inspected,
                    &mut doc.inspected_sheet,
                    canvas,
                    &mut graph_changed,
                    &mut expand_req,
                    &mut save_macro_req,
                    None,
                );
            });
        });
        out.textures_delta.clear();
    };

    for i in 0..3 {
        run_frame(
            base_input(i as f64 * 0.05, vec![]),
            &mut doc,
            &mut selected_set,
            &mut canvas,
        );
    }

    let p_from = canvas.out_pin_screen_pos[&m_out];
    let p_to = canvas.in_pin_screen_pos[&o_in];
    let mid = pos2((p_from.x + p_to.x) * 0.5, (p_from.y + p_to.y) * 0.5);
    assert_eq!(
        hit_test_wire_screen(
            &doc.snarl,
            &canvas.out_pin_screen_pos,
            &canvas.in_pin_screen_pos,
            mid,
            egui_snarl::ui::WireStyle::Bezier5,
            48.0 * canvas.last_transform.scaling,
            true,
            true,
            12.0,
        ),
        Some((m_out, o_in))
    );
    assert_eq!(
        hit_test_wire_screen(
            &doc.snarl,
            &canvas.out_pin_screen_pos,
            &canvas.in_pin_screen_pos,
            mid + Vec2::new(0.0, 200.0),
            egui_snarl::ui::WireStyle::Bezier5,
            48.0 * canvas.last_transform.scaling,
            true,
            true,
            12.0,
        ),
        None
    );

    let initial_tx = canvas.last_transform;

    // Simulate double-click on wire midpoint
    run_frame(
        base_input(0.20, vec![egui::Event::PointerMoved(mid)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    for (t, pressed) in [(0.22, true), (0.24, false), (0.28, true), (0.30, false)] {
        run_frame(
            base_input(
                t,
                vec![egui::Event::PointerButton {
                    pos: mid,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            ),
            &mut doc,
            &mut selected_set,
            &mut canvas,
        );
    }
    run_frame(
        base_input(0.32, vec![]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );

    let dbl_reroute = doc
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Reroute { .. }))
        .map(|(id, _)| id)
        .expect("Double-clicking wire must insert a TerrainNode::Reroute");
    assert!(
        selected_set.contains(&dbl_reroute),
        "Newly inserted Reroute knot must be selected"
    );
    assert!(
        (canvas.last_transform.scaling - initial_tx.scaling).abs() < 1e-3,
        "Double-clicking wire must NOT trigger zoom-to-fit camera jump"
    );

    // Drag the new Reroute knot downward to bend the spline
    let rr_pos0 = doc.snarl.get_node_info(dbl_reroute).unwrap().pos;
    let rr_rect = canvas.node_screen_rects[&dbl_reroute];
    let grab = rr_rect.center();
    let drag_to = grab + Vec2::new(0.0, 80.0);
    run_frame(
        base_input(0.40, vec![egui::Event::PointerMoved(grab)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(
            0.42,
            vec![egui::Event::PointerButton {
                pos: grab,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(0.46, vec![egui::Event::PointerMoved(drag_to)]),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    run_frame(
        base_input(
            0.48,
            vec![egui::Event::PointerButton {
                pos: drag_to,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        ),
        &mut doc,
        &mut selected_set,
        &mut canvas,
    );
    let rr_pos1 = doc.snarl.get_node_info(dbl_reroute).unwrap().pos;
    assert!(
        rr_pos1.y - rr_pos0.y > 30.0,
        "Dragging Reroute knot center must move knot cleanly (before={}, after={})",
        rr_pos0.y,
        rr_pos1.y
    );
}

#[test]
fn test_modifiers_ui_stack_cards_levels_and_spline_curve_headless() {
    use orogenax::graph::modifiers::InlineModifier;
    use orogenax::ui::modifiers_ui::show_modifiers_section;

    let ctx = egui::Context::default();
    let mut mods = vec![
        InlineModifier::Levels {
            in_min: 0.1,
            in_max: 0.9,
            gamma: 1.15,
            out_min: 0.05,
            out_max: 0.95,
        },
        InlineModifier::SplineCurve {
            points: vec![[0.0, 0.0], [0.3, 0.18], [0.7, 0.82], [1.0, 1.0]],
        },
        InlineModifier::Clamp {
            min: 0.12,
            max: 0.88,
        },
        InlineModifier::BiasGain {
            bias: 0.62,
            gain: 0.72,
        },
        InlineModifier::Terrace {
            steps: 6,
            sharpness: 0.7,
        },
        InlineModifier::AutoLevel,
    ];
    let mut muted = vec![false, false, false, false, true, false];
    let mut elev_hist = [0.0f32; 64];
    for (i, bin) in elev_hist.iter_mut().enumerate() {
        let t = i as f32 / 63.0;
        *bin = (-((t - 0.42) * 3.8).powi(2)).exp() * 0.9 + (-((t - 0.72) * 6.0).powi(2)).exp() * 0.45;
    }

    assert_ne!(mods[0], mods[0].default_like());
    assert_eq!(mods[5], mods[5].default_like());

    for mode in [ThemeMode::Dark, ThemeMode::Light] {
        theme::apply_theme(&ctx, mode);
        let mut out = ctx.run_ui(base_input(0.0, vec![]), |ui| {
            egui::Panel::right("test-mods-panel")
                .exact_size(280.0)
                .show(ui, |ui| {
                    let _ = show_modifiers_section(
                        ui,
                        NodeId(0),
                        &mut mods,
                        &mut muted,
                        Some(&elev_hist),
                    );
                });
        });
        out.textures_delta.clear();
    }
    assert_eq!(mods.len(), 6);
    assert_eq!(muted, vec![false, false, false, false, true, false]);
}

#[test]
fn test_multi_window_detach_and_redock_state_and_embedded_viewport_headless() {
    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut rendered_detached = false;
    let mut menu_actions = Vec::new();
    let mut out = ctx.run_ui(base_input(0.0, vec![]), |ui| {
        let mut detached_flags = [false; 7];
        detached_flags[0] = true; // Viewport3D detached
        let state = ChromeState {
            doc_title: "Alpine Peaks",
            theme_mode: ThemeMode::Dark,
            active_preset: Some(PresetKind::AlpinePeaks),
            can_undo: false,
            can_redo: false,
            can_paste: false,
            can_group: false,
            node_count: 10,
            wire_count: 9,
            selected_count: 1,
            sheet_name: "Main",
            inspected_label: "Output",
            preview_res: 512,
            build_res: 2048,
            active_layout: LayoutPreset::SplitGraph3D,
            ui_scale_pct: 100,
            eval_ms: 2.5,
            cache_bytes: 8 * 1024 * 1024,
            eval_progress: None,
            status_msg: Some("Undocked 3D to window"),
            open_tabs: [false, true, true, true, true, true, true],
            detached_tabs: detached_flags,
        };
        chrome::show_title_bar(ui, &state, &mut menu_actions);
        chrome::show_menu_bar(ui, &state, &mut menu_actions);

        let vp_id = egui::ViewportId::from_hash_of(("orogenax-detached-tab", StudioTab::Viewport3D));
        let builder = egui::ViewportBuilder::default()
            .with_title("Orogenax — 3D")
            .with_inner_size([640.0, 420.0]);
        ui.ctx().show_viewport_immediate(vp_id, builder, |vp_ui, _class| {
            rendered_detached = true;
            vp_ui.label("Detached 3D Viewport");
        });
    });
    out.textures_delta.clear();
    assert!(rendered_detached, "Detached viewport callback must execute cleanly");
}

#[test]
fn test_right_click_add_node_spawns_at_exact_cursor_pos_even_near_bottom_edge() {
    use egui_snarl::Snarl;
    use orogenax::graph::viewer::show_snarl_with_marquee;

    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut snarl = Snarl::<TerrainNode>::new();
    let style = theme::snarl_style(ThemeMode::Dark);
    let mut selected = None;
    let mut selected_set = HashSet::new();
    let mut inspected = None;
    let mut inspected_sheet = 0usize;
    let mut canvas = SnarlCanvasState::default();
    let mut graph_changed = false;
    let mut expand_req = None;
    let mut save_macro_req = None;

    let screen = egui::Rect::from_min_size(pos2(0.0, 0.0), egui::vec2(1000.0, 760.0));
    let click_pos = pos2(680.0, 690.0);
    let run_once = |ctx: &egui::Context,
                    snarl: &mut Snarl<TerrainNode>,
                    selected: &mut Option<NodeId>,
                    selected_set: &mut HashSet<NodeId>,
                    inspected: &mut Option<(NodeId, usize)>,
                    inspected_sheet: &mut usize,
                    canvas: &mut SnarlCanvasState,
                    graph_changed: &mut bool,
                    expand_req: &mut Option<NodeId>,
                    save_macro_req: &mut Option<NodeId>,
                    time: f64,
                    events: Vec<egui::Event>| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                time: Some(time),
                events,
                ..Default::default()
            },
            |ui| {
                // Place graph in lower half (like real studio layout) so context menus flip upward
                egui::Panel::bottom("test-bottom-graph")
                    .exact_size(320.0)
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| {
                        show_snarl_with_marquee(
                            ui,
                            snarl,
                            &style,
                            "rc-pos-test",
                            selected,
                            selected_set,
                            0,
                            inspected,
                            inspected_sheet,
                            canvas,
                            graph_changed,
                            expand_req,
                            save_macro_req,
                            None,
                        );
                    });
            },
        );
        out.textures_delta.clear();
    };

    // Frame 0: establish layout + last_canvas_rect + transform
    run_once(
        &ctx,
        &mut snarl,
        &mut selected,
        &mut selected_set,
        &mut inspected,
        &mut inspected_sheet,
        &mut canvas,
        &mut graph_changed,
        &mut expand_req,
        &mut save_macro_req,
        0.0,
        vec![],
    );
    assert!(canvas.last_canvas_rect.top() >= 400.0);

    // Right-click near the bottom-right corner where egui::Popup flips upward & leftward
    run_once(
        &ctx,
        &mut snarl,
        &mut selected,
        &mut selected_set,
        &mut inspected,
        &mut inspected_sheet,
        &mut canvas,
        &mut graph_changed,
        &mut expand_req,
        &mut save_macro_req,
        0.05,
        vec![
            egui::Event::PointerMoved(click_pos),
            egui::Event::PointerButton {
                pos: click_pos,
                button: egui::PointerButton::Secondary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
    );
    run_once(
        &ctx,
        &mut snarl,
        &mut selected,
        &mut selected_set,
        &mut inspected,
        &mut inspected_sheet,
        &mut canvas,
        &mut graph_changed,
        &mut expand_req,
        &mut save_macro_req,
        0.08,
        vec![egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Secondary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );

    assert_eq!(
        canvas.context_menu_screen_pos,
        Some(click_pos),
        "Canvas must capture exact right-click screen coordinate"
    );

    // Verify visible_center_graph_pos maps last_canvas_rect.center() back accurately
    let center_graph = canvas.visible_center_graph_pos(0);
    let center_screen = canvas.last_transform * center_graph;
    assert!(
        (center_screen - canvas.last_canvas_rect.center()).length() < 120.0,
        "visible_center_graph_pos should spawn near visible graph center (got {center_screen:?} vs {:?})",
        canvas.last_canvas_rect.center()
    );

    // Verify transforming context_menu_screen_pos through snarl crisp_scale inverse lands right at click_pos
    let crisp = theme::SNARL_CRISP_SCALE;
    let snarl_to_global = egui::emath::TSTransform::new(
        canvas.last_transform.translation,
        canvas.last_transform.scaling / crisp,
    );
    let inserted_snarl_pos = snarl_to_global.inverse() * click_pos;
    let stored_doc_pos = pos2(inserted_snarl_pos.x / crisp, inserted_snarl_pos.y / crisp);
    let id = snarl.insert_node(stored_doc_pos, TerrainNode::default_perlin());
    run_once(
        &ctx,
        &mut snarl,
        &mut selected,
        &mut selected_set,
        &mut inspected,
        &mut inspected_sheet,
        &mut canvas,
        &mut graph_changed,
        &mut expand_req,
        &mut save_macro_req,
        0.16,
        vec![],
    );
    let placed_rect = canvas
        .node_screen_rects
        .get(&id)
        .copied()
        .expect("Inserted node must have a screen rect");
    assert!(
        placed_rect.contains(click_pos) && (placed_rect.min - click_pos).length() <= 32.0,
        "Inserted node must spawn right under right-click cursor {click_pos:?}, got {placed_rect:?} (delta={})",
        (placed_rect.min - click_pos).length()
    );
}

#[test]
fn test_status_bar_progress_bar_determinate_indeterminate_and_cancel_headless() {
    use orogenax::ui::chrome::ChromeAction;

    for mode in [ThemeMode::Dark, ThemeMode::Light] {
        for prog in [Some(("HydraulicErosion", 0.45f32)), Some(("Computing…", -1.0f32))] {
            let ctx = egui::Context::default();
            theme::apply_theme(&ctx, mode);
            let mut status_h = 0.0;
            let mut actions = Vec::new();
            let mut out = ctx.run_ui(base_input(0.35, vec![]), |ui| {
                let state = ChromeState {
                    doc_title: "Eroded Canyon",
                    theme_mode: mode,
                    active_preset: Some(PresetKind::ErodedCanyon),
                    can_undo: false,
                    can_redo: false,
                    can_paste: false,
                    can_group: false,
                    node_count: 8,
                    wire_count: 9,
                    selected_count: 1,
                    sheet_name: "Main",
                    inspected_label: "Output",
                    preview_res: 1024,
                    build_res: 2048,
                    active_layout: LayoutPreset::SplitGraph3D,
                    ui_scale_pct: 100,
                    eval_ms: 42.0,
                    cache_bytes: 16 * 1024 * 1024,
                    eval_progress: prog,
                    status_msg: Some("Ready"),
                    open_tabs: [true; 7],
                    detached_tabs: [false; 7],
                };
                status_h = chrome::show_status_bar(ui, &state, &mut actions).rect.height();
            });
            out.textures_delta.clear();
            assert!((status_h - 24.0).abs() < 1.5, "Status bar height must stay 24px, got {status_h}");
            assert!(actions.is_empty());
        }
    }

    // Verify clicking the Cancel (X) button next to the progress bar emits ChromeAction::CancelEval.
    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut out = ctx.run_ui(base_input(0.1, vec![]), |ui| {
        let state = ChromeState {
            doc_title: "Eroded Canyon",
            theme_mode: ThemeMode::Dark,
            active_preset: Some(PresetKind::ErodedCanyon),
            can_undo: false,
            can_redo: false,
            can_paste: false,
            can_group: false,
            node_count: 8,
            wire_count: 9,
            selected_count: 1,
            sheet_name: "Main",
            inspected_label: "Output",
            preview_res: 1024,
            build_res: 2048,
            active_layout: LayoutPreset::SplitGraph3D,
            ui_scale_pct: 100,
            eval_ms: 42.0,
            cache_bytes: 16 * 1024 * 1024,
            eval_progress: Some(("DropletErosion", 0.55)),
            status_msg: Some("Ready"),
            open_tabs: [true; 7],
            detached_tabs: [false; 7],
        };
        let mut actions = Vec::new();
        chrome::show_status_bar(ui, &state, &mut actions);
    });
    out.textures_delta.clear();

    // Locate the "Cancel Evaluation" button via the rendered shapes/text:
    // status bar sits at y = [696..720] in 1280x720; click on the small X right after the percentage label.
    let mut found_pct_max_x: Option<f32> = None;
    let mut status_cy = 708.0;
    for clipped in &out.shapes {
        if let egui::epaint::Shape::Text(t) = &clipped.shape {
            if t.galley.job.text.contains("55%") {
                let r = egui::Rect::from_min_size(t.pos, t.galley.size());
                found_pct_max_x = Some(r.right());
                status_cy = r.center().y;
            }
        }
    }
    let cancel_pos = pos2(found_pct_max_x.expect("Progress percentage text must render") + 14.0, status_cy);
    let mut actions = Vec::new();
    let click_events = vec![
        egui::Event::PointerMoved(cancel_pos),
        egui::Event::PointerButton {
            pos: cancel_pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
        egui::Event::PointerButton {
            pos: cancel_pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        },
    ];
    let mut out2 = ctx.run_ui(base_input(0.2, click_events), |ui| {
        let state = ChromeState {
            doc_title: "Eroded Canyon",
            theme_mode: ThemeMode::Dark,
            active_preset: Some(PresetKind::ErodedCanyon),
            can_undo: false,
            can_redo: false,
            can_paste: false,
            can_group: false,
            node_count: 8,
            wire_count: 9,
            selected_count: 1,
            sheet_name: "Main",
            inspected_label: "Output",
            preview_res: 1024,
            build_res: 2048,
            active_layout: LayoutPreset::SplitGraph3D,
            ui_scale_pct: 100,
            eval_ms: 42.0,
            cache_bytes: 16 * 1024 * 1024,
            eval_progress: Some(("DropletErosion", 0.55)),
            status_msg: Some("Ready"),
            open_tabs: [true; 7],
            detached_tabs: [false; 7],
        };
        chrome::show_status_bar(ui, &state, &mut actions);
    });
    out2.textures_delta.clear();
    assert!(
        actions.contains(&ChromeAction::CancelEval),
        "Clicking Cancel (X) next to progress bar must emit ChromeAction::CancelEval (clicked {cancel_pos:?})"
    );
}

#[test]
fn test_optimize_arrange_and_fit_all_nodes_headless() {
    use orogenax::graph::ops::{estimate_node_size, optimize_and_arrange_snarl};
    use orogenax::graph::node::SocketType;

    let mut snarl = egui_snarl::Snarl::new();
    // Overlapping messy nodes + disconnected island + dangling reroute + redundant reroute chain
    let m1 = snarl.insert_node(pos2(400.0, 300.0), TerrainNode::default_mountain());
    let p1 = snarl.insert_node(pos2(410.0, 305.0), TerrainNode::default_perlin());
    let rr_a = snarl.insert_node(pos2(420.0, 310.0), TerrainNode::Reroute { socket: SocketType::Heightfield });
    let rr_b = snarl.insert_node(pos2(430.0, 315.0), TerrainNode::Reroute { socket: SocketType::Heightfield });
    let rr_dangling = snarl.insert_node(pos2(440.0, 320.0), TerrainNode::Reroute { socket: SocketType::Heightfield });
    let comb = snarl.insert_node(pos2(120.0, 80.0), TerrainNode::default_combine());
    let out = snarl.insert_node(pos2(50.0, 50.0), TerrainNode::Output);
    let island = snarl.insert_node(pos2(900.0, -400.0), TerrainNode::default_voronoi());

    snarl.connect(OutPinId { node: m1, output: 0 }, InPinId { node: rr_a, input: 0 });
    snarl.connect(OutPinId { node: rr_a, output: 0 }, InPinId { node: rr_b, input: 0 });
    snarl.connect(OutPinId { node: rr_b, output: 0 }, InPinId { node: comb, input: 0 });
    snarl.connect(OutPinId { node: p1, output: 0 }, InPinId { node: comb, input: 1 });
    snarl.connect(OutPinId { node: comb, output: 0 }, InPinId { node: out, input: 0 });

    let grid = 16.0;
    let stats = optimize_and_arrange_snarl(&mut snarl, &HashMap::new(), grid);
    assert!(
        stats.reroutes_cleaned >= 2,
        "Expected dangling + redundant reroute cleanup, got {}",
        stats.reroutes_cleaned
    );
    assert!(snarl.get_node(rr_dangling).is_none());
    for real in [m1, p1, comb, out, island] {
        assert!(snarl.get_node(real).is_some());
    }

    // Left-to-right ordering and Output pinned rightmost in its component
    let xm1 = snarl.get_node_info(m1).unwrap().pos.x;
    let xp1 = snarl.get_node_info(p1).unwrap().pos.x;
    let xc = snarl.get_node_info(comb).unwrap().pos.x;
    let xo = snarl.get_node_info(out).unwrap().pos.x;
    assert!(xm1 < xc && xp1 < xc && xc < xo, "Bad layering: m1={xm1} p1={xp1} c={xc} o={xo}");

    // Grid snapping & zero bounding-box overlap
    let rects: Vec<(NodeId, egui::Rect)> = snarl
        .node_ids()
        .map(|(id, n)| {
            let p = snarl.get_node_info(id).unwrap().pos;
            assert!((p.x % grid).abs() < 1e-3 && (p.y % grid).abs() < 1e-3, "Unsnapped pos {p:?}");
            (id, egui::Rect::from_min_size(p, estimate_node_size(n, true)))
        })
        .collect();
    for i in 0..rects.len() {
        for j in (i + 1)..rects.len() {
            assert!(
                !rects[i].1.intersects(rects[j].1),
                "Nodes {:?} ({:?}) and {:?} ({:?}) overlap!",
                rects[i].0,
                rects[i].1,
                rects[j].0,
                rects[j].1
            );
        }
    }

    // Headless Fit-All test: pan wildly off-screen, trigger pending_fit_all, verify frame 1 & frame 2 persist centered
    let ctx = egui::Context::default();
    let style = theme::snarl_style(ThemeMode::Dark);
    let mut canvas = SnarlCanvasState::default();
    canvas.last_transform = egui::emath::TSTransform::new(Vec2::new(50000.0, -40000.0), 1.0);
    canvas.pending_fit_all = true;

    let mut selected = None;
    let mut selected_set = HashSet::new();
    let mut inspected = None;
    let mut inspected_sheet = 0;
    let mut graph_changed = false;
    let mut expand_req = None;
    let mut save_macro_req = None;

    for frame in 0..2 {
        let mut out_ui = ctx.run_ui(base_input(0.016 * (frame + 1) as f64, vec![]), |ui| {
            show_snarl_with_marquee(
                ui,
                &mut snarl,
                &style,
                "fit-all-test",
                &mut selected,
                &mut selected_set,
                0,
                &mut inspected,
                &mut inspected_sheet,
                &mut canvas,
                &mut graph_changed,
                &mut expand_req,
                &mut save_macro_req,
                None,
            );
        });
        out_ui.textures_delta.clear();
        assert!(!canvas.pending_fit_all, "pending_fit_all must clear on frame {frame}");
        assert!(canvas.last_canvas_rect.is_positive());
        let mut screen_bb = egui::Rect::NOTHING;
        for (_, r) in &canvas.node_screen_rects {
            screen_bb = if screen_bb.is_positive() { screen_bb.union(*r) } else { *r };
        }
        assert!(screen_bb.is_positive());
        let expanded = canvas.last_canvas_rect.expand(4.0);
        assert!(
            expanded.contains(screen_bb.left_top()) && expanded.contains(screen_bb.right_bottom()),
            "Frame {frame}: fitted bb {screen_bb:?} must sit inside canvas {:?}",
            canvas.last_canvas_rect
        );
        let center_err = (screen_bb.center() - canvas.last_canvas_rect.center()).length();
        assert!(
            center_err < 120.0,
            "Frame {frame}: expected centered graph, got center_err={center_err}"
        );
    }
}

#[test]
fn test_app_svg_icon_rasterizes_and_renders_in_titlebar() {
    let icon = orogenax::ui::icons::app_icon_data().expect("embedded SVG icon must rasterize");
    assert_eq!(icon.width, 64);
    assert_eq!(icon.height, 64);
    assert_eq!(icon.rgba.len(), 64 * 64 * 4);
    let visible_pixels = icon
        .rgba
        .chunks_exact(4)
        .filter(|px| px[3] > 200)
        .count();
    assert!(
        visible_pixels > 2000,
        "Expected solid badge icon pixels, got {visible_pixels}"
    );
    let bright_peak_pixels = icon
        .rgba
        .chunks_exact(4)
        .filter(|px| px[3] > 200 && px[0] > 180 && px[1] > 180 && px[2] > 180)
        .count();
    assert!(
        bright_peak_pixels > 100,
        "Expected bright alpine peak pixels in icon, got {bright_peak_pixels}"
    );

    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut actions = Vec::new();
    let mut out = ctx.run_ui(base_input(0.1, vec![]), |ui| {
        let state = ChromeState {
            doc_title: "Alpine Peak",
            theme_mode: ThemeMode::Dark,
            active_preset: Some(PresetKind::AlpinePeaks),
            can_undo: false,
            can_redo: false,
            can_paste: false,
            can_group: false,
            node_count: 5,
            wire_count: 4,
            selected_count: 0,
            sheet_name: "Main",
            inspected_label: "Output",
            preview_res: 1024,
            build_res: 2048,
            active_layout: LayoutPreset::SplitGraph3D,
            ui_scale_pct: 100,
            eval_ms: 12.0,
            cache_bytes: 0,
            eval_progress: None,
            status_msg: None,
            open_tabs: [true; 7],
            detached_tabs: [false; 7],
        };
        chrome::show_title_bar(ui, &state, &mut actions);
    });
    out.textures_delta.clear();
    assert!(
        orogenax::ui::icons::brand_icon_texture(&ctx).is_some(),
        "brand_icon_texture must load and cache in egui context"
    );
}

#[test]
fn test_macro_dive_in_exposed_params_and_prefs_roundtrip() {
    use orogenax::core::AppPreferences;
    use orogenax::graph::macro_def::ExposedMacroParam;
    use orogenax::graph::{collapse_to_group, MacroDef};
    use orogenax::ui::inspector::show_inspector_pane_full;
    use orogenax::ui::viewport_bar::show_viewport_bar;
    use orogenax::viewport::camera::OrbitCamera;
    use orogenax::viewport::{EnvironmentPreset, ViewportSettings};

    // 1. AppPreferences round-trip
    let tmp_dir = std::env::temp_dir().join("orogenax_prefs_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let prefs_path = tmp_dir.join("prefs.json");
    let prefs = AppPreferences {
        window_maximized: false,
        window_fullscreen: true,
        window_size: [1600.0, 900.0],
        theme_mode: ThemeMode::Light,
        ui_scale_pct: 125,
    };
    prefs.save_to_path(&prefs_path).expect("save prefs");
    let loaded = AppPreferences::load_from_path(&prefs_path);
    assert_eq!(loaded, prefs);
    let _ = std::fs::remove_file(&prefs_path);

    // 2. MacroDef exposed_params round-trip
    let mut snarl = egui_snarl::Snarl::new();
    let p_id = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let f_id = snarl.insert_node(pos2(180.0, 0.0), TerrainNode::default_fracture());
    snarl.connect(
        OutPinId { node: p_id, output: 0 },
        InPinId { node: f_id, input: 0 },
    );
    let mut sel = std::collections::HashSet::new();
    sel.insert(p_id);
    sel.insert(f_id);
    let gid = collapse_to_group(&mut snarl, &sel, "TestMacro".to_string()).expect("collapse");
    let TerrainNode::Group { def_json, .. } = snarl.get_node_mut(gid).unwrap() else {
        panic!("expected Group");
    };
    let mut def: MacroDef = serde_json::from_str(def_json.as_str()).expect("decode macro");
    let (inner_id, _) = def
        .snarl
        .node_ids()
        .find(|(_, n)| matches!(n, TerrainNode::Fracture { .. }))
        .expect("Fracture inside macro");
    def.exposed_params.push(ExposedMacroParam {
        node_id: inner_id,
        param_key: "depth".to_string(),
        label: "Crack Depth".to_string(),
    });
    *def_json = serde_json::to_string(&def).expect("re-encode macro");
    let def_back: MacroDef = serde_json::from_str(def_json.as_str()).expect("decode round-trip");
    assert_eq!(def_back.exposed_params.len(), 1);
    assert_eq!(def_back.exposed_params[0].param_key, "depth");

    // 3. Headless UI smoke check: ViewportBarActions + DesertSun + Inspector telemetry + Group exposed params
    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut vp_settings = ViewportSettings::default();
    vp_settings.apply_env_preset(EnvironmentPreset::DesertSun);
    let mut camera = OrbitCamera::default();
    let preview = Preview2D::default();
    let mut out = ctx.run_ui(base_input(0.2, vec![]), |ui| {
        let bar_actions = show_viewport_bar(ui, &mut vp_settings, &mut camera, "Test", false);
        assert!(!bar_actions.capture_png);
        let node_mut = snarl.get_node_mut(gid);
        let _insp = show_inspector_pane_full(
            ui,
            Some(gid),
            node_mut,
            &[],
            None,
            None,
            Some(&preview),
            Some(&preview.elev_hist),
            |_| {},
        );
    });
    out.textures_delta.clear();
}

#[test]
fn test_node_categories_reorganized_and_library_renders_headless() {
    use orogenax::graph::node::NodeCategory;
    use orogenax::ui::library::{show_node_library, NodeLibraryState};

    let catalog = TerrainNode::catalog();
    assert_eq!(NodeCategory::ALL.len(), 11);
    for &cat in NodeCategory::ALL {
        let count = catalog.iter().filter(|e| e.category == cat).count();
        assert!(count > 0, "Category {:?} must contain at least one node", cat);
    }
    for entry in catalog {
        let instance = (entry.make)();
        assert_eq!(
            entry.category,
            instance.category(),
            "Catalog entry '{}' category {:?} does not match instance category {:?}",
            entry.name,
            entry.category,
            instance.category()
        );
        assert!(
            entry.description.trim().len() >= 15,
            "Catalog entry '{}' must have a helpful tooltip description",
            entry.name
        );
        assert!(
            instance.description().trim().len() >= 15,
            "TerrainNode '{}' must have a helpful description()",
            entry.name
        );
    }

    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut state = NodeLibraryState::default();
    let mut out = ctx.run_ui(base_input(0.3, vec![]), |ui| {
        let _ = show_node_library(ui, &mut state);
    });
    out.textures_delta.clear();
    // Collapse one category and filter by another
    state.collapsed_categories.insert(NodeCategory::Modifier);
    state.query = "frac".to_string();
    let mut out2 = ctx.run_ui(base_input(0.4, vec![]), |ui| {
        let _ = show_node_library(ui, &mut state);
    });
    out2.textures_delta.clear();
}

#[test]
fn test_inspector_enum_hover_arrow_cycles_mode() {
    use orogenax::graph::node::CombineMode;
    use orogenax::ui::inspector::{is_enum_dropdown_hovered, show_inspector_pane};

    let ctx = egui::Context::default();
    theme::apply_theme(&ctx, ThemeMode::Dark);
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    let combine_id = doc.snarl.insert_node(
        pos2(0.0, 0.0),
        TerrainNode::Combine {
            mode: CombineMode::Add,
            ratio: 0.4,
            smoothness: 0.15,
        },
    );

    let run_frame = |time: f64, events: Vec<egui::Event>, node: &mut TerrainNode| {
        let mut changed = false;
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), Vec2::new(340.0, 600.0))),
                time: Some(time),
                events,
                ..Default::default()
            },
            |ui| {
                let res = show_inspector_pane(ui, Some(combine_id), Some(node), &[], None, None);
                changed = res.params_changed;
            },
        );
        out.textures_delta.clear();
        changed
    };

    let node = doc.snarl.get_node_mut(combine_id).unwrap();
    // Frame 1: initial layout registers enum hover rects
    let _ = run_frame(0.1, vec![], node);

    // Retrieve the registered Mode dropdown rect directly from temp data
    let mode_rect = ctx.data(|d| {
        d.get_temp::<Vec<Rect>>(egui::Id::unique("orogenax-insp-enum-rects"))
            .and_then(|v| v.first().copied())
    });
    let mode_pos = mode_rect
        .expect("Mode enum dropdown rect must be registered")
        .center();

    // Frame 2: hover over the Mode dropdown
    let _ = run_frame(0.2, vec![egui::Event::PointerMoved(mode_pos)], node);
    assert!(
        is_enum_dropdown_hovered(&ctx),
        "Hovering over Mode dropdown must set enum hover state"
    );

    // Frame 3: press ArrowDown -> Add -> Subtract
    let changed_down = run_frame(
        0.3,
        vec![
            egui::Event::PointerMoved(mode_pos),
            egui::Event::Key {
                key: Key::ArrowDown,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
        ],
        node,
    );
    assert!(changed_down, "ArrowDown while hovering Mode must change param");
    assert!(matches!(
        node,
        TerrainNode::Combine {
            mode: CombineMode::Subtract,
            ..
        }
    ));

    // Frame 4: press ArrowUp -> Subtract -> Add
    let changed_up1 = run_frame(
        0.4,
        vec![
            egui::Event::PointerMoved(mode_pos),
            egui::Event::Key {
                key: Key::ArrowUp,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
        ],
        node,
    );
    assert!(changed_up1, "ArrowUp while hovering Mode must change param");
    assert!(matches!(
        node,
        TerrainNode::Combine {
            mode: CombineMode::Add,
            ..
        }
    ));

    // Frame 5: press ArrowUp again -> wrap around to Power
    let changed_up2 = run_frame(
        0.5,
        vec![
            egui::Event::PointerMoved(mode_pos),
            egui::Event::Key {
                key: Key::ArrowUp,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
        ],
        node,
    );
    assert!(changed_up2, "ArrowUp on first variant must wrap around");
    assert!(matches!(
        node,
        TerrainNode::Combine {
            mode: CombineMode::Power,
            ..
        }
    ));

    // Frame 6: move pointer away -> no longer hovered
    let _ = run_frame(0.6, vec![egui::Event::PointerMoved(pos2(330.0, 580.0))], node);
    assert!(
        !is_enum_dropdown_hovered(&ctx),
        "Moving away from Mode dropdown must clear hover state"
    );
}

#[test]
fn test_clipboard_text_roundtrip_and_centroid() {
    use orogenax::graph::ops::{copy_nodes_with_flags, paste_nodes_with_flags, GraphClipboard};
    use orogenax::graph::{GraphDoc, NodeFlags};

    let mut doc = GraphDoc::default();
    let p = doc.snarl.insert_node(pos2(100.0, 200.0), TerrainNode::default_perlin());
    let b = doc.snarl.insert_node(pos2(300.0, 400.0), TerrainNode::default_blur());
    doc.snarl.connect(OutPinId { node: p, output: 0 }, InPinId { node: b, input: 0 });
    doc.node_flags.insert(
        GraphDoc::node_flag_key(0, b),
        NodeFlags {
            bypassed: true,
            ..Default::default()
        },
    );

    let sel: HashSet<NodeId> = [p, b].into_iter().collect();
    let clip = copy_nodes_with_flags(&doc.snarl, &sel, Some(&doc.node_flags), 0);
    assert_eq!(clip.nodes.len(), 2);
    assert_eq!(clip.wires.len(), 1);
    let c = clip.centroid().expect("centroid");
    assert!((c.x - 200.0).abs() < 1e-3 && (c.y - 300.0).abs() < 1e-3);

    let text = clip.to_clipboard_text().expect("serialize clipboard");
    assert!(text.starts_with(orogenax::graph::ops::CLIPBOARD_PREFIX));
    let parsed = GraphClipboard::from_clipboard_text(&text).expect("deserialize clipboard");
    assert_eq!(parsed.nodes.len(), 2);
    assert_eq!(parsed.wires.len(), 1);

    let mut doc2 = GraphDoc::default();
    let initial_wires = doc2.snarl.wires().count();
    let pasted = paste_nodes_with_flags(
        &mut doc2.snarl,
        &parsed,
        Vec2::new(50.0, -50.0),
        Some(&mut doc2.node_flags),
        0,
    );
    assert_eq!(pasted.len(), 2);
    assert_eq!(doc2.snarl.wires().count(), initial_wires + 1);
    let bypassed_count = doc2.node_flags.values().filter(|f| f.bypassed).count();
    assert_eq!(bypassed_count, 1, "NodeFlags.bypassed should survive clipboard round-trip");
    assert!(GraphClipboard::from_clipboard_text("not a graph clipboard").is_none());
}

#[test]
fn test_paste_target_mouse_inside_or_node_bounds_center() {
    use orogenax::graph::ops::compute_paste_target;
    use orogenax::graph::GraphDoc;

    let mut doc = GraphDoc::default();
    doc.snarl = egui_snarl::Snarl::new();
    let n1 = doc.snarl.insert_node(pos2(100.0, 200.0), TerrainNode::default_perlin());
    let n2 = doc.snarl.insert_node(pos2(500.0, 400.0), TerrainNode::default_blur());
    let mut sizes = HashMap::new();
    sizes.insert(n1, Vec2::new(100.0, 100.0));
    sizes.insert(n2, Vec2::new(100.0, 100.0));

    // Union bounds: [100..600, 200..500] -> center = (350, 350)
    let canvas_rect = Rect::from_min_max(pos2(0.0, 50.0), pos2(1000.0, 650.0));
    let xform = egui::emath::TSTransform::new(Vec2::new(20.0, 30.0), 2.0);

    // Mouse inside node graph -> transforms cursor screen pos to graph space
    let inside_target = compute_paste_target(
        Some(pos2(220.0, 230.0)),
        canvas_rect,
        xform,
        &doc.snarl,
        &sizes,
        false,
    );
    assert!((inside_target.x - 100.0).abs() < 1e-3 && (inside_target.y - 100.0).abs() < 1e-3);

    // Mouse outside node graph -> center of current node bounds (350, 350)
    let outside_target = compute_paste_target(
        Some(pos2(1200.0, 200.0)),
        canvas_rect,
        xform,
        &doc.snarl,
        &sizes,
        false,
    );
    assert!((outside_target.x - 350.0).abs() < 1e-3 && (outside_target.y - 350.0).abs() < 1e-3);

    // No pointer pos -> center of current node bounds (350, 350)
    let none_target = compute_paste_target(None, canvas_rect, xform, &doc.snarl, &sizes, false);
    assert!((none_target.x - 350.0).abs() < 1e-3 && (none_target.y - 350.0).abs() < 1e-3);
}

