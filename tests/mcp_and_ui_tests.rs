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
                lock_transform: None,
                to_global: egui::emath::TSTransform::IDENTITY,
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
                    lock_transform: None,
                    to_global: egui::emath::TSTransform::IDENTITY,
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
                    can_group: false,
                    node_count: 10,
                    wire_count: 9,
                    selected_count: 1,
                    sheet_name: "Main",
                    inspected_label: "Output",
                    preview_res: 512,
                    build_res: 2048,
                    eval_ms: 4.2,
                    cache_bytes: 16 * 1024 * 1024,
                    eval_progress: None,
                    status_msg: Some("Ready"),
                    open_tabs: [true; 7],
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
    for preset in [
        LayoutPreset::SplitGraph3D,
        LayoutPreset::FullGraph,
        LayoutPreset::ViewportFocus,
    ] {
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
    let mut out = ctx.run_ui(base_input(0.0, vec![]), |ui| {
        let state = ChromeState {
            doc_title: "Alpine Peaks",
            theme_mode: ThemeMode::Dark,
            active_preset: Some(PresetKind::AlpinePeaks),
            can_undo: false,
            can_redo: false,
            can_group: false,
            node_count: 10,
            wire_count: 9,
            selected_count: 1,
            sheet_name: "Main",
            inspected_label: "Output",
            preview_res: 512,
            build_res: 2048,
            eval_ms: 3.1,
            cache_bytes: 24 * 1024 * 1024,
            eval_progress: None,
            status_msg: Some("Ready"),
            open_tabs: [true; 7],
        };
        let mut actions = Vec::new();
        let resp = chrome::show_status_bar(ui, &state, &mut actions);
        status_ok = resp.rect.height() >= 20.0;
    });
    out.textures_delta.clear();
    assert!(status_ok);
}
