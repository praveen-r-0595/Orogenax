use std::collections::HashSet;

use eframe::egui::pos2;
use egui_snarl::{InPinId, OutPinId, Snarl};

use orogenax::engine::buffers::{read_color_field, read_scalar_field};
use orogenax::engine::sculpt::apply_sculpt_dab;
use orogenax::engine::GpuEngine;
use orogenax::export::heightmap::{save_heightmap_png16, save_heightmap_r16, save_rgba_png};
use orogenax::export::{export_game_pack, ExportSettings, NormalConvention};
use orogenax::graph::node::{BrushKind, SocketType, SplineKind, TerrainNode};
use orogenax::graph::presets::{build_preset, PresetKind};
use orogenax::graph::{
    can_connect, collapse_to_group, expand_group, instantiate_macro, topo_order, GraphDoc,
    HistoryStack, MacroDef,
};
use orogenax::viewport::camera::OrbitCamera;
use orogenax::viewport::raycast::raycast_heightfield;
use orogenax::viewport::{ViewportRenderer, ViewportSettings};

#[test]
fn test_graph_cycle_and_serialization() {
    let mut snarl = Snarl::new();
    let a = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let b = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_warp());
    let c = snarl.insert_node(pos2(400.0, 0.0), TerrainNode::default_color_ramp());

    // Valid heightfield connections
    assert!(can_connect(
        &snarl,
        OutPinId { node: a, output: 0 },
        InPinId { node: b, input: 0 }
    ));
    snarl.connect(OutPinId { node: a, output: 0 }, InPinId { node: b, input: 0 });

    // Cycle should be rejected
    assert!(!can_connect(
        &snarl,
        OutPinId { node: b, output: 0 },
        InPinId { node: a, input: 0 }
    ));

    // Self-loop rejected
    assert!(!can_connect(
        &snarl,
        OutPinId { node: b, output: 0 },
        InPinId { node: b, input: 0 }
    ));

    // Connect b -> c (ColorRamp)
    snarl.connect(OutPinId { node: b, output: 0 }, InPinId { node: c, input: 0 });

    // Incompatible type: ColorRamp output (Color) -> Warp input (Heightfield)
    assert!(!can_connect(
        &snarl,
        OutPinId { node: c, output: 0 },
        InPinId { node: b, input: 0 }
    ));

    let order = topo_order(&snarl);
    assert_eq!(order.len(), 3);
    let pos_a = order.iter().position(|&id| id == a).unwrap();
    let pos_b = order.iter().position(|&id| id == b).unwrap();
    let pos_c = order.iter().position(|&id| id == c).unwrap();
    assert!(pos_a < pos_b && pos_b < pos_c);

    // JSON roundtrip on all 3 presets
    let tmp_dir = std::env::temp_dir().join("matgen_test_graph_rt");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    for preset in PresetKind::all() {
        let doc = build_preset(*preset);
        let path = tmp_dir.join(format!("{}.tgraph.json", preset.label().replace(' ', "_")));
        doc.save_to_file(&path).unwrap();
        let loaded = GraphDoc::load_from_file(&path).unwrap();
        assert_eq!(doc.snarl.node_ids().count(), loaded.snarl.node_ids().count());
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_all_21_nodes_gpu_headless() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();

    // All 6 primitives
    let n_perlin = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let n_ridged = snarl.insert_node(pos2(0.0, 100.0), TerrainNode::default_ridged());
    let n_voronoi = snarl.insert_node(pos2(0.0, 200.0), TerrainNode::default_voronoi());
    let n_mountain = snarl.insert_node(pos2(0.0, 300.0), TerrainNode::default_mountain());
    let n_crater = snarl.insert_node(pos2(0.0, 400.0), TerrainNode::default_crater());
    let n_gradient = snarl.insert_node(pos2(0.0, 500.0), TerrainNode::default_gradient());

    // All 6 modifiers
    let n_combine1 = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_combine());
    let n_combine2 = snarl.insert_node(pos2(200.0, 200.0), TerrainNode::default_combine());
    let n_combine3 = snarl.insert_node(pos2(200.0, 400.0), TerrainNode::default_combine());
    let n_warp = snarl.insert_node(pos2(400.0, 100.0), TerrainNode::default_warp());
    let n_terrace = snarl.insert_node(pos2(400.0, 250.0), TerrainNode::default_terrace());
    let mut clamp_node = TerrainNode::default_clamp();
    if let TerrainNode::Clamp { normalize, .. } = &mut clamp_node {
        *normalize = true;
    }
    let n_clamp = snarl.insert_node(pos2(400.0, 400.0), clamp_node);
    let n_blur = snarl.insert_node(pos2(600.0, 100.0), TerrainNode::default_blur());
    let n_transform = snarl.insert_node(pos2(600.0, 250.0), TerrainNode::default_transform());

    // Both erosion nodes
    let n_hydraulic = snarl.insert_node(pos2(800.0, 100.0), TerrainNode::default_hydraulic());
    let n_thermal = snarl.insert_node(pos2(800.0, 250.0), TerrainNode::default_thermal());

    // All 4 masks
    let n_slope = snarl.insert_node(pos2(1000.0, 0.0), TerrainNode::default_slope_mask());
    let n_height = snarl.insert_node(pos2(1000.0, 120.0), TerrainNode::default_height_mask());
    let n_curv = snarl.insert_node(pos2(1000.0, 240.0), TerrainNode::default_curvature_mask());
    let n_ao = snarl.insert_node(pos2(1000.0, 360.0), TerrainNode::default_ao());

    // Color nodes + Output
    let n_ramp1 = snarl.insert_node(pos2(1200.0, 0.0), TerrainNode::default_color_ramp());
    let n_ramp2 = snarl.insert_node(pos2(1200.0, 120.0), TerrainNode::default_color_ramp());
    let n_blend = snarl.insert_node(pos2(1400.0, 60.0), TerrainNode::default_color_blend());
    let n_out = snarl.insert_node(pos2(1600.0, 100.0), TerrainNode::Output);

    let wire = |s: &mut Snarl<TerrainNode>, a, ao, b, bi| {
        s.connect(OutPinId { node: a, output: ao }, InPinId { node: b, input: bi });
    };
    wire(&mut snarl, n_perlin, 0, n_combine1, 0);
    wire(&mut snarl, n_ridged, 0, n_combine1, 1);
    wire(&mut snarl, n_voronoi, 0, n_combine2, 0);
    wire(&mut snarl, n_mountain, 0, n_combine2, 1);
    wire(&mut snarl, n_crater, 0, n_combine3, 0);
    wire(&mut snarl, n_gradient, 0, n_combine3, 1);

    wire(&mut snarl, n_combine1, 0, n_warp, 0);
    wire(&mut snarl, n_combine2, 0, n_warp, 1);
    wire(&mut snarl, n_warp, 0, n_terrace, 0);
    wire(&mut snarl, n_combine3, 0, n_clamp, 0);
    wire(&mut snarl, n_terrace, 0, n_blur, 0);
    wire(&mut snarl, n_clamp, 0, n_transform, 0);

    wire(&mut snarl, n_blur, 0, n_hydraulic, 0);
    wire(&mut snarl, n_hydraulic, 0, n_thermal, 0);

    wire(&mut snarl, n_thermal, 0, n_slope, 0);
    wire(&mut snarl, n_thermal, 0, n_height, 0);
    wire(&mut snarl, n_thermal, 0, n_curv, 0);
    wire(&mut snarl, n_thermal, 0, n_ao, 0);

    wire(&mut snarl, n_thermal, 0, n_ramp1, 0);
    wire(&mut snarl, n_transform, 0, n_ramp2, 0);
    wire(&mut snarl, n_ramp1, 0, n_blend, 0);
    wire(&mut snarl, n_ramp2, 0, n_blend, 1);
    wire(&mut snarl, n_slope, 0, n_blend, 2);

    wire(&mut snarl, n_thermal, 0, n_out, 0);
    wire(&mut snarl, n_blend, 0, n_out, 1);
    wire(&mut snarl, n_slope, 0, n_out, 2);
    wire(&mut snarl, n_height, 0, n_out, 3);
    wire(&mut snarl, n_curv, 0, n_out, 4);
    wire(&mut snarl, n_ao, 0, n_out, 5);

    let doc = GraphDoc {
        snarl,
        selected: Some(n_out),
        inspected: Some((n_out, 0)),
        preview_res: 128,
        build_res: 128,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    let res1 = engine.evaluate(&doc, 128);
    assert!(res1.nodes_dispatched >= 22);
    assert_eq!(res1.cache_hits, 0);

    // Second eval with no changes must hit cache for all nodes
    let res2 = engine.evaluate(&doc, 128);
    assert_eq!(res2.nodes_dispatched, 0);
    assert!(res2.cache_hits >= 22);

    // Check every scalar output for finite values and expected simulation deltas
    let pre_hyd = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_blur, 0).unwrap());
    let post_hyd = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_hydraulic, 0).unwrap());
    let flow = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_hydraulic, 1).unwrap());
    let wear = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_hydraulic, 2).unwrap());
    let dep = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_hydraulic, 3).unwrap());
    let post_thm = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_thermal, 0).unwrap());
    let talus = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_thermal, 1).unwrap());

    for arr in [&pre_hyd, &post_hyd, &flow, &wear, &dep, &post_thm, &talus] {
        assert_eq!(arr.len(), 128 * 128);
        assert!(arr.iter().all(|v| v.is_finite()), "Found NaN or Inf in GPU output");
    }

    assert!(pre_hyd.iter().zip(post_hyd.iter()).any(|(a, b)| (a - b).abs() > 1e-5), "Hydraulic erosion must modify heightfield");
    assert!(flow.iter().any(|&v| v > 1e-4), "Hydraulic flow mask should be non-zero");
    assert!(wear.iter().any(|&v| v > 1e-4), "Hydraulic wear mask should be non-zero");
    assert!(dep.iter().any(|&v| v > 1e-4), "Hydraulic deposition mask should be non-zero");
    assert!(post_hyd.iter().zip(post_thm.iter()).any(|(a, b)| (a - b).abs() > 1e-5), "Thermal erosion must modify heightfield");
    assert!(talus.iter().any(|&v| v > 1e-4), "Thermal talus mask should be non-zero");

    // Verify packed color buffer
    let color_bytes = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(n_blend, 0).unwrap());
    assert_eq!(color_bytes.len(), 128 * 128 * 4);
}

#[test]
fn test_universal_game_pack_export() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = build_preset(PresetKind::AlpinePeaks);
    let out_dir = std::env::temp_dir().join("matgen_test_export_pack");
    let _ = std::fs::remove_dir_all(&out_dir);

    let settings = ExportSettings {
        resolution: 128,
        world_size_meters: 1000.0,
        height_scale_meters: 300.0,
        normal_convention: NormalConvention::DirectX,
        mesh_lod: 32,
        ..Default::default()
    };

    let report = export_game_pack(&mut engine, &doc, &out_dir, &settings)
        .expect("Export should succeed");
    assert!(report.files_written.len() >= 9);

    // 1. Verify 16-bit grayscale PNG
    let hm_img = image::open(out_dir.join("heightmap.png")).unwrap();
    assert_eq!(hm_img.color(), image::ColorType::L16);
    assert_eq!(hm_img.width(), 128);
    assert_eq!(hm_img.height(), 128);
    let l16 = hm_img.to_luma16();
    let min_px = *l16.as_raw().iter().min().unwrap();
    let max_px = *l16.as_raw().iter().max().unwrap();
    assert!(max_px > min_px + 1000, "Exported heightmap should have full 16-bit dynamic range");

    // 2. Verify 16-bit .r16 RAW file size
    let r16_len = std::fs::metadata(out_dir.join("heightmap.r16")).unwrap().len();
    assert_eq!(r16_len, 128 * 128 * 2);

    // 3. Verify normal.png, albedo.png, splatmap.png, masks/flow.png
    for rel in ["normal.png", "albedo.png", "splatmap.png", "masks/flow.png"] {
        let img = image::open(out_dir.join(rel)).unwrap();
        assert_eq!(img.width(), 128);
        assert_eq!(img.height(), 128);
    }

    // 4. Verify OBJ vertex and face counts (32x32 grid -> 1024 vertices, 31*31*2 = 1922 faces)
    let obj_txt = std::fs::read_to_string(out_dir.join("terrain.obj")).unwrap();
    let v_count = obj_txt.lines().filter(|l| l.starts_with("v ")).count();
    let f_count = obj_txt.lines().filter(|l| l.starts_with("f ")).count();
    assert_eq!(v_count, 32 * 32);
    assert_eq!(f_count, 31 * 31 * 2);

    // 5. Verify binary glTF 2.0 (.glb) header and chunks
    let glb = std::fs::read(out_dir.join("terrain.glb")).unwrap();
    assert!(glb.len() > 20);
    let magic = u32::from_le_bytes(glb[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(glb[4..8].try_into().unwrap());
    let total_len = u32::from_le_bytes(glb[8..12].try_into().unwrap());
    assert_eq!(magic, 0x4654_6C67); // "glTF"
    assert_eq!(version, 2);
    assert_eq!(total_len as usize, glb.len());

    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let json_type = u32::from_le_bytes(glb[16..20].try_into().unwrap());
    assert_eq!(json_type, 0x4E4F_534A); // "JSON"
    let json_val: serde_json::Value =
        serde_json::from_slice(&glb[20..20 + json_len]).expect("Valid glTF JSON chunk");
    assert_eq!(json_val["asset"]["version"], "2.0");

    // 6. Verify metadata.json
    let meta_txt = std::fs::read_to_string(out_dir.join("metadata.json")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&meta_txt).unwrap();
    assert_eq!(meta["resolution"], 128);
    assert_eq!(meta["normal_convention"], "DirectX");

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn test_viewport_render_pipeline_headless() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = build_preset(PresetKind::AlpinePeaks);
    engine.evaluate(&doc, 64);

    let (height_opt, color_opt, _) = engine.get_output_node_fields(&doc);
    let height_field = height_opt.expect("Height output must exist");
    let dummy_s = engine.dummy_scalar_field(64);
    let dummy_c = engine.dummy_color_field(64);

    let viewport = ViewportRenderer::new(engine.device.clone(), engine.queue.clone());
    let camera = OrbitCamera::default();
    let mut settings = ViewportSettings::default();
    settings.water_enabled = true;
    settings.contours = true;

    viewport.render(
        &camera,
        &settings,
        &height_field,
        color_opt.as_ref(),
        None,
        &dummy_s,
        &dummy_c,
    );
    let _ = engine.device.poll(wgpu::PollType::wait_indefinitely());
}

#[test]
fn test_undo_redo_and_coalescing() {
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    let mut history = HistoryStack::new(16);

    // Discrete edit
    let orig_count = doc.snarl.node_ids().count();
    history.push_discrete(doc.clone());
    let added = doc.snarl.insert_node(pos2(50.0, 50.0), TerrainNode::default_blur());
    assert_eq!(doc.snarl.node_ids().count(), orig_count + 1);
    assert!(history.can_undo());

    // Undo restores original node count and enables redo
    assert!(history.undo(&mut doc));
    assert_eq!(doc.snarl.node_ids().count(), orig_count);
    assert!(history.can_redo());

    // Redo re-applies added node
    assert!(history.redo(&mut doc));
    assert!(doc.snarl.get_node(added).is_some());

    // Continuous slider coalescing collapses 5 drags into 1 undo step
    let before_drag = doc.clone();
    for step in 1..=5 {
        history.record_continuous(&before_drag);
        doc.preview_res = 256 + step;
    }
    history.flush_continuous(false);
    assert_eq!(doc.preview_res, 261);

    // Single undo reverts all 5 continuous steps at once
    assert!(history.undo(&mut doc));
    assert_eq!(doc.preview_res, before_drag.preview_res);

    // New discrete edit clears redo future
    history.push_discrete(doc.clone());
    doc.build_res = 4096;
    assert!(!history.can_redo());
}

#[test]
fn test_multi_sheet_cross_sheet_portals_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut doc = GraphDoc {
        snarl: Snarl::new(),
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    // Sheet 0 (Main): Mountain -> PortalOut("hero") ; PortalIn("eroded") -> Output
    let mtn = doc.snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let po_hero = doc.snarl.insert_node(
        pos2(200.0, 0.0),
        TerrainNode::PortalOut {
            name: "hero".to_string(),
            socket: SocketType::Heightfield,
        },
    );
    let pi_eroded = doc.snarl.insert_node(
        pos2(400.0, 0.0),
        TerrainNode::PortalIn {
            name: "eroded".to_string(),
            socket: SocketType::Heightfield,
        },
    );
    let out = doc.snarl.insert_node(pos2(600.0, 0.0), TerrainNode::Output);
    doc.snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: po_hero, input: 0 });
    doc.snarl.connect(OutPinId { node: pi_eroded, output: 0 }, InPinId { node: out, input: 0 });

    // Sheet 1 ("Erosion"): PortalIn("hero") -> ThermalErosion -> PortalOut("eroded")
    let s1 = doc.add_sheet("Erosion".to_string());
    let snarl1 = doc.snarl_at_mut(s1).unwrap();
    let pi_hero = snarl1.insert_node(
        pos2(0.0, 0.0),
        TerrainNode::PortalIn {
            name: "hero".to_string(),
            socket: SocketType::Heightfield,
        },
    );
    let thermal = snarl1.insert_node(pos2(200.0, 0.0), TerrainNode::default_thermal());
    let po_eroded = snarl1.insert_node(
        pos2(400.0, 0.0),
        TerrainNode::PortalOut {
            name: "eroded".to_string(),
            socket: SocketType::Heightfield,
        },
    );
    snarl1.connect(OutPinId { node: pi_hero, output: 0 }, InPinId { node: thermal, input: 0 });
    snarl1.connect(OutPinId { node: thermal, output: 0 }, InPinId { node: po_eroded, input: 0 });

    let eval = engine.evaluate(&doc, 64);
    assert!(eval.nodes_dispatched >= 2);

    let raw_mtn = read_scalar_field(
        &engine.device,
        &engine.queue,
        engine.get_cached_output_in_sheet(0, mtn, 0).unwrap(),
    );
    let (out_h, _, _) = engine.get_output_node_fields(&doc);
    let final_h = read_scalar_field(&engine.device, &engine.queue, &out_h.unwrap());

    assert!(final_h.iter().all(|v| v.is_finite()));
    assert!(
        raw_mtn.iter().zip(final_h.iter()).any(|(a, b)| (a - b).abs() > 1e-5),
        "Cross-sheet portal chain must carry ThermalErosion delta back to Main Output"
    );
}

#[test]
fn test_macro_collapse_save_load_and_expand_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut doc = GraphDoc {
        snarl: Snarl::new(),
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    let mtn = doc.snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let warp = doc.snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_warp());
    let terrace = doc.snarl.insert_node(pos2(400.0, 0.0), TerrainNode::default_terrace());
    let out = doc.snarl.insert_node(pos2(600.0, 0.0), TerrainNode::Output);
    doc.snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: warp, input: 0 });
    doc.snarl.connect(OutPinId { node: warp, output: 0 }, InPinId { node: terrace, input: 0 });
    doc.snarl.connect(OutPinId { node: terrace, output: 0 }, InPinId { node: out, input: 0 });

    engine.evaluate(&doc, 64);
    let (h_before, _, _) = engine.get_output_node_fields(&doc);
    let vals_before = read_scalar_field(&engine.device, &engine.queue, &h_before.unwrap());

    // Collapse warp + terrace into a Group node (between mtn and out)
    let mut sel = HashSet::new();
    sel.insert(warp);
    sel.insert(terrace);
    let gid = collapse_to_group(&mut doc.snarl, &sel, "DetailMacro".to_string())
        .expect("Collapse should succeed");
    assert_eq!(doc.snarl.node_ids().count(), 3); // mtn, gid, out

    engine.clear_cache();
    engine.evaluate(&doc, 64);
    let (h_after, _, _) = engine.get_output_node_fields(&doc);
    let vals_after = read_scalar_field(&engine.device, &engine.queue, &h_after.unwrap());
    assert_eq!(vals_before, vals_after, "Grouped macro must evaluate identically");

    // Save MacroDef to disk and reload/instantiate it
    let tmp_dir = std::env::temp_dir().join("matgen_test_macro");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let macro_path = tmp_dir.join("detail.tmacro.json");
    if let TerrainNode::Group { def_json, .. } = doc.snarl.get_node(gid).unwrap() {
        let def: MacroDef = serde_json::from_str(def_json).unwrap();
        def.save_to_file(&macro_path).unwrap();
        let loaded = MacroDef::load_from_file(&macro_path).unwrap();
        let gid2 = instantiate_macro(&mut doc.snarl, &loaded, pos2(200.0, 200.0)).unwrap();
        assert!(doc.snarl.get_node(gid2).is_some());
        doc.snarl.remove_node(gid2);
    } else {
        panic!("Expected Group node");
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // Expand group back into individual nodes
    let expanded = expand_group(&mut doc.snarl, gid).expect("Expand should succeed");
    assert_eq!(expanded.len(), 2);
    assert_eq!(doc.snarl.node_ids().count(), 4);

    engine.clear_cache();
    engine.evaluate(&doc, 64);
    let (h_exp, _, _) = engine.get_output_node_fields(&doc);
    let vals_exp = read_scalar_field(&engine.device, &engine.queue, &h_exp.unwrap());
    assert_eq!(vals_before, vals_exp, "Expanded nodes must evaluate identically");
}

#[test]
fn test_file_input_png16_r16_and_color_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let tmp_dir = std::env::temp_dir().join("matgen_test_file_input");
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Synthetic 32x32 ramp heightmap & RGBA color texture
    let mut scalar_src = Vec::with_capacity(32 * 32);
    let mut rgba_src = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32 {
        for x in 0..32 {
            scalar_src.push(x as f32 / 31.0);
            rgba_src.extend_from_slice(&[(x * 8) as u8, (y * 8) as u8, 128, 255]);
        }
    }

    let png_path = tmp_dir.join("ramp16.png");
    let r16_path = tmp_dir.join("ramp16.r16");
    let col_path = tmp_dir.join("albedo.png");
    save_heightmap_png16(&png_path, &scalar_src, 32, 32, false).unwrap();
    save_heightmap_r16(&r16_path, &scalar_src, false).unwrap();
    save_rgba_png(&col_path, &rgba_src, 32, 32).unwrap();

    let mut snarl = Snarl::new();
    let n_png = snarl.insert_node(
        pos2(0.0, 0.0),
        TerrainNode::FileInput {
            path: png_path.to_string_lossy().to_string(),
            is_color: false,
            normalize: false,
            invert: false,
            r16_size: 32,
        },
    );
    let n_r16 = snarl.insert_node(
        pos2(0.0, 120.0),
        TerrainNode::FileInput {
            path: r16_path.to_string_lossy().to_string(),
            is_color: false,
            normalize: false,
            invert: true,
            r16_size: 32,
        },
    );
    let n_col = snarl.insert_node(
        pos2(0.0, 240.0),
        TerrainNode::FileInput {
            path: col_path.to_string_lossy().to_string(),
            is_color: true,
            normalize: false,
            invert: false,
            r16_size: 32,
        },
    );

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    engine.evaluate(&doc, 64);

    let png_out = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_png, 0).unwrap());
    let r16_out = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n_r16, 0).unwrap());
    let col_out = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(n_col, 0).unwrap());

    assert!(png_out[0] < 0.02 && png_out[63] > 0.98, "16-bit PNG ramp should span 0..1");
    assert!(r16_out[0] > 0.98 && r16_out[63] < 0.02, "Inverted .r16 ramp should span 1..0");
    assert_eq!(col_out.len(), 64 * 64 * 4);
    assert_eq!(col_out[2], 128);
    assert!(col_out[(64 * 64 - 1) * 4] > 230);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_sculpt_and_mask_paint_brushes_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();

    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let mut sculpt = TerrainNode::default_sculpt();
    if let TerrainNode::Sculpt {
        grid_res,
        delta,
        revision,
        ..
    } = &mut sculpt
    {
        // Exercise Raise, Lower, Smooth, Flatten, Pinch, Erase
        apply_sculpt_dab(delta, *grid_res, [0.5, 0.5], BrushKind::Raise, 0.16, 0.5, 1.0, 0.0, false);
        apply_sculpt_dab(delta, *grid_res, [0.5, 0.5], BrushKind::Raise, 0.16, 0.5, 1.0, 0.0, false);
        apply_sculpt_dab(delta, *grid_res, [0.2, 0.2], BrushKind::Lower, 0.12, 0.5, 0.8, 0.0, false);
        apply_sculpt_dab(delta, *grid_res, [0.5, 0.5], BrushKind::Smooth, 0.16, 0.5, 0.5, 0.0, false);
        apply_sculpt_dab(delta, *grid_res, [0.2, 0.2], BrushKind::Flatten, 0.10, 0.5, 0.5, 0.0, false);
        apply_sculpt_dab(delta, *grid_res, [0.5, 0.5], BrushKind::Pinch, 0.14, 0.5, 0.5, 0.0, false);
        apply_sculpt_dab(delta, *grid_res, [0.2, 0.2], BrushKind::Erase, 0.15, 0.5, 1.0, 0.0, false);
        *revision += 1;
    }
    let sc_id = snarl.insert_node(pos2(200.0, 0.0), sculpt);

    let mut mask_paint = TerrainNode::default_mask_paint();
    if let TerrainNode::MaskPaint {
        grid_res,
        values,
        revision,
        ..
    } = &mut mask_paint
    {
        for _ in 0..8 {
            apply_sculpt_dab(values, *grid_res, [0.5, 0.5], BrushKind::Raise, 0.20, 0.4, 1.0, 0.0, true);
        }
        *revision += 1;
    }
    let mp_id = snarl.insert_node(pos2(200.0, 150.0), mask_paint);

    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: sc_id, input: 0 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 128,
        build_res: 128,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    engine.evaluate(&doc, 128);
    let base = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mtn, 0).unwrap());
    let sculpted = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sc_id, 0).unwrap());
    let painted = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mp_id, 0).unwrap());

    let center = 64 * 128 + 64;
    assert!(sculpted.iter().all(|v| v.is_finite()));
    assert!(sculpted[center] > base[center] + 0.05, "Raise brush must lift terrain center");
    assert!(painted.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    assert!(painted[center] > 0.3, "MaskPaint must paint non-zero peak in [0, 1]");
}

#[test]
fn test_spline_road_and_river_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();

    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let mut river_node = TerrainNode::default_spline();
    if let TerrainNode::Spline {
        kind,
        points,
        width,
        depth,
        ..
    } = &mut river_node
    {
        *kind = SplineKind::River;
        *points = vec![[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]];
        *width = 0.04;
        *depth = 0.2;
    }
    let sp_river = snarl.insert_node(pos2(200.0, 0.0), river_node);

    let mut road_node = TerrainNode::default_spline();
    if let TerrainNode::Spline {
        kind,
        points,
        width,
        depth,
        ..
    } = &mut road_node
    {
        *kind = SplineKind::Road;
        *points = vec![[0.5, 0.1], [0.5, 0.5], [0.5, 0.9]];
        *width = 0.04;
        *depth = 0.2;
    }
    let sp_road = snarl.insert_node(pos2(200.0, 180.0), road_node);

    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: sp_river, input: 0 });
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: sp_road, input: 0 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 128,
        build_res: 128,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    engine.evaluate(&doc, 128);
    let base = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mtn, 0).unwrap());
    let river_h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sp_river, 0).unwrap());
    let river_m = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sp_river, 1).unwrap());
    let river_d = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sp_river, 2).unwrap());
    let road_h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sp_road, 0).unwrap());

    let center = 64 * 128 + 64;
    for arr in [&river_h, &river_m, &river_d, &road_h] {
        assert!(arr.iter().all(|v| v.is_finite()));
    }
    assert!(river_h[center] < base[center] - 0.1, "River spline must carve centerline");
    assert!(river_m[center] > 0.9, "River mask must be near 1.0 on centerline");
    assert!(river_d[center] > 0.9, "River distance field must peak on centerline");
    assert!(
        road_h.iter().zip(base.iter()).any(|(a, b)| (a - b).abs() > 0.01),
        "Road spline must grade terrain elevation along spline"
    );
}

#[test]
fn test_heightfield_raycast_accuracy() {
    let res = 64u32;
    let mut heights = Vec::with_capacity((res * res) as usize);
    for y in 0..res {
        let v = y as f32 / (res - 1) as f32;
        for x in 0..res {
            let u = x as f32 / (res - 1) as f32;
            let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            heights.push((1.0 - d * 1.4).max(0.0));
        }
    }

    let mut cam = OrbitCamera::default();
    cam.target = glam::Vec3::new(0.0, 0.35, 0.0);
    let (ro, rd) = cam.screen_ray(0.0, 0.0, 16.0 / 9.0);
    let hit = raycast_heightfield(ro, rd, &heights, res, 0.65)
        .expect("Ray toward terrain center must hit dome");
    assert!(
        (hit.0[0] - 0.5).abs() < 0.15 && (hit.0[1] - 0.5).abs() < 0.15,
        "Hit UV {:?} should be near center (0.5, 0.5)",
        hit.0
    );
    assert!(hit.1 > 0.5);
}

#[test]
fn test_color_erosion_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();

    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let ramp = snarl.insert_node(pos2(200.0, 120.0), TerrainNode::default_color_ramp());
    let ce = snarl.insert_node(pos2(420.0, 0.0), TerrainNode::default_color_erosion());

    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: ramp, input: 0 });
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: ce, input: 0 });
    snarl.connect(OutPinId { node: ramp, output: 0 }, InPinId { node: ce, input: 1 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 128,
        build_res: 128,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    engine.evaluate(&doc, 128);
    let h_in = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mtn, 0).unwrap());
    let h_out = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(ce, 0).unwrap());
    let c_in = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(ramp, 0).unwrap());
    let c_out = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(ce, 1).unwrap());
    let flow = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(ce, 2).unwrap());

    assert!(h_out.iter().all(|v| v.is_finite()));
    assert!(flow.iter().all(|v| v.is_finite()));
    assert!(h_in.iter().zip(h_out.iter()).any(|(a, b)| (a - b).abs() > 1e-5));
    assert!(flow.iter().any(|&v| v > 1e-4));
    assert_ne!(c_in, c_out, "ColorErosion must advect/tint color buffer");
}

#[test]
fn test_rivers_and_lakes_solver_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();

    let crater = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_crater());
    let rl = snarl.insert_node(pos2(220.0, 0.0), TerrainNode::default_rivers_lakes());
    snarl.connect(OutPinId { node: crater, output: 0 }, InPinId { node: rl, input: 0 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 128,
        build_res: 128,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    engine.evaluate(&doc, 128);
    let h_in = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(crater, 0).unwrap());
    let h_out = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rl, 0).unwrap());
    let river = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rl, 1).unwrap());
    let lake = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rl, 2).unwrap());

    assert!(h_out.iter().all(|v| v.is_finite()));
    assert!(river.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    assert!(lake.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    assert!(lake.iter().any(|&v| v > 0.05), "Crater depression must fill with non-zero lake depth");
    assert!(river.iter().any(|&v| v > 0.2), "Drainage solver must extract river network");
    assert!(h_in.iter().zip(h_out.iter()).any(|(a, b)| (a - b).abs() > 1e-4));
}

#[test]
fn test_snowfield_and_glacier_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();

    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let snow = snarl.insert_node(pos2(220.0, 0.0), TerrainNode::default_snowfield());
    let glacier = snarl.insert_node(pos2(220.0, 150.0), TerrainNode::default_glacier());

    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: snow, input: 0 });
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: glacier, input: 0 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 128,
        build_res: 128,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    engine.evaluate(&doc, 128);
    let base = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mtn, 0).unwrap());
    let snow_h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(snow, 0).unwrap());
    let snow_m = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(snow, 1).unwrap());
    let glac_h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(glacier, 0).unwrap());
    let glac_m = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(glacier, 1).unwrap());

    for arr in [&snow_h, &snow_m, &glac_h, &glac_m] {
        assert!(arr.iter().all(|v| v.is_finite()));
    }
    assert!(snow_m.iter().any(|&v| v > 0.2), "Snowfield must accumulate snow depth mask");
    assert!(snow_h.iter().zip(base.iter()).any(|(a, b)| *a > *b + 0.01), "Snowfield must add positive elevation");
    assert!(glac_m.iter().any(|&v| v > 0.02), "Glacier must form ice mask above snowline");
    assert!(glac_h.iter().zip(base.iter()).any(|(a, b)| *a < *b - 1e-4), "Glacier must abrade bedrock");
}

#[test]
fn test_debris_scatter_point_cloud_gpu() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();

    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let db = snarl.insert_node(pos2(220.0, 0.0), TerrainNode::default_debris_scatter());
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: db, input: 0 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 128,
        build_res: 128,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
    };

    engine.evaluate(&doc, 128);
    let base = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mtn, 0).unwrap());
    let db_h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(db, 0).unwrap());
    let db_m = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(db, 1).unwrap());

    assert!(db_h.iter().all(|v| v.is_finite()));
    assert!(db_m.iter().any(|&v| v > 0.5), "DebrisScatter must stamp non-zero rock density mask");
    assert!(db_h.iter().zip(base.iter()).any(|(a, b)| *a > *b + 1e-4), "DebrisScatter must embed rock relief");

    let pts = engine.get_scatter_points(0, db).expect("Scatter point cloud should be cached");
    assert!(!pts.is_empty(), "Scatter cloud must contain generated rock points");
    for p in pts {
        let nlen = (p.normal[0].powi(2) + p.normal[1].powi(2) + p.normal[2].powi(2)).sqrt();
        assert!((nlen - 1.0).abs() < 0.05, "Scatter point normal must be unit length");
        assert!(p.scale > 0.0);
    }
}
