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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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
        world_bounds: orogenax::core::WorldBounds::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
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

#[test]
fn test_core01_world_bounds_and_heightfield_sampling() {
    use orogenax::core::{HeightField, WorldBounds};

    let bounds = WorldBounds {
        origin_xz_m: glam::Vec2::new(100.0, 200.0),
        size_xz_m: glam::Vec2::new(1000.0, 1000.0),
        min_y_m: 50.0,
        max_y_m: 550.0,
        halo_px: 0,
    };
    let res = 65u32;
    let cell = bounds.cell_size_m(res, res);
    assert!((cell.x - 1000.0 / 64.0).abs() < 1e-4);
    assert!((cell.y - 1000.0 / 64.0).abs() < 1e-4);

    assert_eq!(WorldBounds::default().uniform_world(512, 512), [0.0, 0.0, 1.0, 1.0]);
    let mut halo_bounds = WorldBounds::default();
    halo_bounds.halo_px = 4;
    let uw = halo_bounds.uniform_world(136, 136);
    assert!(uw[0] < 0.0 && uw[1] < 0.0 && uw[2] > 1.0 && uw[3] > 1.0);

    // Linear plane h_m(x, z) = 50 + 0.2*(x-100) + 0.3*(z-200) -> normalized = (0.2*dx + 0.3*dz)/500
    let mut data = Vec::with_capacity((res * res) as usize);
    for y in 0..res {
        let z_m = bounds.origin_xz_m.y + (y as f32 / (res - 1) as f32) * bounds.size_xz_m.y;
        for x in 0..res {
            let x_m = bounds.origin_xz_m.x + (x as f32 / (res - 1) as f32) * bounds.size_xz_m.x;
            let elev = 50.0 + 0.2 * (x_m - 100.0) + 0.3 * (z_m - 200.0);
            data.push((elev - bounds.min_y_m) / bounds.elevation_range_m());
        }
    }
    let mut hf = HeightField::new(res, res, data, bounds);
    assert!(hf.is_all_finite());

    let h_bi = hf.sample_world(450.0, 620.0);
    let h_bc = hf.sample_world_bicubic(450.0, 620.0);
    let expected = 50.0 + 0.2 * 350.0 + 0.3 * 420.0;
    assert!((h_bi - expected).abs() < 1e-3, "Bilinear {h_bi} != {expected}");
    assert!((h_bc - expected).abs() < 1e-2, "Bicubic {h_bc} != {expected}");

    let n = hf.normal_at(600.0, 700.0);
    let expected_n = glam::Vec3::new(-0.2, 1.0, -0.3).normalize();
    assert!((n - expected_n).length() < 1e-3, "Normal {n:?} != {expected_n:?}");

    hf.data[0] = f32::NAN;
    hf.data[5] = f32::INFINITY;
    assert!(!hf.is_all_finite());
    assert_eq!(hf.sanitize(), 2);
    assert!(hf.is_all_finite());
}

#[test]
fn test_core03_deterministic_seed_and_tile_crop_parity() {
    use orogenax::core::{derive_node_seed, splitmix64, WorldBounds, DEFAULT_WORLD_SEED};
    use rayon::prelude::*;

    assert_ne!(derive_node_seed(DEFAULT_WORLD_SEED, 0, 1, 42), derive_node_seed(DEFAULT_WORLD_SEED, 0, 2, 42));
    assert_ne!(derive_node_seed(DEFAULT_WORLD_SEED, 0, 1, 42), derive_node_seed(DEFAULT_WORLD_SEED, 1, 1, 42));

    let single: Vec<u64> = (0..1024u64).map(|i| splitmix64(DEFAULT_WORLD_SEED ^ i)).collect();
    let multi: Vec<u64> = (0..1024u64).into_par_iter().map(|i| splitmix64(DEFAULT_WORLD_SEED ^ i)).collect();
    assert_eq!(single, multi);

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let p = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let mut doc = GraphDoc {
        snarl,
        selected: Some(p),
        inspected: Some((p, 0)),
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    assert_eq!(topo_order(&doc.snarl), topo_order(&doc.snarl));
    engine.evaluate(&doc, 65);
    let full = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());

    doc.world_seed = DEFAULT_WORLD_SEED.wrapping_add(1);
    engine.evaluate(&doc, 65);
    let alt = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());
    assert_ne!(full, alt, "Changing world_seed must change stochastic output");

    doc.world_seed = DEFAULT_WORLD_SEED;
    engine.evaluate(&doc, 65);
    let restored = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());
    assert_eq!(full, restored, "Restoring world_seed must reproduce bit-exact output");

    // Tile crop (bottom-right quadrant: 1024..2048m at 33x33) must match full 65x65 at [32..65, 32..65]
    doc.world_bounds = WorldBounds {
        origin_xz_m: glam::Vec2::new(1024.0, 1024.0),
        size_xz_m: glam::Vec2::new(1024.0, 1024.0),
        min_y_m: 0.0,
        max_y_m: 512.0,
        halo_px: 0,
    };
    engine.evaluate(&doc, 33);
    let tile = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());
    for ty in 0..33 {
        for tx in 0..33 {
            let full_v = full[(ty + 32) * 65 + (tx + 32)];
            let tile_v = tile[ty * 33 + tx];
            assert!((full_v - tile_v).abs() < 1e-5, "Tile mismatch at ({tx},{ty}): {full_v} vs {tile_v}");
        }
    }
}

#[test]
fn test_core04_async_scheduler_progress_and_cancellation() {
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    use orogenax::engine::scheduler::AsyncComputeScheduler;
    use orogenax::engine::EvalProfile;

    let engine = Arc::new(Mutex::new(GpuEngine::new_headless().expect("Headless wgpu adapter required")));
    let scheduler = AsyncComputeScheduler::new(engine);
    let mut doc = build_preset(PresetKind::AlpinePeaks);
    doc.preview_res = 64;

    // Rapid submissions preempt earlier debounced jobs
    let _g1 = scheduler.submit(doc.clone(), EvalProfile::Preview, 50, None);
    let g2 = scheduler.submit(doc.clone(), EvalProfile::Preview, 10, None);

    let start = Instant::now();
    let mut got_res = None;
    let mut saw_progress = false;
    while start.elapsed() < Duration::from_secs(10) {
        if scheduler.poll_progress().is_some() {
            saw_progress = true;
        }
        if let Some(res) = scheduler.poll_result() {
            got_res = Some(res);
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    let res = got_res.expect("AsyncComputeScheduler should complete latest job");
    assert_eq!(res.generation, g2);
    assert!(saw_progress, "Expected progress notifications from async eval");
    assert_eq!(res.preview_dim, 128);
    assert_eq!(res.preview_rgba.len(), 128 * 128 * 4);
    assert!(!res.raycast_heights.is_empty());
}

#[test]
fn test_core05_project_versioning_migration_and_autosave() {
    use std::time::Duration;
    use orogenax::core::{AutosaveManager, CameraBookmark, CameraState, ProjectFile, CURRENT_SCHEMA_VERSION};
    use orogenax::ui::theme::ThemeMode;

    let tmp = std::env::temp_dir().join("orogenax_test_core05");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let doc = build_preset(PresetKind::VolcanicCrater);
    let mut bookmarks: [Option<CameraBookmark>; 9] = Default::default();
    bookmarks[0] = Some(CameraBookmark {
        name: "Rim".to_string(),
        yaw: 1.1,
        pitch: 0.4,
        distance: 3.0,
        target: [0.1, 0.2, 0.3],
        fov_y_rad: 0.8,
    });
    let mut cam_state = CameraState::default();
    cam_state.bookmarks = bookmarks;

    let proj = ProjectFile::new(doc.clone(), cam_state, ExportSettings::default(), ThemeMode::Light);
    let proj_path = tmp.join("scene.tgraph.json");
    proj.save_to_file(&proj_path).unwrap();
    let loaded = ProjectFile::load_from_file(&proj_path).unwrap();
    assert_eq!(loaded.schema_version, CURRENT_SCHEMA_VERSION);
    assert_eq!(loaded.theme_mode, ThemeMode::Light);
    assert_eq!(loaded.camera.bookmarks[0].as_ref().unwrap().name, "Rim");
    assert_eq!(loaded.graph.world_seed, doc.world_seed);

    // Legacy v1 raw GraphDoc migration
    let legacy_path = tmp.join("legacy.tgraph.json");
    doc.save_to_file(&legacy_path).unwrap();
    let migrated = ProjectFile::load_from_file(&legacy_path).unwrap();
    assert_eq!(migrated.schema_version, CURRENT_SCHEMA_VERSION);
    assert_eq!(migrated.graph.snarl.node_ids().count(), doc.snarl.node_ids().count());

    // Reject unknown future schema_version
    let future_path = tmp.join("future.tgraph.json");
    std::fs::write(&future_path, r#"{"schema_version": 999}"#).unwrap();
    assert!(ProjectFile::load_from_file(&future_path).is_err());

    // Autosave crash recovery detection + clean exit clearing
    let auto_dir = tmp.join("autosave_dir");
    {
        let mut mgr = AutosaveManager::new_in_dir(auto_dir.clone(), Duration::from_millis(0));
        assert!(!mgr.has_crash_recovery());
        mgr.save_sync(1, &proj).unwrap();
        // Drop without mark_clean_exit -> simulates crash
    }
    {
        let mut mgr2 = AutosaveManager::new_in_dir(auto_dir.clone(), Duration::from_millis(0));
        assert!(mgr2.has_crash_recovery(), "Unclean exit must trigger crash recovery");
        let rec = mgr2.load_recovery().unwrap();
        assert_eq!(rec.theme_mode, ThemeMode::Light);
        mgr2.mark_clean_exit();
    }
    {
        let mgr3 = AutosaveManager::new_in_dir(auto_dir, Duration::from_millis(0));
        assert!(!mgr3.has_crash_recovery(), "Clean exit must clear crash recovery lock");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_core08_param_schema_roundtrip_all_catalog_nodes() {
    use eframe::egui::{self, pos2, RawInput, Rect, Vec2};
    use egui_snarl::NodeId;
    use orogenax::graph::schema::TerrainNodeMeta;
    use orogenax::ui::inspector::{show_inspector, Preview2D};

    let ctx = egui::Context::default();
    let preview = Preview2D::default();

    for entry in TerrainNode::catalog() {
        let mut node = (entry.make)();
        assert!(
            node.type_name() == entry.name || node.display_title() == entry.name,
            "Catalog entry {} did not match type_name ({}) or display_title ({})",
            entry.name,
            node.type_name(),
            node.display_title()
        );
        for desc in node.param_schema() {
            let val = node
                .get_param(desc.key)
                .unwrap_or_else(|| panic!("Missing get_param({}) on {}", desc.key, entry.name));
            assert!(
                node.set_param(desc.key, val.clone()),
                "set_param({}) failed on {}",
                desc.key,
                entry.name
            );
            assert_eq!(node.get_param(desc.key), Some(val));
        }

        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), Vec2::new(400.0, 700.0))),
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let _ = show_inspector(ui, Some(NodeId(0)), Some(&mut node), &[], Some(5), &preview);
                });
            },
        );
        out.textures_delta.clear();
    }
}

#[test]
fn test_graph03_combiner_modes_and_multi_switch_gpu() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};
    use orogenax::graph::node::{CombineMode, GradientKind};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let a = snarl.insert_node(
        pos2(0.0, 0.0),
        TerrainNode::Gradient {
            kind: GradientKind::Linear,
            angle: 0.0,
            falloff: 1.0,
            invert: false,
        },
    );
    let b = snarl.insert_node(
        pos2(0.0, 120.0),
        TerrainNode::Gradient {
            kind: GradientKind::Radial,
            angle: 0.0,
            falloff: 1.0,
            invert: false,
        },
    );
    let c = snarl.insert_node(
        pos2(240.0, 60.0),
        TerrainNode::Combine {
            mode: CombineMode::Add,
            ratio: 1.0,
            smoothness: 0.25,
        },
    );
    snarl.connect(OutPinId { node: a, output: 0 }, InPinId { node: c, input: 0 });
    snarl.connect(OutPinId { node: b, output: 0 }, InPinId { node: c, input: 1 });

    let mut doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    engine.evaluate(&doc, 64);
    let va = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(a, 0).unwrap());
    let vb = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(b, 0).unwrap());

    let mut outputs_by_mode = Vec::new();
    let all_modes = [
        CombineMode::Add,
        CombineMode::Subtract,
        CombineMode::Multiply,
        CombineMode::Divide,
        CombineMode::Average,
        CombineMode::Max,
        CombineMode::Min,
        CombineMode::SmoothMin,
        CombineMode::SmoothMax,
        CombineMode::Screen,
        CombineMode::Overlay,
        CombineMode::Difference,
        CombineMode::Blend,
        CombineMode::HeightBlend,
        CombineMode::SignedAdd,
        CombineMode::SoftLight,
        CombineMode::HardLight,
        CombineMode::Exclusion,
        CombineMode::Dodge,
        CombineMode::Burn,
        CombineMode::LinearLight,
        CombineMode::PinLight,
        CombineMode::Hypotenuse,
        CombineMode::Power,
    ];
    for mode in all_modes {
        if let Some(TerrainNode::Combine { mode: m, .. }) = doc.snarl.get_node_mut(c) {
            *m = mode;
        }
        engine.evaluate(&doc, 64);
        let out = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(c, 0).unwrap());
        assert!(out.iter().all(|v| v.is_finite()), "Non-finite GPU output for {mode:?}");
        let cpu_out = orogenax::engine::cpu_fallback::cpu_combine(&va, &vb, None, mode, 1.0);
        assert!(cpu_out.iter().all(|v| v.is_finite()), "Non-finite CPU output for {mode:?}");
        outputs_by_mode.push((mode, out));
    }

    let get_out = |m: CombineMode| {
        &outputs_by_mode
            .iter()
            .find(|(mode, _)| *mode == m)
            .unwrap()
            .1
    };
    let avg = get_out(CombineMode::Average);
    let min_v = get_out(CombineMode::Min);
    let max_v = get_out(CombineMode::Max);
    let smin_v = get_out(CombineMode::SmoothMin);
    let smax_v = get_out(CombineMode::SmoothMax);
    let diff_v = get_out(CombineMode::Difference);
    let hb_v = get_out(CombineMode::HeightBlend);
    let signed_add_v = get_out(CombineMode::SignedAdd);
    let hyp_v = get_out(CombineMode::Hypotenuse);
    let excl_v = get_out(CombineMode::Exclusion);
    for i in 0..va.len() {
        assert!((avg[i] - 0.5 * (va[i] + vb[i])).abs() < 1e-4);
        assert!(smin_v[i] <= min_v[i] + 1e-5);
        assert!(smax_v[i] >= max_v[i] - 1e-5);
        assert!(diff_v[i] >= -1e-5);
        assert!(hb_v[i].is_finite());
        assert!((signed_add_v[i] - (va[i] + (vb[i] - 0.5) * 2.0).clamp(-1.0, 2.0)).abs() < 1e-4);
        let expected_hyp = va[i].max(0.0).hypot(vb[i].max(0.0));
        assert!((hyp_v[i] - expected_hyp).abs() < 1e-4);
        assert!(hyp_v[i] >= va[i].max(vb[i]).max(0.0) - 1e-5);
        assert!(excl_v[i] >= -1e-5 && excl_v[i] <= 1.0001);
    }

    // ColorBlend modes GPU check (all 10 modes)
    use orogenax::graph::node::ColorBlendMode;
    let cr_a = doc.snarl.insert_node(pos2(0.0, 380.0), TerrainNode::default_color_ramp());
    let cr_b = doc.snarl.insert_node(pos2(0.0, 500.0), TerrainNode::default_color_ramp());
    let cb = doc.snarl.insert_node(
        pos2(240.0, 440.0),
        TerrainNode::ColorBlend {
            opacity: 0.75,
            mode: ColorBlendMode::Normal,
        },
    );
    doc.snarl.connect(OutPinId { node: a, output: 0 }, InPinId { node: cr_a, input: 0 });
    doc.snarl.connect(OutPinId { node: b, output: 0 }, InPinId { node: cr_b, input: 0 });
    doc.snarl.connect(OutPinId { node: cr_a, output: 0 }, InPinId { node: cb, input: 0 });
    doc.snarl.connect(OutPinId { node: cr_b, output: 0 }, InPinId { node: cb, input: 1 });
    let all_color_modes = [
        ColorBlendMode::Normal,
        ColorBlendMode::Multiply,
        ColorBlendMode::Overlay,
        ColorBlendMode::Screen,
        ColorBlendMode::SoftLight,
        ColorBlendMode::HardLight,
        ColorBlendMode::Darken,
        ColorBlendMode::Lighten,
        ColorBlendMode::Add,
        ColorBlendMode::Difference,
    ];
    for cm in all_color_modes {
        if let Some(TerrainNode::ColorBlend { mode: m, .. }) = doc.snarl.get_node_mut(cb) {
            *m = cm;
        }
        engine.evaluate(&doc, 64);
        let rgba = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(cb, 0).unwrap());
        assert_eq!(rgba.len(), 64 * 64 * 4, "ColorBlend {cm:?} output size mismatch");
    }

    // MultiSwitch index & Selector mask
    let d = doc.snarl.insert_node(pos2(0.0, 240.0), TerrainNode::default_mountain());
    let ms = doc.snarl.insert_node(pos2(240.0, 240.0), TerrainNode::MultiSwitch { index: 1, blend: 0.2 });
    doc.snarl.connect(OutPinId { node: a, output: 0 }, InPinId { node: ms, input: 0 });
    doc.snarl.connect(OutPinId { node: d, output: 0 }, InPinId { node: ms, input: 1 });
    engine.evaluate(&doc, 64);
    let vd = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(d, 0).unwrap());
    let vms = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(ms, 0).unwrap());
    assert_eq!(vms, vd, "MultiSwitch index=1 must select In1");

    // Connect Selector mask
    doc.snarl.connect(OutPinId { node: b, output: 0 }, InPinId { node: ms, input: 4 });
    engine.evaluate(&doc, 64);
    let vms_sel = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(ms, 0).unwrap());
    assert!(vms_sel.iter().all(|v| v.is_finite()));
    assert_ne!(vms_sel, va);
}

#[test]
fn test_graph04_lru_cache_disk_spillover_and_freeze() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};

    let tmp = std::env::temp_dir().join("orogenax_test_graph04_spill");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    engine.set_disk_spill_dir(Some(tmp.clone()));
    // Tight budget (256 KB) at 128x128 (64 KB/field) forces older buffers to evict/spill
    engine.set_cache_budget_bytes(256 * 1024);

    let mut doc = build_preset(PresetKind::AlpinePeaks);
    doc.preview_res = 128;
    engine.evaluate(&doc, 128);
    assert!(engine.cache_bytes() <= 256 * 1024, "LRU budget must bound GPU cache");
    assert!(engine.spilled_count() > 0, "Heavy erosion outputs should spill to disk under tight budget");

    // Re-evaluating restores spilled buffers cleanly without error
    let res2 = engine.evaluate(&doc, 128);
    assert!(res2.eval_ms >= 0.0);

    // Freeze / Cache-Lock test on Perlin -> Blur
    let mut engine2 = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let p = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let bl = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_blur());
    snarl.connect(OutPinId { node: p, output: 0 }, InPinId { node: bl, input: 0 });
    let mut doc2 = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };
    engine2.evaluate(&doc2, 64);
    let frozen_before = read_scalar_field(&engine2.device, &engine2.queue, engine2.get_cached_output(bl, 0).unwrap());

    doc2.node_flags_mut(0, bl).frozen = true;
    if let Some(TerrainNode::Perlin { seed, .. }) = doc2.snarl.get_node_mut(p) {
        *seed = 9999;
    }
    engine2.evaluate(&doc2, 64);
    let frozen_after = read_scalar_field(&engine2.device, &engine2.queue, engine2.get_cached_output(bl, 0).unwrap());
    assert_eq!(frozen_before, frozen_after, "Frozen node must keep cached output despite upstream edit");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_graph07_bypass_compare_and_mark_export() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let ter = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_terrace());
    let out = snarl.insert_node(pos2(400.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: ter, input: 0 });
    snarl.connect(OutPinId { node: ter, output: 0 }, InPinId { node: out, input: 0 });

    let mut doc = GraphDoc {
        snarl,
        selected: Some(ter),
        inspected: Some((out, 0)),
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: Some((0, mtn, 0)),
        backdrops: Vec::new(),
        meta: Default::default(),
    };
    doc.node_flags_mut(0, ter).bypassed = true;
    doc.node_flags_mut(0, mtn).mark_export = true;

    engine.evaluate(&doc, 64);
    let mtn_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mtn, 0).unwrap());
    let ter_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(ter, 0).unwrap());
    assert_eq!(mtn_vals, ter_vals, "Bypassed Terrace must pass input height unchanged");

    let cmp = engine.resolve_compare_height(&doc).expect("Compare A field should resolve");
    let viewport = ViewportRenderer::new(engine.device.clone(), engine.queue.clone());
    let cam = OrbitCamera::default();
    let mut vs = ViewportSettings::default();
    vs.compare_active = true;
    vs.compare_split = 0.5;
    let dummy_s = engine.dummy_scalar_field(64);
    let dummy_c = engine.dummy_color_field(64);
    let out_h = engine.get_cached_output(ter, 0).unwrap();
    viewport.render_with_compare(&cam, &vs, out_h, None, None, Some(&cmp), &dummy_s, &dummy_c);
    let _ = engine.device.poll(wgpu::PollType::wait_indefinitely());

    let tmp = std::env::temp_dir().join("orogenax_test_graph07_export");
    let _ = std::fs::remove_dir_all(&tmp);
    let settings = ExportSettings {
        resolution: 64,
        mesh_lod: 16,
        export_obj: false,
        export_glb: false,
        ..Default::default()
    };
    let report = export_game_pack(&mut engine, &doc, &tmp, &settings).unwrap();
    assert!(
        report.files_written.iter().any(|f| f.starts_with("marked/mountain_")),
        "Marked node must be exported to marked/ folder: {:?}",
        report.files_written
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_graph09_diagnostics_missing_inputs_nan_and_export_res() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};
    use orogenax::graph::diagnostics::{validate_graph, DiagnosticSeverity};

    let mut snarl = Snarl::new();
    let blur = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_blur());
    let _pi = snarl.insert_node(
        pos2(0.0, 120.0),
        TerrainNode::PortalIn {
            name: "missing_portal".to_string(),
            socket: SocketType::Heightfield,
        },
    );
    let m1 = snarl.insert_node(pos2(0.0, 240.0), TerrainNode::default_slope_mask());
    let m2 = snarl.insert_node(pos2(0.0, 340.0), TerrainNode::default_height_mask());
    let out = snarl.insert_node(pos2(240.0, 120.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: m1, output: 0 }, InPinId { node: out, input: 2 });
    snarl.connect(OutPinId { node: m2, output: 0 }, InPinId { node: out, input: 3 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 777, // non-standard export size
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    let mut non_finite = HashSet::new();
    non_finite.insert((0usize, blur));

    let diags = validate_graph(&doc, &non_finite, false);
    let codes: Vec<&str> = diags.iter().map(|d| d.code).collect();
    assert!(codes.contains(&"MISSING_INPUT"), "Expected MISSING_INPUT in {codes:?}");
    assert!(codes.contains(&"UNLINKED_PORTAL"), "Expected UNLINKED_PORTAL in {codes:?}");
    assert!(codes.contains(&"NON_FINITE"), "Expected NON_FINITE in {codes:?}");
    assert!(codes.contains(&"SPLAT_UNNORMALIZED"), "Expected SPLAT_UNNORMALIZED in {codes:?}");
    assert!(codes.contains(&"UNSUPPORTED_EXPORT_RES"), "Expected UNSUPPORTED_EXPORT_RES in {codes:?}");
    assert!(diags.iter().any(|d| d.severity == DiagnosticSeverity::Error));
}

#[test]
fn test_graph01_copy_paste_auto_layout_knife_and_splice() {
    use std::collections::HashMap;
    use eframe::egui::Rect;
    use orogenax::graph::ops::{
        auto_layout_snarl, copy_nodes, knife_cut_wires, paste_nodes, try_auto_splice_node,
    };

    let mut snarl = Snarl::new();
    let a = snarl.insert_node(pos2(300.0, 200.0), TerrainNode::default_perlin());
    let b = snarl.insert_node(pos2(50.0, 200.0), TerrainNode::default_blur());
    let c = snarl.insert_node(pos2(10.0, 10.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: a, output: 0 }, InPinId { node: b, input: 0 });
    snarl.connect(OutPinId { node: b, output: 0 }, InPinId { node: c, input: 0 });

    // Copy + Paste (a -> b)
    let mut sel = HashSet::new();
    sel.insert(a);
    sel.insert(b);
    let clip = copy_nodes(&snarl, &sel);
    assert_eq!(clip.nodes.len(), 2);
    assert_eq!(clip.wires.len(), 1);
    let pasted = paste_nodes(&mut snarl, &clip, eframe::egui::vec2(0.0, 150.0));
    assert_eq!(pasted.len(), 2);
    assert!(snarl.wires().any(|(o, i)| o.node == pasted[0] && i.node == pasted[1]));

    // Auto-layout orders downstream nodes strictly to the right of upstream nodes
    auto_layout_snarl(&mut snarl);
    let xa = snarl.get_node_info(a).unwrap().pos.x;
    let xb = snarl.get_node_info(b).unwrap().pos.x;
    let xc = snarl.get_node_info(c).unwrap().pos.x;
    assert!(xa < xb && xb < xc, "Expected xa < xb < xc, got {xa}, {xb}, {xc}");

    // Knife cut severs wire a->b without touching b->c
    let mut out_pins = HashMap::new();
    let mut in_pins = HashMap::new();
    out_pins.insert(OutPinId { node: a, output: 0 }, pos2(100.0, 100.0));
    in_pins.insert(InPinId { node: b, input: 0 }, pos2(200.0, 100.0));
    out_pins.insert(OutPinId { node: b, output: 0 }, pos2(250.0, 100.0));
    in_pins.insert(InPinId { node: c, input: 0 }, pos2(350.0, 100.0));
    let cut = knife_cut_wires(&mut snarl, pos2(150.0, 50.0), pos2(150.0, 150.0), &out_pins, &in_pins);
    assert_eq!(cut, 1);
    assert!(!snarl.wires().any(|(o, i)| o.node == a && i.node == b));
    assert!(snarl.wires().any(|(o, i)| o.node == b && i.node == c));

    // Auto-splice free Terrace node onto wire b->c
    let free = snarl.insert_node(pos2(280.0, 80.0), TerrainNode::default_terrace());
    let spliced = try_auto_splice_node(
        &mut snarl,
        free,
        Rect::from_min_max(pos2(270.0, 70.0), pos2(330.0, 130.0)),
        &out_pins,
        &in_pins,
    );
    assert!(spliced);
    assert!(snarl.wires().any(|(o, i)| o.node == b && i.node == free));
    assert!(snarl.wires().any(|(o, i)| o.node == free && i.node == c));
}

#[test]
fn test_synth01_02_08_noise_warp_and_shapes_gpu() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};
    use orogenax::graph::node::{
        DistanceMetric, FalloffShape, FractalMode, GradientKind, NoiseBasis, ResampleFilter,
        VoronoiMode,
    };

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let n = snarl.insert_node(
        pos2(0.0, 0.0),
        TerrainNode::Noise {
            basis: NoiseBasis::Simplex,
            fractal: FractalMode::Swiss,
            scale_m: 600.0,
            octaves: 5,
            persistence: 0.5,
            lacunarity: 2.0,
            anisotropy: 1.4,
            rotation_deg: 25.0,
            offset: [0.1, -0.2],
            seed: 42,
        },
    );
    let vor = snarl.insert_node(
        pos2(0.0, 120.0),
        TerrainNode::Voronoi {
            scale: 4.0,
            jitter: 0.85,
            mode: VoronoiMode::F2,
            metric: DistanceMetric::Manhattan,
            invert: false,
            seed: 19,
        },
    );
    let warp = snarl.insert_node(
        pos2(200.0, 60.0),
        TerrainNode::Warp {
            strength: 0.14,
            frequency: 3.0,
            octaves: 3,
            seed: 7,
            passes: 3,
            direction_deg: 45.0,
            directional_bias: 0.25,
            curl_mode: true,
        },
    );
    let falloff = snarl.insert_node(
        pos2(380.0, 60.0),
        TerrainNode::EdgeFalloff {
            shape: FalloffShape::NoiseWarped,
            width: 0.2,
            power: 1.5,
            seed: 9,
        },
    );
    let xf = snarl.insert_node(
        pos2(540.0, 60.0),
        TerrainNode::Transform {
            scale: 1.1,
            rotation_deg: 15.0,
            offset: [0.02, 0.0],
            tile_mode: false,
            clamp_edges: false,
            flip_x: true,
            flip_y: false,
            crop_min: [0.05, 0.05],
            crop_max: [0.95, 0.95],
            filter: ResampleFilter::Lanczos2,
        },
    );
    let poly = snarl.insert_node(pos2(0.0, 240.0), TerrainNode::default_polygon_shape());
    let tec = snarl.insert_node(pos2(0.0, 340.0), TerrainNode::default_tectonic_plates());
    let ang_grad = snarl.insert_node(
        pos2(0.0, 440.0),
        TerrainNode::Gradient {
            kind: GradientKind::Angular,
            angle: 30.0,
            falloff: 1.0,
            invert: false,
        },
    );

    snarl.connect(OutPinId { node: n, output: 0 }, InPinId { node: warp, input: 0 });
    snarl.connect(OutPinId { node: vor, output: 0 }, InPinId { node: warp, input: 1 });
    snarl.connect(OutPinId { node: poly, output: 0 }, InPinId { node: warp, input: 2 });
    snarl.connect(OutPinId { node: warp, output: 0 }, InPinId { node: falloff, input: 0 });
    snarl.connect(OutPinId { node: falloff, output: 0 }, InPinId { node: xf, input: 0 });

    let mut doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    engine.evaluate(&doc, 64);
    for check_node in [n, vor, warp, falloff, xf, poly, tec, ang_grad] {
        let vals = read_scalar_field(
            &engine.device,
            &engine.queue,
            engine.get_cached_output(check_node, 0).unwrap(),
        );
        assert!(vals.iter().all(|v| v.is_finite()), "Non-finite output on {:?}", check_node);
        let min = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let max = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max - min > 1e-3, "Expected non-constant output on {:?}", check_node);
    }

    // Verify all Noise bases & fractals compile and execute deterministically
    let first_xf = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(xf, 0).unwrap());
    engine.clear_cache();
    engine.evaluate(&doc, 64);
    let second_xf = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(xf, 0).unwrap());
    assert_eq!(first_xf, second_xf, "GPU synth graph must be deterministic");

    for (basis, fractal) in [
        (NoiseBasis::Value, FractalMode::Billow),
        (NoiseBasis::Worley, FractalMode::Hybrid),
        (NoiseBasis::Gabor, FractalMode::Jordan),
        (NoiseBasis::Curl, FractalMode::Single),
    ] {
        if let Some(TerrainNode::Noise { basis: b, fractal: f, .. }) = doc.snarl.get_node_mut(n) {
            *b = basis;
            *f = fractal;
        }
        engine.evaluate(&doc, 64);
        let out = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(n, 0).unwrap());
        assert!(out.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_sim01_droplet_erosion_deterministic_and_masks() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let m = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let mut drop = TerrainNode::default_droplet_erosion();
    if let TerrainNode::DropletErosion { droplets, .. } = &mut drop {
        *droplets = 4000;
    }
    let d = snarl.insert_node(pos2(220.0, 0.0), drop);
    snarl.connect(OutPinId { node: m, output: 0 }, InPinId { node: d, input: 0 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    engine.evaluate(&doc, 64);
    let orig = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(m, 0).unwrap());
    let h1 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(d, 0).unwrap());
    let flow = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(d, 1).unwrap());
    let wear = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(d, 2).unwrap());
    let dep = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(d, 3).unwrap());

    assert_ne!(orig, h1, "Droplet erosion must modify mountain heightfield");
    assert!(flow.iter().any(|&v| v > 0.01), "Flow mask must be non-empty");
    assert!(wear.iter().any(|&v| v > 0.005), "Wear mask must be non-empty");
    assert!(dep.iter().any(|&v| v > 0.0), "Deposition mask must be valid");

    engine.clear_cache();
    engine.evaluate(&doc, 64);
    let h2 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(d, 0).unwrap());
    assert_eq!(h1, h2, "Droplet erosion must be strictly deterministic");
}

#[test]
fn test_mask01_03_04_selectors_utilities_and_splat_stack() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};
    use orogenax::engine::buffers::read_color_field;
    use orogenax::engine::splatmap::{synthesize_splat_stack, SplatLayerInput};
    use orogenax::graph::node::{CurvatureMode, MaskUtilityOp, SplatPackMode};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let m = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let aspect = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_aspect_mask());
    let cavity = snarl.insert_node(pos2(200.0, 80.0), TerrainNode::default_cavity_mask());
    let rough = snarl.insert_node(pos2(200.0, 160.0), TerrainNode::default_roughness_mask());
    let prof = snarl.insert_node(
        pos2(200.0, 240.0),
        TerrainNode::CurvatureMask {
            mode: CurvatureMode::Profile,
            strength: 2.0,
            radius: 1.5,
        },
    );
    let curves = snarl.insert_node(pos2(380.0, 0.0), TerrainNode::default_mask_curves());
    let util = snarl.insert_node(
        pos2(380.0, 80.0),
        TerrainNode::MaskUtility {
            op: MaskUtilityOp::Quantize,
            low: 0.1,
            high: 0.9,
            strength: 1.0,
            radius: 4,
            seed: 5,
        },
    );
    let splat = snarl.insert_node(
        pos2(560.0, 80.0),
        TerrainNode::SplatStack {
            pack_mode: SplatPackMode::Rgba4,
            layer_count: 4,
            height_contrast: 0.35,
        },
    );

    snarl.connect(OutPinId { node: m, output: 0 }, InPinId { node: aspect, input: 0 });
    snarl.connect(OutPinId { node: m, output: 0 }, InPinId { node: cavity, input: 0 });
    snarl.connect(OutPinId { node: m, output: 0 }, InPinId { node: rough, input: 0 });
    snarl.connect(OutPinId { node: m, output: 0 }, InPinId { node: prof, input: 0 });
    snarl.connect(OutPinId { node: aspect, output: 0 }, InPinId { node: curves, input: 0 });
    snarl.connect(OutPinId { node: cavity, output: 0 }, InPinId { node: util, input: 0 });
    snarl.connect(OutPinId { node: curves, output: 0 }, InPinId { node: splat, input: 0 });
    snarl.connect(OutPinId { node: util, output: 0 }, InPinId { node: splat, input: 1 });
    snarl.connect(OutPinId { node: rough, output: 0 }, InPinId { node: splat, input: 2 });
    snarl.connect(OutPinId { node: prof, output: 0 }, InPinId { node: splat, input: 3 });
    snarl.connect(OutPinId { node: m, output: 0 }, InPinId { node: splat, input: 16 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    engine.evaluate(&doc, 64);
    for node_id in [aspect, cavity, rough, prof, curves, util] {
        let v = read_scalar_field(
            &engine.device,
            &engine.queue,
            engine.get_cached_output(node_id, 0).unwrap(),
        );
        assert!(v.iter().all(|&x| x.is_finite() && (0.0..=1.0).contains(&x)));
    }
    let splat_rgba = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(splat, 0).unwrap());
    let splat_idw = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(splat, 1).unwrap());
    assert_eq!(splat_rgba.len(), 64 * 64 * 4);
    assert_eq!(splat_idw.len(), 64 * 64 * 4);
    for px in splat_idw.chunks_exact(4) {
        assert!(px[0] < 4 && px[1] < 4);
        assert_eq!(px[2] as u16 + px[3] as u16, 255);
    }

    // Verify 8-layer SplatStack weight normalization invariant (sum == 1.0)
    let layers_data: Vec<Vec<f32>> = (0..8)
        .map(|li| vec![0.1 + 0.05 * li as f32; 64 * 64])
        .collect();
    let layer_refs: Vec<SplatLayerInput<'_>> = layers_data
        .iter()
        .enumerate()
        .map(|(i, v)| SplatLayerInput {
            mask: v.as_slice(),
            height_bias: i as f32 * 0.02,
        })
        .collect();
    let stack = synthesize_splat_stack(&layer_refs, None, 64, 0.4);
    assert_eq!(stack.normalized_weights.len(), 8);
    for px in 0..64 * 64 {
        let s: f32 = stack.normalized_weights.iter().map(|layer| layer[px]).sum();
        assert!((s - 1.0).abs() < 1e-4, "Splat weights must sum to 1.0, got {s}");
    }
}

#[test]
fn test_exp01_perf02_exr_tiff_be_r16_and_tiled_bake() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};
    use orogenax::export::heightmap::ByteOrder;
    use orogenax::export::{export_game_pack, ExportSettings};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = build_preset(PresetKind::AlpinePeaks);
    let tmp = std::env::temp_dir().join("orogenax_test_exp01_formats");
    let _ = std::fs::remove_dir_all(&tmp);

    let settings = ExportSettings {
        resolution: 64,
        r16_endian: ByteOrder::BigEndian,
        export_exr32: true,
        export_tiff32: true,
        export_world_normal: true,
        export_cavity: true,
        export_curvature: true,
        export_flow_rg: true,
        export_biome_id: true,
        export_splat_tga: true,
        export_splat_raw: true,
        export_obj: false,
        export_glb: false,
        ..ExportSettings::default()
    };
    let report = export_game_pack(&mut engine, &doc, &tmp, &settings).expect("Export must succeed");
    assert!(report.files_written.contains(&"heightmap.exr".to_string()));
    assert!(report.files_written.contains(&"heightmap.tiff".to_string()));
    assert!(report.files_written.contains(&"normal_world.png".to_string()));
    assert!(report.files_written.contains(&"masks/cavity.png".to_string()));
    assert!(report.files_written.contains(&"masks/curvature.png".to_string()));
    assert!(report.files_written.contains(&"flow_rg.png".to_string()));
    assert!(report.files_written.contains(&"biome_id.png".to_string()));

    let exr_bytes = std::fs::read(tmp.join("heightmap.exr")).unwrap();
    assert_eq!(&exr_bytes[..4], &[0x76, 0x2f, 0x31, 0x01], "Invalid OpenEXR magic");

    let tiff_bytes = std::fs::read(tmp.join("heightmap.tiff")).unwrap();
    assert_eq!(&tiff_bytes[..4], b"II*\0", "Invalid Little-Endian TIFF header");
    assert!(tiff_bytes.len() > 64 * 64 * 4);

    let be_r16 = std::fs::read(tmp.join("heightmap.r16")).unwrap();
    assert_eq!(be_r16.len(), 64 * 64 * 2);

    // Tiled 256px bake on Noise graph matches single-pass 256px evaluation closely
    let mut snarl = Snarl::new();
    let n = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_noise());
    let o = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: n, output: 0 }, InPinId { node: o, input: 0 });
    let noise_doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 256,
        build_res: 256,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };
    let single = engine.evaluate_tiled_heightfield(&noise_doc, 256, 256).unwrap();
    let tiled = engine.evaluate_tiled_heightfield(&noise_doc, 256, 128).unwrap();
    let max_diff = single
        .iter()
        .zip(tiled.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Tiled world-bounds evaluation must match single-pass heightfield, max_diff={max_diff}"
    );
}

#[test]
fn test_qa01_sha256_determinism_single_vs_multithread_and_bounds() {
    use orogenax::core::{assert_finite_and_bounded, sha256_f32_slice, sha256_hex};
    use orogenax::engine::droplet_erosion::{simulate_droplet_erosion, DropletParams};
    use orogenax::engine::splatmap::{synthesize_splat_stack, SplatLayerInput};

    // Standard FIPS 180-4 test vector: SHA-256("abc")
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    // Parallel splat synthesis produces identical SHA-256 hash on 1-thread vs 4-thread rayon pools
    let res = 64usize;
    let m0: Vec<f32> = (0..res * res).map(|i| ((i % res) as f32) / (res as f32)).collect();
    let m1: Vec<f32> = (0..res * res).map(|i| ((i / res) as f32) / (res as f32)).collect();
    let m2: Vec<f32> = (0..res * res).map(|i| (((i * 7) % 100) as f32) / 100.0).collect();
    let hf: Vec<f32> = (0..res * res).map(|i| 0.3 + 0.4 * ((i % res) as f32) / (res as f32)).collect();

    let run_with_threads = |threads: usize| -> (String, String) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let layers = [
                SplatLayerInput { mask: &m0, height_bias: 0.0 },
                SplatLayerInput { mask: &m1, height_bias: 0.02 },
                SplatLayerInput { mask: &m2, height_bias: 0.04 },
            ];
            let splat = synthesize_splat_stack(&layers, Some(&hf), res, 0.35);
            let h_splat = sha256_f32_slice(&splat.normalized_weights[0]);

            let drop = simulate_droplet_erosion(
                &hf,
                None,
                res,
                DropletParams {
                    droplets: 1500,
                    inertia: 0.3,
                    sediment_capacity: 4.0,
                    min_slope: 0.01,
                    erode_speed: 0.3,
                    deposit_speed: 0.3,
                    evaporate_speed: 0.02,
                    gravity: 4.0,
                    max_steps: 32,
                    radius: 2,
                    seed: 999,
                },
                None,
            );
            assert_finite_and_bounded(&drop.height, -1.0, 2.0).unwrap();
            let h_drop = sha256_f32_slice(&drop.height);
            (h_splat, h_drop)
        })
    };

    let (s1, d1) = run_with_threads(1);
    let (s4, d4) = run_with_threads(4);
    assert_eq!(s1, s4, "Splat synthesis SHA-256 must match across thread counts");
    assert_eq!(d1, d4, "Droplet erosion SHA-256 must match across thread counts");

    // GPU AlpinePeaks golden-hash determinism across fresh evaluations
    let mut eng = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = build_preset(PresetKind::AlpinePeaks);
    eng.evaluate(&doc, 64);
    let (h_a, _, _) = eng.get_output_node_fields(&doc);
    let vals_a = read_scalar_field(&eng.device, &eng.queue, &h_a.unwrap());
    assert_finite_and_bounded(&vals_a, -0.5, 2.5).unwrap();
    let hash_a = sha256_f32_slice(&vals_a);

    eng.clear_cache();
    eng.evaluate(&doc, 64);
    let (h_b, _, _) = eng.get_output_node_fields(&doc);
    let vals_b = read_scalar_field(&eng.device, &eng.queue, &h_b.unwrap());
    let hash_b = sha256_f32_slice(&vals_b);
    assert_eq!(hash_a, hash_b, "GPU evaluation SHA-256 must match cleanly");
    assert!(
        assert_finite_and_bounded(&[0.5, f32::NAN, 0.2], 0.0, 1.0).is_err(),
        "NaN sample must be rejected"
    );
}

#[test]
fn test_view01_02_camera_modes_bookmarks_and_shading_modes() {
    use orogenax::viewport::camera::{CameraMode, OrbitCamera};
    use orogenax::viewport::ShadingMode;

    // Camera modes, FreeFly WASD, FirstPerson 1.7m clamp, Bookmarks & TopDown projection
    let mut cam = OrbitCamera::default();
    let bm = cam.to_bookmark("Peak 1".to_string());
    cam.set_mode(CameraMode::FreeFly);
    let start_pos = cam.eye_pos();
    cam.move_wasd(1.0, 0.0, 0.2, 0.1, true);
    assert!(cam.eye_pos().distance(start_pos) > 0.01);

    let flat_h = vec![0.4f32; 64 * 64];
    cam.set_mode(CameraMode::FirstPersonWalk);
    cam.clamp_walk_height(&flat_h, 64, 0.65, 2048.0);
    let expected_y = 0.4 * 0.65 + (1.7f32 * (4.0 / 2048.0)).max(0.015);
    assert!((cam.eye_pos().y - expected_y).abs() < 1e-3);

    cam.apply_bookmark(&bm);
    assert_eq!(cam.mode, CameraMode::Orbit);
    assert!((cam.yaw - OrbitCamera::default().yaw).abs() < 1e-5);

    let td_vp = cam.view_proj_top_down(16.0 / 9.0);
    assert!(td_vp.to_cols_array().iter().all(|v| v.is_finite()));

    // Render all 7 shading modes headlessly without panic or blank frames
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = build_preset(PresetKind::AlpinePeaks);
    engine.evaluate(&doc, 64);
    let (h_opt, c_opt, m_opt) = engine.get_output_node_fields(&doc);
    let hf = h_opt.unwrap();
    let dummy_s = engine.dummy_scalar_field(64);
    let dummy_c = engine.dummy_color_field(64);
    let renderer = ViewportRenderer::new(engine.device.clone(), engine.queue.clone());
    let mut settings = ViewportSettings::default();

    for mode in ShadingMode::ALL {
        settings.shading = mode;
        renderer.render_with_compare(
            &cam,
            &settings,
            &hf,
            c_opt.as_ref(),
            m_opt[0].as_ref(),
            None,
            &dummy_s,
            &dummy_c,
        );
        let (w, h, rgba) = renderer.readback_rgba();
        assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        // Check non-uniform rendered pixels across shading modes
        let first = &rgba[0..4];
        assert!(
            rgba.chunks_exact(4).any(|px| px != first),
            "ShadingMode::{mode:?} produced uniform frame"
        );
    }
}

#[test]
fn test_core02_terrain_layers_stratigraphic_surface() {
    use orogenax::core::{HeightField, TerrainLayers, WorldBounds};

    let hf = HeightField::new(8, 8, vec![0.4f32; 64], WorldBounds::default());
    let mut layers = TerrainLayers::from_bedrock(hf);
    let base_bytes = layers.memory_bytes();
    layers.ensure_soil()[0] = 0.15;
    layers.ensure_sediment()[0] = 0.05;
    layers.ensure_snow()[0] = 0.10;
    layers.bedrock[1] = f32::NAN;
    layers.ensure_hardness(0.8);
    layers.ensure_flow_velocity();

    let no_snow = layers.total_surface_height(false);
    let with_snow = layers.total_surface_height(true);
    assert!((no_snow.data[0] - 0.60).abs() < 1e-5);
    assert!((with_snow.data[0] - 0.70).abs() < 1e-5);
    assert!(with_snow.data[1].is_finite());
    assert!(layers.memory_bytes() > base_bytes);
}

#[test]
fn test_graph02_05_inline_modifiers_and_expressions_gpu() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};
    use orogenax::graph::expr::{eval_expr, expr_key, resolve_graph_expressions};
    use orogenax::graph::modifiers::InlineModifier;
    use orogenax::graph::node::TerrainNode;
    use std::collections::BTreeMap;

    // Expression parser checks
    let mut vars = BTreeMap::new();
    vars.insert("base_freq".to_string(), 2.0);
    vars.insert("mul".to_string(), 1.5);
    let v = eval_expr("clamp(base_freq * mul + sqrt(4), 1.0, 10.0)", &vars).unwrap();
    assert!((v - 5.0).abs() < 1e-5);
    assert!(eval_expr("1.0 / 0.0", &vars).is_err());

    // InlineModifier + Expression resolution in GPU evaluation
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let p = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let out = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: p, output: 0 }, InPinId { node: out, input: 0 });

    let mut doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    engine.evaluate(&doc, 64);
    let base_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());

    doc.node_flags_mut(0, p).modifiers = vec![
        InlineModifier::AutoLevel,
        InlineModifier::Invert,
        InlineModifier::DropToFloor,
        InlineModifier::Clamp { min: 0.1, max: 0.9 },
    ];
    engine.evaluate(&doc, 64);
    let mod_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());
    assert_ne!(base_vals, mod_vals);
    assert!(mod_vals.iter().all(|&x| (0.1 - 1e-4..=0.9 + 1e-4).contains(&x)));

    // Bind Perlin scale via expression
    doc.node_flags_mut(0, p).modifiers.clear();
    doc.meta.variables.insert("scale_var".to_string(), 6.5);
    doc.meta
        .param_exprs
        .insert(expr_key(0, p, "scale"), "scale_var * 1.2".to_string());
    let resolved = resolve_graph_expressions(&doc);
    assert!(matches!(
        resolved.snarl.get_node(p),
        Some(TerrainNode::Perlin { scale, .. }) if (*scale - 7.8).abs() < 1e-4
    ));
    engine.evaluate(&doc, 64);
    let expr_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());
    assert_ne!(expr_vals, base_vals);
}

#[test]
fn test_graph10_11_seed_explorer_and_all_7_presets_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::graph::diagnostics::{validate_graph, DiagnosticSeverity};
    use orogenax::ui::seed_explorer::generate_seed_mutations;
    use std::collections::HashSet;

    assert!(
        PresetKind::all().len() >= 24,
        "Expected at least 24 showcase presets, got {}",
        PresetKind::all().len()
    );
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    for preset in PresetKind::all() {
        let doc = build_preset(*preset);
        let diags = validate_graph(&doc, &HashSet::new(), true);
        let errs: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(errs.is_empty(), "Preset {preset:?} has diagnostic errors: {errs:?}");

        engine.clear_cache();
        engine.evaluate(&doc, 64);
        let (h_opt, col_opt, _) = engine.get_output_node_fields(&doc);
        let vals = read_scalar_field(&engine.device, &engine.queue, &h_opt.unwrap());
        assert_finite_and_bounded(&vals, -1.0, 2.5)
            .unwrap_or_else(|e| panic!("Preset {preset:?} height bounds failed: {e}"));
        let mn = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            mx - mn > 1e-3,
            "Preset {preset:?} heightfield is flat (min={mn}, max={mx})"
        );
        let col = col_opt.unwrap_or_else(|| panic!("Preset {preset:?} missing Color output"));
        let rgba = read_color_field(&engine.device, &engine.queue, &col);
        let sum_rgb: u64 = rgba.chunks_exact(4).map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64).sum();
        assert!(sum_rgb > 10_000, "Preset {preset:?} color output unexpectedly dark: {sum_rgb}");
    }

    // Seed Explorer generates 9 distinct variations on AlpinePeaks node
    let alpine = build_preset(PresetKind::AlpinePeaks);
    let first_nid = alpine.snarl.node_ids().next().unwrap().0;
    let muts = generate_seed_mutations(&mut engine, &alpine, 0, first_nid, 9, 32, 1);
    assert_eq!(muts.len(), 9);
    assert_ne!(muts[0].2, muts[1].2, "Seed Explorer variants must differ visually");
}

fn make_single_sheet_doc(snarl: Snarl<TerrainNode>) -> GraphDoc {
    GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 64,
        build_res: 64,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: Default::default(),
        world_seed: orogenax::core::DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    }
}

#[test]
fn test_synth03_all_10_geological_primitives_gpu() {
    use orogenax::core::hash::{assert_finite_and_bounded, sha256_f32_slice};
    use orogenax::graph::node::GeoPrimitiveKind;

    let kinds = [
        GeoPrimitiveKind::MountainRange,
        GeoPrimitiveKind::Volcano,
        GeoPrimitiveKind::Canyon,
        GeoPrimitiveKind::Mesa,
        GeoPrimitiveKind::Island,
        GeoPrimitiveKind::SandDunes,
        GeoPrimitiveKind::FaultEscarpment,
        GeoPrimitiveKind::FoldedRidges,
        GeoPrimitiveKind::Badlands,
        GeoPrimitiveKind::GlacialValley,
    ];
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut hashes = Vec::new();
    for kind in kinds {
        let mut snarl = Snarl::new();
        let n0 = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_geo_primitive(kind));
        let out = snarl.insert_node(pos2(240.0, 0.0), TerrainNode::Output);
        snarl.connect(OutPinId { node: n0, output: 0 }, InPinId { node: out, input: 0 });
        let doc = make_single_sheet_doc(snarl);
        engine.clear_cache();
        engine.evaluate(&doc, 64);
        let (h_opt, _, _) = engine.get_output_node_fields(&doc);
        let h_tex = h_opt.expect("GeoPrimitive height output missing");
        let vals = read_scalar_field(&engine.device, &engine.queue, &h_tex);
        assert_finite_and_bounded(&vals, -1.0, 2.5)
            .unwrap_or_else(|e| panic!("{kind:?} failed bounds: {e}"));
        let min_v = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_v - min_v > 0.05,
            "{kind:?} produced nearly flat field ({min_v}..{max_v})"
        );
        let h = sha256_f32_slice(&vals);
        assert!(
            !hashes.contains(&h),
            "{kind:?} collided with another GeoPrimitive output"
        );
        hashes.push(h);
    }
    assert_eq!(hashes.len(), 10);
}

#[test]
fn test_synth04_stamp_library_blending_and_mask_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::graph::node::{BuiltinStamp, StampBlendMode};

    let presets = [
        BuiltinStamp::AlpinePeak,
        BuiltinStamp::Caldera,
        BuiltinStamp::CanyonGorge,
        BuiltinStamp::MesaButte,
        BuiltinStamp::CraterRim,
        BuiltinStamp::DuneField,
    ];
    let blends = [
        StampBlendMode::Add,
        StampBlendMode::Max,
        StampBlendMode::Blend,
        StampBlendMode::Subtract,
    ];

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    for preset in presets {
        for blend in blends {
            let mut snarl = Snarl::new();
            let base = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_gradient());
            let mut stamp_node = TerrainNode::default_stamp();
            if let TerrainNode::Stamp {
                ref mut builtin,
                ref mut blend_mode,
                ref mut center,
                ref mut height_scale,
                ref mut scale,
                ..
            } = stamp_node
            {
                *builtin = preset;
                *blend_mode = blend;
                *center = [0.25, 0.5];
                *height_scale = 1.25;
                *scale = 0.8;
            }
            let st = snarl.insert_node(pos2(200.0, 0.0), stamp_node);
            let out = snarl.insert_node(pos2(420.0, 0.0), TerrainNode::Output);
            snarl.connect(
                OutPinId { node: base, output: 0 },
                InPinId { node: st, input: 0 },
            );
            snarl.connect(
                OutPinId { node: st, output: 0 },
                InPinId { node: out, input: 0 },
            );
            snarl.connect(
                OutPinId { node: st, output: 1 },
                InPinId { node: out, input: 1 },
            );
            let doc = make_single_sheet_doc(snarl);
            engine.clear_cache();
            engine.evaluate(&doc, 64);
            let (h_opt, m_opt, _) = engine.get_output_node_fields(&doc);
            let h_vals = read_scalar_field(&engine.device, &engine.queue, &h_opt.unwrap());
            let m_vals = read_scalar_field(&engine.device, &engine.queue, &m_opt.unwrap());
            assert_finite_and_bounded(&h_vals, -1.5, 2.5).unwrap();
            assert_finite_and_bounded(&m_vals, 0.0, 1.0001).unwrap();
            let mask_max = m_vals.iter().copied().fold(0.0_f32, f32::max);
            assert!(mask_max > 0.1, "Stamp {preset:?} mask was empty");

            // Compare stamped output against plain base gradient
            let mut base_snarl = Snarl::new();
            let b0 = base_snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_gradient());
            let bout = base_snarl.insert_node(pos2(200.0, 0.0), TerrainNode::Output);
            base_snarl.connect(OutPinId { node: b0, output: 0 }, InPinId { node: bout, input: 0 });
            let bdoc = make_single_sheet_doc(base_snarl);
            engine.clear_cache();
            engine.evaluate(&bdoc, 64);
            let (bh_opt, _, _) = engine.get_output_node_fields(&bdoc);
            let bh_vals = read_scalar_field(&engine.device, &engine.queue, &bh_opt.unwrap());
            let diff = h_vals
                .iter()
                .zip(bh_vals.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                diff > 0.01,
                "Stamp {preset:?} / {blend:?} did not modify base terrain (diff={diff})"
            );
        }
    }
}

#[test]
fn test_synth06_extended_sculpt_brushes_symmetry_and_locks() {
    use orogenax::engine::sculpt::{apply_sculpt_dab_ex, BrushOptions};
    use orogenax::graph::node::BrushSymmetry;

    let res = 64usize;

    // All 6 newly added extended brushes modify grid smoothly & stay finite
    for kind in [
        BrushKind::SetHeight,
        BrushKind::Ramp,
        BrushKind::Terrace,
        BrushKind::Noise,
        BrushKind::Stamp,
        BrushKind::LiveErosion,
    ] {
        // Use sloped initial terrain so LiveErosion and slope-aware brushes have gradient
        let initial: Vec<f32> = (0..res * res)
            .map(|i| 0.2 + 0.6 * ((i / res) as f32 / (res - 1) as f32))
            .collect();
        let mut grid = initial.clone();
        let opts = BrushOptions {
            target_height: 0.7,
            ramp_start: Some(([0.2, 0.2], 0.2)),
            seed: 42,
            ..Default::default()
        };
        let modified = apply_sculpt_dab_ex(
            &mut grid,
            res as u32,
            [0.65, 0.65],
            kind,
            0.25,
            0.4,
            0.8,
            0.6,
            false,
            opts,
        );
        let max_diff = grid
            .iter()
            .zip(initial.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            modified && max_diff > 1e-4 && grid.iter().all(|v| v.is_finite()),
            "Extended brush {kind:?} failed: modified={modified}, max_diff={max_diff}"
        );
    }

    // MirrorX symmetry produces identical deltas on mirrored X columns
    let mut sym_grid = vec![0.0_f32; res * res];
    let sym_opts = BrushOptions {
        symmetry: BrushSymmetry::MirrorX,
        ..Default::default()
    };
    apply_sculpt_dab_ex(
        &mut sym_grid,
        res as u32,
        [0.25, 0.5],
        BrushKind::Raise,
        0.15,
        0.4,
        0.5,
        0.5,
        false,
        sym_opts,
    );
    let y = res / 2;
    let left_x = 16;
    let right_x = res - 1 - left_x;
    assert!(
        (sym_grid[y * res + left_x] - sym_grid[y * res + right_x]).abs() < 1e-4,
        "MirrorX failed: left={}, right={}",
        sym_grid[y * res + left_x],
        sym_grid[y * res + right_x]
    );

    // max_height_lock prevents exceeding ceiling
    let mut locked_grid = vec![0.3_f32; res * res];
    let lock_opts = BrushOptions {
        max_height_lock: 0.35,
        ..Default::default()
    };
    apply_sculpt_dab_ex(
        &mut locked_grid,
        res as u32,
        [0.5, 0.5],
        BrushKind::Raise,
        0.3,
        0.4,
        1.0,
        0.5,
        false,
        lock_opts,
    );
    for (i, &val) in locked_grid.iter().enumerate() {
        assert!(
            val <= 0.3501,
            "max_height_lock exceeded at {i}: {val}"
        );
    }
}

#[test]
fn test_sim02_03_dual_load_and_lithology_erosion_gpu() {
    use orogenax::core::hash::{assert_finite_and_bounded, sha256_f32_slice};
    use orogenax::graph::node::ErosionPreset;
    use orogenax::graph::schema::{ParamValue, TerrainNodeMeta};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");

    // 1. All 5 named presets apply cleanly via ParamValue::EnumIdx
    for (idx, expected) in [
        (1usize, ErosionPreset::Alpine),
        (2, ErosionPreset::Canyon),
        (3, ErosionPreset::Badlands),
        (4, ErosionPreset::GentleRolling),
        (5, ErosionPreset::Coastal),
    ] {
        let mut node = TerrainNode::default_hydraulic();
        assert!(node.set_param("preset", ParamValue::EnumIdx(idx)));
        assert!(matches!(node, TerrainNode::HydraulicErosion { preset, .. } if preset == expected));
    }

    // 2. Compare suspended-dominant vs bedload-dominant erosion outputs
    let run_hyd = |engine: &mut GpuEngine,
                   susp_ratio: f32,
                   downcutting: f32,
                   strata_strength: f32,
                   with_hardness: bool| -> Vec<f32> {
        let mut snarl = Snarl::new();
        let src = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
        let hard = snarl.insert_node(pos2(0.0, 180.0), TerrainNode::default_gradient());
        let mut hyd = TerrainNode::default_hydraulic();
        if let TerrainNode::HydraulicErosion {
            ref mut iterations,
            suspended_ratio: ref mut sr,
            downcutting: ref mut dc,
            strata_strength: ref mut ss,
            rock_softness: ref mut rs,
            ..
        } = hyd
        {
            *iterations = 48;
            *sr = susp_ratio;
            *dc = downcutting;
            *ss = strata_strength;
            *rs = 1.25;
        }
        let hyd_id = snarl.insert_node(pos2(240.0, 0.0), hyd);
        let out = snarl.insert_node(pos2(480.0, 0.0), TerrainNode::Output);
        snarl.connect(OutPinId { node: src, output: 0 }, InPinId { node: hyd_id, input: 0 });
        if with_hardness {
            snarl.connect(OutPinId { node: hard, output: 0 }, InPinId { node: hyd_id, input: 2 });
        }
        snarl.connect(OutPinId { node: hyd_id, output: 0 }, InPinId { node: out, input: 0 });
        let doc = make_single_sheet_doc(snarl);
        engine.clear_cache();
        engine.evaluate(&doc, 64);
        let (h_opt, _, _) = engine.get_output_node_fields(&doc);
        let vals = read_scalar_field(&engine.device, &engine.queue, &h_opt.unwrap());
        assert_finite_and_bounded(&vals, -1.0, 2.5).unwrap();
        vals
    };

    let h_susp = run_hyd(&mut engine, 0.92, 0.6, 0.0, false);
    let h_bed = run_hyd(&mut engine, 0.12, 2.1, 0.0, false);
    assert_ne!(
        sha256_f32_slice(&h_susp),
        sha256_f32_slice(&h_bed),
        "Dual-load suspended vs bedload controls must produce distinct landforms"
    );

    let h_lith = run_hyd(&mut engine, 0.50, 1.4, 0.75, true);
    assert_ne!(
        sha256_f32_slice(&h_lith),
        sha256_f32_slice(&h_bed),
        "Differential lithology hardness & 3D strata must alter erosion sculpting"
    );
}

#[test]
fn test_sim04_thermal_hardness_repose_and_exposed_bedrock_gpu() {
    use orogenax::core::hash::{assert_finite_and_bounded, sha256_f32_slice};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");

    let run_thm = |engine: &mut GpuEngine, strata_str: f32, with_hardness: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut snarl = Snarl::new();
        let mut mtn = TerrainNode::default_mountain();
        if let TerrainNode::Mountain { ref mut height, .. } = mtn {
            *height = 1.25;
        }
        let mtn_id = snarl.insert_node(pos2(0.0, 0.0), mtn);
        let grad_id = snarl.insert_node(pos2(0.0, 160.0), TerrainNode::default_gradient());
        let thm = TerrainNode::ThermalErosion {
            iterations: 36,
            talus_angle: 22.0,
            strength: 0.75,
            hardness_repose_boost: 35.0,
            strata_strength: strata_str,
            strata_freq: 14.0,
        };
        let thm_id = snarl.insert_node(pos2(240.0, 0.0), thm);
        let out = snarl.insert_node(pos2(500.0, 0.0), TerrainNode::Output);
        snarl.connect(OutPinId { node: mtn_id, output: 0 }, InPinId { node: thm_id, input: 0 });
        if with_hardness {
            snarl.connect(OutPinId { node: grad_id, output: 0 }, InPinId { node: thm_id, input: 2 });
        }
        snarl.connect(OutPinId { node: thm_id, output: 0 }, InPinId { node: out, input: 0 });
        snarl.connect(OutPinId { node: thm_id, output: 1 }, InPinId { node: out, input: 2 });
        snarl.connect(OutPinId { node: thm_id, output: 2 }, InPinId { node: out, input: 3 });

        let doc = make_single_sheet_doc(snarl);
        engine.clear_cache();
        engine.evaluate(&doc, 64);
        let h_tex = engine.get_cached_output(thm_id, 0).unwrap().clone();
        let t_tex = engine.get_cached_output(thm_id, 1).unwrap().clone();
        let b_tex = engine.get_cached_output(thm_id, 2).unwrap().clone();
        let h = read_scalar_field(&engine.device, &engine.queue, &h_tex);
        let t = read_scalar_field(&engine.device, &engine.queue, &t_tex);
        let b = read_scalar_field(&engine.device, &engine.queue, &b_tex);
        assert_finite_and_bounded(&h, -1.0, 2.5).unwrap();
        assert_finite_and_bounded(&t, 0.0, 1.0001).unwrap();
        assert_finite_and_bounded(&b, 0.0, 1.0001).unwrap();
        (h, t, b)
    };

    let (h_uniform, talus, bedrock) = run_thm(&mut engine, 0.0, false);
    let (h_hard, _, _) = run_thm(&mut engine, 0.65, true);
    let t_max = talus.iter().copied().fold(0.0_f32, f32::max);
    let b_max = bedrock.iter().copied().fold(0.0_f32, f32::max);
    assert!(t_max > 0.02, "Thermal talus mask should be non-empty (max={t_max})");
    assert!(b_max > 0.02, "Thermal exposed bedrock mask should be non-empty (max={b_max})");
    assert_ne!(
        sha256_f32_slice(&h_uniform),
        sha256_f32_slice(&h_hard),
        "Hardness-driven repose angle must differentiate hard vs soft thermal wasting"
    );
}

#[test]
fn test_sim06_hydrology_d8_dinf_polylines_shoreline_and_flowmap_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::engine::hydrology::solve_hydrology;
    use orogenax::graph::node::FlowRoutingMode;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");

    let run_rl = |engine: &mut GpuEngine, routing: FlowRoutingMode| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<u8>) {
        let mut snarl = Snarl::new();
        let src = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_ridged());
        let rl = TerrainNode::RiversLakes {
            river_threshold: 0.34,
            carve_depth: 0.14,
            carve_width: 2,
            lake_min_depth: 0.002,
            max_lake_depth: 0.35,
            routing,
            fill_pits: true,
        };
        let rl_id = snarl.insert_node(pos2(240.0, 0.0), rl);
        let out = snarl.insert_node(pos2(480.0, 0.0), TerrainNode::Output);
        snarl.connect(OutPinId { node: src, output: 0 }, InPinId { node: rl_id, input: 0 });
        snarl.connect(OutPinId { node: rl_id, output: 0 }, InPinId { node: out, input: 0 });
        snarl.connect(OutPinId { node: rl_id, output: 5 }, InPinId { node: out, input: 1 });
        snarl.connect(OutPinId { node: rl_id, output: 1 }, InPinId { node: out, input: 2 });
        snarl.connect(OutPinId { node: rl_id, output: 4 }, InPinId { node: out, input: 3 });

        let doc = make_single_sheet_doc(snarl);
        engine.clear_cache();
        engine.evaluate(&doc, 64);

        let h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rl_id, 0).unwrap());
        let r = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rl_id, 1).unwrap());
        let l = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rl_id, 2).unwrap());
        let ws = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rl_id, 3).unwrap());
        let sh = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rl_id, 4).unwrap());
        let fm = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(rl_id, 5).unwrap());
        (h, r, l, ws, sh, fm)
    };

    let (h8, r8, l8, ws8, sh8, fm8) = run_rl(&mut engine, FlowRoutingMode::D8);
    let (hd, rd, ld, wsd, shd, fmd) = run_rl(&mut engine, FlowRoutingMode::DInfinity);

    for arr in [&h8, &hd, &ws8, &wsd] {
        assert_finite_and_bounded(arr, -1.0, 2.5).unwrap();
    }
    for arr in [&r8, &rd, &l8, &ld, &sh8, &shd] {
        assert_finite_and_bounded(arr, 0.0, 1.0001).unwrap();
    }
    assert!(rd.iter().copied().fold(0.0_f32, f32::max) > 0.1, "DInfinity RiverMask empty");
    assert!(shd.iter().copied().fold(0.0_f32, f32::max) > 0.1, "ShorelineMask empty");
    assert_ne!(rd, r8, "D-Infinity and D8 should differ in continuous flow dispersion");
    assert_eq!(fm8.len(), 64 * 64 * 4);
    assert_eq!(fmd.len(), 64 * 64 * 4);

    // Direct polyline extraction check
    let res = 64usize;
    let slope_grid: Vec<f32> = (0..res * res)
        .map(|i| {
            let x = (i % res) as f32 / (res - 1) as f32;
            let y = (i / res) as f32 / (res - 1) as f32;
            0.8 * (1.0 - y) + (x - 0.5).abs() * 0.4 + ((x * 12.0).sin() * 0.03)
        })
        .collect();
    let hydro = solve_hydrology(
        &slope_grid,
        res as u32,
        0.30,
        0.1,
        1,
        0.002,
        0.35,
        FlowRoutingMode::DInfinity,
        true,
    );
    assert!(!hydro.river_polylines.is_empty(), "Expected extracted connected river polylines");
}

#[test]
fn test_qa02_hydrology_zero_sink_monotonic_and_extreme_slope_stability() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::engine::droplet_erosion::{simulate_droplet_erosion_with_hardness, DropletParams};
    use orogenax::engine::hydrology::{enforce_monotonic_downhill, solve_hydrology};
    use orogenax::graph::node::FlowRoutingMode;

    // 1. Priority-Flood guarantees zero unintended internal sinks
    let n = 48usize;
    let mut cratered = vec![0.0_f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let fx = (x as f32 / (n - 1) as f32) - 0.5;
            let fy = (y as f32 / (n - 1) as f32) - 0.5;
            let r = (fx * fx + fy * fy).sqrt();
            // Deep central caldera + multiple small closed pits
            let rim = (-(r - 0.25).powi(2) * 35.0).exp() * 0.7;
            let pits = (fx * 28.0).sin() * (fy * 28.0).sin() * 0.12;
            cratered[y * n + x] = (0.3 + rim + pits).max(0.0);
        }
    }
    let hydro = solve_hydrology(
        &cratered,
        n as u32,
        0.35,
        0.08,
        1,
        0.002,
        0.5,
        FlowRoutingMode::DInfinity,
        true,
    );
    // Every interior cell in filled_heights must have >= 1 neighbor strictly lower than itself
    for y in 1..n - 1 {
        for x in 1..n - 1 {
            let h = hydro.filled_heights[y * n + x];
            let mut has_lower = false;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nh = hydro.filled_heights[(y as isize + dy) as usize * n + (x as isize + dx) as usize];
                    if nh < h {
                        has_lower = true;
                    }
                }
            }
            assert!(
                has_lower,
                "Internal sink detected at ({x},{y}) elev={h}"
            );
        }
    }

    // 2. Monotonic downhill river polylines + spline helper never step upward downstream
    for poly in &hydro.river_polylines {
        for w in poly.windows(2) {
            assert!(
                w[1][2] <= w[0][2] + 1e-6,
                "River polyline stepped uphill: {} -> {}",
                w[0][2],
                w[1][2]
            );
        }
    }
    let mut bumps = vec![1.0, 0.8, 0.95, 0.6, 0.72, 0.2];
    enforce_monotonic_downhill(&mut bumps);
    assert!(bumps.windows(2).all(|w| w[1] <= w[0]));

    // 3. Extreme vertical cliff + long duration remains finite across Droplet & GPU Hydraulic/Thermal
    let res = 64usize;
    let mut cliff = vec![0.0_f32; res * res];
    for y in 0..res {
        for x in 0..res {
            cliff[y * res + x] = if x < res / 2 { 0.0 } else { 3.2 };
        }
    }
    let drop_res = simulate_droplet_erosion_with_hardness(
        &cliff,
        None,
        None,
        res,
        DropletParams {
            droplets: 12000,
            inertia: 0.2,
            sediment_capacity: 8.0,
            min_slope: 0.005,
            erode_speed: 0.9,
            deposit_speed: 0.6,
            evaporate_speed: 0.01,
            gravity: 10.0,
            max_steps: 96,
            radius: 3,
            seed: 7,
        },
        None,
    );
    assert_finite_and_bounded(&drop_res.height, -1.5, 4.0).unwrap();

    // Extreme GPU Hydraulic (120 iters) + Thermal (64 iters) on jagged Mountain
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let mut mtn = TerrainNode::default_mountain();
    if let TerrainNode::Mountain { ref mut height, ref mut ridge_strength, .. } = mtn {
        *height = 2.0;
        *ridge_strength = 1.0;
    }
    let m_id = snarl.insert_node(pos2(0.0, 0.0), mtn);
    let mut hyd = TerrainNode::default_hydraulic();
    if let TerrainNode::HydraulicErosion {
        ref mut iterations,
        ref mut rain_rate,
        ref mut erosion_rate,
        ref mut sediment_capacity,
        ..
    } = hyd
    {
        *iterations = 120;
        *rain_rate = 0.05;
        *erosion_rate = 0.95;
        *sediment_capacity = 10.0;
    }
    let hyd_id = snarl.insert_node(pos2(200.0, 0.0), hyd);
    let thm_id = snarl.insert_node(
        pos2(400.0, 0.0),
        TerrainNode::ThermalErosion {
            iterations: 64,
            talus_angle: 12.0,
            strength: 0.95,
            hardness_repose_boost: 30.0,
            strata_strength: 0.8,
            strata_freq: 20.0,
        },
    );
    let out = snarl.insert_node(pos2(600.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: m_id, output: 0 }, InPinId { node: hyd_id, input: 0 });
    snarl.connect(OutPinId { node: hyd_id, output: 0 }, InPinId { node: thm_id, input: 0 });
    snarl.connect(OutPinId { node: thm_id, output: 0 }, InPinId { node: out, input: 0 });
    let doc = make_single_sheet_doc(snarl);
    engine.clear_cache();
    engine.evaluate(&doc, 64);
    let (h_opt, _, _) = engine.get_output_node_fields(&doc);
    let extreme_h = read_scalar_field(&engine.device, &engine.queue, &h_opt.unwrap());
    assert_finite_and_bounded(&extreme_h, -2.0, 4.0).unwrap();
}

#[test]
fn test_game01_02_03_bezier_road_grade_and_monotonic_river_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::core::WorldBounds;
    use orogenax::engine::gameplay::{evaluate_spline_node, export_spline_json, subdivide_spline_curve};
    use orogenax::graph::node::{SplineCurveMode, SplinePointAttr};

    // 1. Open/closed CatmullRom & CubicBezier subdivision
    let pts = vec![[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]];
    let attrs = vec![
        SplinePointAttr {
            width_mul: 1.5,
            banking_deg: 5.0,
            ..Default::default()
        },
        SplinePointAttr::default(),
    ];
    let bez_closed = subdivide_spline_curve(&pts, &attrs, SplineCurveMode::CubicBezier, true, 8);
    assert!(bez_closed.len() > pts.len());
    assert_eq!(bez_closed.first().unwrap().0, bez_closed.last().unwrap().0);

    // 2. Road max-grade clamping + Shoulder/Exclusion/FlowMap GPU evaluation
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let road_node = TerrainNode::Spline {
        kind: SplineKind::Road,
        points: vec![[0.1, 0.5], [0.4, 0.55], [0.7, 0.45], [0.9, 0.5]],
        width: 0.04,
        falloff: 0.06,
        depth: 0.08,
        smoothness: 10,
        curve_mode: SplineCurveMode::CubicBezier,
        closed: false,
        max_grade_deg: 8.0,
        banking_deg: 8.0,
        bank_slope: 1.2,
        floodplain_width: 0.02,
        shoulder_noise: 0.3,
        point_attrs: attrs.clone(),
    };
    let sp_id = snarl.insert_node(pos2(240.0, 0.0), road_node);
    let out = snarl.insert_node(pos2(500.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: sp_id, input: 0 });
    snarl.connect(OutPinId { node: sp_id, output: 0 }, InPinId { node: out, input: 0 });
    snarl.connect(OutPinId { node: sp_id, output: 5 }, InPinId { node: out, input: 1 });
    snarl.connect(OutPinId { node: sp_id, output: 3 }, InPinId { node: out, input: 2 });
    snarl.connect(OutPinId { node: sp_id, output: 4 }, InPinId { node: out, input: 3 });

    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);
    let rh = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sp_id, 0).unwrap());
    let shoulder = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sp_id, 3).unwrap());
    let excl = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sp_id, 4).unwrap());
    let flow = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(sp_id, 5).unwrap());
    assert_finite_and_bounded(&rh, -1.0, 2.5).unwrap();
    assert!(shoulder.iter().copied().fold(0.0_f32, f32::max) > 0.1);
    assert!(excl.iter().copied().fold(0.0_f32, f32::max) > 0.5);
    assert_eq!(flow.len(), 64 * 64 * 4);

    // 3. River strict monotonic downhill + waterfall + JSON mesh export
    let res = 48u32;
    let bumpy: Vec<f32> = (0..res * res)
        .map(|i| {
            let x = (i % res) as f32 / (res - 1) as f32;
            0.7 * (1.0 - x) + ((x * 20.0).sin() * 0.15)
        })
        .collect();
    let river_eval = evaluate_spline_node(
        Some(&bumpy),
        res,
        SplineKind::River,
        SplineCurveMode::CatmullRom,
        false,
        &[[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]],
        &[],
        0.04,
        0.05,
        0.15,
        8,
        12.0,
        0.0,
        1.4,
        0.03,
        0.2,
        &WorldBounds::default(),
    );
    assert!(
        river_eval
            .centerline_heights
            .windows(2)
            .all(|w| w[1] <= w[0] + 1e-6),
        "Spline river centerline must be strictly monotonic downhill"
    );
    let json = export_spline_json(
        &[[0.1, 0.5], [0.5, 0.5], [0.9, 0.5]],
        &river_eval.centerline_heights,
        0.04,
        SplineKind::River,
        &WorldBounds::default(),
    );
    assert!(json.contains("\"River\"") && json.contains("width_m"));
}

#[test]
fn test_game04_poi_grading_zones_radial_and_polygon_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::graph::node::PoiBlendMode;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    for (radial, mode) in [
        (true, PoiBlendMode::FlattenExplicit),
        (false, PoiBlendMode::FlattenAverage),
        (true, PoiBlendMode::RaisePlateau),
    ] {
        let mut snarl = Snarl::new();
        let src = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
        let poi = TerrainNode::PoiZone {
            shape_radial: radial,
            center: [0.5, 0.5],
            radius: 0.2,
            vertices: vec![[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
            blend_mode: mode,
            target_height: 0.65,
            falloff: 0.06,
            noise_breakup: 0.0,
            seed: 9,
        };
        let p_id = snarl.insert_node(pos2(240.0, 0.0), poi);
        let out = snarl.insert_node(pos2(480.0, 0.0), TerrainNode::Output);
        snarl.connect(OutPinId { node: src, output: 0 }, InPinId { node: p_id, input: 0 });
        snarl.connect(OutPinId { node: p_id, output: 0 }, InPinId { node: out, input: 0 });
        snarl.connect(OutPinId { node: p_id, output: 1 }, InPinId { node: out, input: 2 });

        let doc = make_single_sheet_doc(snarl);
        engine.clear_cache();
        engine.evaluate(&doc, 64);
        let h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p_id, 0).unwrap());
        let m = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p_id, 1).unwrap());
        assert_finite_and_bounded(&h, -1.0, 2.5).unwrap();
        assert_finite_and_bounded(&m, 0.0, 1.0001).unwrap();
        // Interior center cell (32, 32) should have pad mask ~= 1.0 and be flat for explicit mode
        assert!(m[32 * 64 + 32] > 0.99);
        if mode == PoiBlendMode::FlattenExplicit {
            assert!((h[32 * 64 + 32] - 0.65).abs() < 1e-3);
        }
    }
}

#[test]
fn test_game05_06_walkability_sightline_and_hole_mask_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::core::WorldBounds;
    use orogenax::engine::gameplay::{analyze_walkability, evaluate_sightline};

    // 1. Walkability percentages sum cleanly to 100%
    let res = 64usize;
    let mut ramp = vec![0.0_f32; res * res];
    for y in 0..res {
        for x in 0..res {
            let u = x as f32 / (res - 1) as f32;
            ramp[y * res + x] = u * 0.6;
        }
    }
    let bounds = WorldBounds::default();
    let rep = analyze_walkability(&ramp, res, &bounds, 32.0, 45.0);
    assert!((rep.walkable_pct + rep.steep_pct + rep.cliff_pct - 100.0).abs() < 0.05);

    // 2. Sightline clear over flat terrain, blocked when central ridge rises
    let flat_los = evaluate_sightline(&ramp, res, &bounds, [0.1, 0.5], [0.9, 0.5], 1.7);
    assert!(flat_los.visible, "Linear ramp sightline must be clear");

    let mut ridge = ramp.clone();
    for y in 0..res {
        for x in 28..=36 {
            ridge[y * res + x] = 0.95;
        }
    }
    let blocked_los = evaluate_sightline(&ridge, res, &bounds, [0.1, 0.5], [0.9, 0.5], 1.7);
    assert!(!blocked_los.visible && blocked_los.first_occluder_t.is_some());

    // 3. HoleMask node -> Output pin 6 + Export hole_mask.png
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let base = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let grad = snarl.insert_node(pos2(0.0, 180.0), TerrainNode::default_gradient());
    let hole = snarl.insert_node(pos2(220.0, 80.0), TerrainNode::default_hole_mask());
    let out = snarl.insert_node(pos2(450.0, 80.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: base, output: 0 }, InPinId { node: hole, input: 0 });
    snarl.connect(OutPinId { node: grad, output: 0 }, InPinId { node: hole, input: 1 });
    snarl.connect(OutPinId { node: hole, output: 0 }, InPinId { node: out, input: 0 });
    snarl.connect(OutPinId { node: hole, output: 1 }, InPinId { node: out, input: 6 });
    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);
    let hf = engine.get_output_hole_mask(&doc).expect("HoleMask output missing");
    let h_vals = read_scalar_field(&engine.device, &engine.queue, &hf);
    assert_finite_and_bounded(&h_vals, 0.0, 1.0001).unwrap();
    assert!(h_vals.iter().any(|&v| v > 0.9) && h_vals.iter().any(|&v| v < 0.1));

    let out_dir = std::env::temp_dir().join("orogenax_test_hole_export");
    let _ = std::fs::remove_dir_all(&out_dir);
    let report = export_game_pack(
        &mut engine,
        &doc,
        &out_dir,
        &ExportSettings {
            resolution: 64,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(report.files_written.contains(&"hole_mask.png".to_string()));
    assert!(out_dir.join("hole_mask.png").exists());
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn test_mask02_distance_field_sdf_and_soil_wetness_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let base = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let poly = snarl.insert_node(pos2(0.0, 160.0), TerrainNode::default_polygon_shape());
    let mut sdf_node = TerrainNode::default_distance_field();
    if let TerrainNode::DistanceField {
        ref mut signed,
        ref mut invert,
        ref mut max_distance_m,
        ..
    } = sdf_node
    {
        *signed = true;
        *invert = false;
        *max_distance_m = 400.0;
    }
    let sdf_id = snarl.insert_node(pos2(240.0, 160.0), sdf_node);
    let mut sw_node = TerrainNode::default_soil_wetness();
    if let TerrainNode::SoilWetness {
        ref mut water_level, ..
    } = sw_node
    {
        *water_level = 0.52;
    }
    let sw_id = snarl.insert_node(pos2(240.0, 0.0), sw_node);
    let out = snarl.insert_node(pos2(480.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: poly, output: 0 }, InPinId { node: sdf_id, input: 0 });
    snarl.connect(OutPinId { node: base, output: 0 }, InPinId { node: sw_id, input: 0 });
    snarl.connect(OutPinId { node: base, output: 0 }, InPinId { node: out, input: 0 });
    snarl.connect(OutPinId { node: sdf_id, output: 0 }, InPinId { node: out, input: 2 });
    snarl.connect(OutPinId { node: sw_id, output: 0 }, InPinId { node: out, input: 3 });
    snarl.connect(OutPinId { node: sw_id, output: 1 }, InPinId { node: out, input: 4 });

    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);

    let sdf = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sdf_id, 0).unwrap());
    let soil = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sw_id, 0).unwrap());
    let wet = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sw_id, 1).unwrap());
    assert_finite_and_bounded(&sdf, 0.0, 1.0001).unwrap();
    assert_finite_and_bounded(&soil, 0.0, 1.0001).unwrap();
    assert_finite_and_bounded(&wet, 0.0, 1.0001).unwrap();

    // Signed SDF: center is inside (< 0.5), corner is outside (> 0.5)
    assert!(sdf[32 * 64 + 32] < 0.5, "Center should have negative signed SDF ({})", sdf[32 * 64 + 32]);
    assert!(sdf[0] > 0.5, "Corner should have positive signed SDF ({})", sdf[0]);
    assert!(soil.iter().copied().fold(0.0_f32, f32::max) > 0.2);
    assert!(wet.iter().copied().fold(0.0_f32, f32::max) > 0.1);
}

#[test]
fn test_mask05_06_channel_packer_satellite_color_and_physmat_export_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let per = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let grad = snarl.insert_node(pos2(0.0, 160.0), TerrainNode::default_gradient());

    // Reference temp image for SatelliteColor extraction
    let ref_dir = std::env::temp_dir().join("orogenax_test_sat_ref");
    std::fs::create_dir_all(&ref_dir).unwrap();
    let ref_img = ref_dir.join("sat_ref.png");
    let mut img_buf = image::RgbImage::new(32, 32);
    for (x, y, px) in img_buf.enumerate_pixels_mut() {
        *px = image::Rgb([(x * 7) as u8, (y * 6) as u8, ((x + y) * 3) as u8]);
    }
    img_buf.save(&ref_img).unwrap();

    let mut sat = TerrainNode::default_satellite_color();
    if let TerrainNode::SatelliteColor {
        ref mut ref_image_path,
        ..
    } = sat
    {
        *ref_image_path = ref_img.to_string_lossy().to_string();
    }
    let sat_id = snarl.insert_node(pos2(240.0, 0.0), sat);
    let pack_id = snarl.insert_node(pos2(240.0, 160.0), TerrainNode::default_channel_packer());
    let pm_id = snarl.insert_node(pos2(240.0, 320.0), TerrainNode::default_physmat_id());
    let out = snarl.insert_node(pos2(480.0, 0.0), TerrainNode::Output);

    snarl.connect(OutPinId { node: per, output: 0 }, InPinId { node: sat_id, input: 0 });
    snarl.connect(OutPinId { node: grad, output: 0 }, InPinId { node: pack_id, input: 0 });
    snarl.connect(OutPinId { node: per, output: 0 }, InPinId { node: pack_id, input: 1 });
    snarl.connect(OutPinId { node: per, output: 0 }, InPinId { node: pm_id, input: 0 });
    snarl.connect(OutPinId { node: per, output: 0 }, InPinId { node: out, input: 0 });
    snarl.connect(OutPinId { node: sat_id, output: 0 }, InPinId { node: out, input: 1 });
    snarl.connect(OutPinId { node: pm_id, output: 0 }, InPinId { node: out, input: 2 });

    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);

    let sat_c = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(sat_id, 0).unwrap());
    let pack_c = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(pack_id, 0).unwrap());
    let pm = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(pm_id, 0).unwrap());
    assert_eq!(sat_c.len(), 64 * 64 * 4);
    assert_eq!(pack_c.len(), 64 * 64 * 4);
    assert_finite_and_bounded(&pm, 0.0, 1.0001).unwrap();
    // Check ChannelPacker inverted alpha default (1.0 when invert_a = false)
    assert_eq!(pack_c[3], 255);

    let out_dir = ref_dir.join("pack");
    let rep = export_game_pack(
        &mut engine,
        &doc,
        &out_dir,
        &ExportSettings {
            resolution: 64,
            export_physmat_id: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep.files_written.contains(&"physmat_id.png".to_string()));
    assert!(rep.files_written.contains(&"physmat_id.raw".to_string()));
    assert!(rep.files_written.contains(&"physmat_legend.json".to_string()));
    let raw_bytes = std::fs::read(out_dir.join("physmat_id.raw")).unwrap();
    assert_eq!(raw_bytes.len(), 64 * 64);
    assert!(raw_bytes.iter().all(|&id| id <= 7));
    let _ = std::fs::remove_dir_all(&ref_dir);
}

#[test]
fn test_mask07_pbr_material_slots_viewport_lookdev() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = build_preset(PresetKind::AlpinePeaks);
    engine.evaluate(&doc, 64);
    let (h_opt, c_opt, _) = engine.get_output_node_fields(&doc);
    let hf = h_opt.unwrap();
    let dummy_s = engine.dummy_scalar_field(64);
    let dummy_c = engine.dummy_color_field(64);

    let mut vp = ViewportRenderer::new(engine.device.clone(), engine.queue.clone());
    vp.resize_headless([128, 128]);
    let cam = OrbitCamera::default();
    let mut settings_a = ViewportSettings::default();
    assert_eq!(settings_a.pbr_materials.len(), 4);
    settings_a.pbr_tiling_scale = 1.0;
    settings_a.pbr_triplanar_angle_deg = 25.0;
    vp.render(&cam, &settings_a, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
    let (_, _, px_a) = vp.readback_rgba();

    let mut settings_b = ViewportSettings::default();
    settings_b.pbr_tiling_scale = 4.5;
    settings_b.pbr_triplanar_angle_deg = 62.0;
    settings_b.pbr_height_contrast = 0.9;
    vp.render(&cam, &settings_b, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
    let (_, _, px_b) = vp.readback_rgba();
    assert_ne!(px_a, px_b, "Changing PBR slot LookDev parameters must change rendered frame");
}

#[test]
fn test_bio02_biome_composer_whittaker_normalized_masks_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let grad = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_gradient());
    let bio_id = snarl.insert_node(pos2(240.0, 0.0), TerrainNode::default_biome_composer());
    let out = snarl.insert_node(pos2(480.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: grad, output: 0 }, InPinId { node: bio_id, input: 0 });
    snarl.connect(OutPinId { node: grad, output: 0 }, InPinId { node: out, input: 0 });
    snarl.connect(OutPinId { node: bio_id, output: 7 }, InPinId { node: out, input: 1 });
    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);

    let b_id = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(bio_id, 0).unwrap());
    let m0 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(bio_id, 1).unwrap());
    let m1 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(bio_id, 2).unwrap());
    let m2 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(bio_id, 3).unwrap());
    let m3 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(bio_id, 4).unwrap());
    let m4 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(bio_id, 5).unwrap());
    let m5 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(bio_id, 6).unwrap());
    let b_col = read_color_field(&engine.device, &engine.queue, engine.get_cached_output(bio_id, 7).unwrap());
    assert_finite_and_bounded(&b_id, 0.0, 1.0001).unwrap();
    assert_eq!(b_col.len(), 64 * 64 * 4);

    for i in 0..b_id.len() {
        let sum = m0[i] + m1[i] + m2[i] + m3[i] + m4[i] + m5[i];
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "Biome weight sum != 1.0 at {i}: {sum}"
        );
    }
}

#[test]
fn test_bio03_05_bridson_poisson_scatter_spacing_exclusion_and_exports_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::graph::node::ScatterAlgorithm;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let per = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let road = snarl.insert_node(
        pos2(0.0, 180.0),
        TerrainNode::Spline {
            kind: SplineKind::Road,
            points: vec![[0.1, 0.5], [0.9, 0.5]],
            width: 0.12,
            falloff: 0.04,
            depth: 0.0,
            smoothness: 6,
            curve_mode: orogenax::graph::node::SplineCurveMode::CatmullRom,
            closed: false,
            max_grade_deg: 15.0,
            banking_deg: 0.0,
            bank_slope: 1.2,
            floodplain_width: 0.0,
            shoulder_noise: 0.0,
            point_attrs: Vec::new(),
        },
    );
    let mut sc = TerrainNode::default_asset_scatter();
    if let TerrainNode::AssetScatter {
        ref mut algorithm,
        ref mut min_spacing_m,
        ref mut max_slope_deg,
        ref mut min_elevation,
        ref mut density,
        ..
    } = sc
    {
        *algorithm = ScatterAlgorithm::PoissonDisk;
        *min_spacing_m = 64.0;
        *max_slope_deg = 70.0;
        *min_elevation = 0.0;
        *density = 1.0;
    }
    let sc_id = snarl.insert_node(pos2(260.0, 60.0), sc);
    let out = snarl.insert_node(pos2(500.0, 60.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: per, output: 0 }, InPinId { node: sc_id, input: 0 });
    snarl.connect(OutPinId { node: road, output: 4 }, InPinId { node: sc_id, input: 2 });
    snarl.connect(OutPinId { node: per, output: 0 }, InPinId { node: out, input: 0 });
    snarl.connect(OutPinId { node: sc_id, output: 0 }, InPinId { node: out, input: 2 });

    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);

    let prev = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(sc_id, 0).unwrap());
    assert_finite_and_bounded(&prev, 0.0, 1.0001).unwrap();
    let insts = engine.get_scatter_instances(0, sc_id).expect("AssetScatter instances missing");
    assert!(insts.len() >= 10, "Too few Poisson instances generated: {}", insts.len());

    // Verify Poisson minimum spacing invariant (converted back from world [-1..1] to normalized UV)
    let min_uv = 64.0_f32 / 2048.0;
    for i in 0..insts.len() {
        // Road runs across Z (UV.y) == 0.5 with width 0.12 => world z in [-0.24..0.24] is excluded
        assert!(
            insts[i].pos_xyz[2].abs() > 0.15,
            "Instance spawned inside Road exclusion corridor at z={}",
            insts[i].pos_xyz[2]
        );
        for j in (i + 1)..insts.len() {
            let dx = (insts[i].pos_xyz[0] - insts[j].pos_xyz[0]) * 0.5;
            let dz = (insts[i].pos_xyz[2] - insts[j].pos_xyz[2]) * 0.5;
            let dist = (dx * dx + dz * dz).sqrt();
            assert!(
                dist >= min_uv * 0.98,
                "Poisson spacing violated: {dist} < {}",
                min_uv * 0.98
            );
        }
    }

    // Also test JitteredGrid & ClusteredPatch generate finite non-empty outputs
    for algo in [ScatterAlgorithm::JitteredGrid, ScatterAlgorithm::ClusteredPatch] {
        let mut s2 = Snarl::new();
        let p2 = s2.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
        let mut n2 = TerrainNode::default_asset_scatter();
        if let TerrainNode::AssetScatter {
            ref mut algorithm,
            ref mut min_spacing_m,
            ref mut max_slope_deg,
            ref mut min_elevation,
            ..
        } = n2
        {
            *algorithm = algo;
            *min_spacing_m = 90.0;
            *max_slope_deg = 70.0;
            *min_elevation = 0.0;
        }
        let sc2 = s2.insert_node(pos2(220.0, 0.0), n2);
        let o2 = s2.insert_node(pos2(440.0, 0.0), TerrainNode::Output);
        s2.connect(OutPinId { node: p2, output: 0 }, InPinId { node: sc2, input: 0 });
        s2.connect(OutPinId { node: p2, output: 0 }, InPinId { node: o2, input: 0 });
        let d2 = make_single_sheet_doc(s2);
        engine.clear_cache();
        engine.evaluate(&d2, 64);
        let inst2 = engine.get_scatter_instances(0, sc2).unwrap();
        assert!(!inst2.is_empty(), "{algo:?} generated zero instances");
    }

    // Re-evaluate primary doc and export JSON/CSV/Binary scatter pack
    engine.clear_cache();
    engine.evaluate(&doc, 64);
    let out_dir = std::env::temp_dir().join("orogenax_test_scatter_export");
    let _ = std::fs::remove_dir_all(&out_dir);
    let rep = export_game_pack(
        &mut engine,
        &doc,
        &out_dir,
        &ExportSettings {
            resolution: 64,
            export_scatter: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep.files_written.contains(&"scatter/instances.json".to_string()));
    assert!(rep.files_written.contains(&"scatter/instances.csv".to_string()));
    assert!(rep.files_written.contains(&"scatter/instances.bin".to_string()));
    assert!(std::fs::metadata(out_dir.join("scatter/instances.bin")).unwrap().len() > 8);
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn test_perf01_cpu_fallback_gpu_parity() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::engine::cpu_fallback::cpu_evaluate_heightfield;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");

    // 1. Exact Perlin parity check between WGSL GPU and rayon CPU fallback
    let mut snarl = Snarl::new();
    let per = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let out = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: per, output: 0 }, InPinId { node: out, input: 0 });
    let doc = make_single_sheet_doc(snarl);

    engine.evaluate(&doc, 64);
    let gpu_h = read_scalar_field(&engine.device, &engine.queue, &engine.get_output_node_fields(&doc).0.unwrap());
    let cpu_h = cpu_evaluate_heightfield(&doc, 64).expect("CPU fallback failed");
    assert_eq!(gpu_h.len(), cpu_h.len());
    let max_diff = gpu_h
        .iter()
        .zip(cpu_h.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 5e-3,
        "GPU/CPU Perlin parity diverged: max_diff={max_diff}"
    );

    // 2. Multi-node CPU fallback pipeline (Perlin -> Blur -> ThermalErosion -> Output)
    let mut s2 = Snarl::new();
    let p2 = s2.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let b2 = s2.insert_node(pos2(200.0, 0.0), TerrainNode::default_blur());
    let t2 = s2.insert_node(pos2(400.0, 0.0), TerrainNode::default_thermal());
    let o2 = s2.insert_node(pos2(600.0, 0.0), TerrainNode::Output);
    s2.connect(OutPinId { node: p2, output: 0 }, InPinId { node: b2, input: 0 });
    s2.connect(OutPinId { node: b2, output: 0 }, InPinId { node: t2, input: 0 });
    s2.connect(OutPinId { node: t2, output: 0 }, InPinId { node: o2, input: 0 });
    let d2 = make_single_sheet_doc(s2);
    let cpu_pipe = cpu_evaluate_heightfield(&d2, 64).expect("Multi-node CPU fallback failed");
    assert_finite_and_bounded(&cpu_pipe, -1.0, 2.5).unwrap();
}

#[test]
fn test_perf06_prebake_vram_ram_estimator_and_guardrails() {
    use orogenax::engine::budget::{estimate_graph_bake_budget, BudgetRiskLevel};

    let doc = build_preset(PresetKind::AlpinePeaks);
    let est_1k = estimate_graph_bake_budget(
        &doc,
        &ExportSettings {
            resolution: 1024,
            ..Default::default()
        },
    );
    assert_eq!(est_1k.risk, BudgetRiskLevel::Safe);
    assert_eq!(est_1k.tile_grid, 1);

    let est_16k = estimate_graph_bake_budget(
        &doc,
        &ExportSettings {
            resolution: 16384,
            export_exr32: true,
            ..Default::default()
        },
    );
    assert_eq!(est_16k.risk, BudgetRiskLevel::High);
    assert!(est_16k.warning.is_some());
    assert!(est_16k.suggested_safe_res <= 4096);
    assert!(est_16k.tile_grid >= 8);
    assert!(est_16k.peak_ram_mb > est_1k.peak_ram_mb);
}

#[test]
fn test_view03_04_overlays_shadows_water_and_seam_inspector() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = build_preset(PresetKind::AlpinePeaks);
    engine.evaluate(&doc, 64);
    let (h_opt, c_opt, _) = engine.get_output_node_fields(&doc);
    let hf = h_opt.unwrap();
    let dummy_s = engine.dummy_scalar_field(64);
    let dummy_c = engine.dummy_color_field(64);

    let mut vp = ViewportRenderer::new(engine.device.clone(), engine.queue.clone());
    vp.resize_headless([128, 128]);
    let cam = OrbitCamera::default();

    let mut s_base = ViewportSettings::default();
    s_base.shadows_enabled = true;
    vp.render(&cam, &s_base, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
    let (_, _, px_lit) = vp.readback_rgba();

    let mut s_noshadow = ViewportSettings::default();
    s_noshadow.shadows_enabled = false;
    vp.render(&cam, &s_noshadow, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
    let (_, _, px_noshad) = vp.readback_rgba();
    assert_ne!(px_lit, px_noshad, "Shadow toggle must alter terrain lighting");

    let mut s_seam = ViewportSettings::default();
    s_seam.seam_grid_overlay = true;
    s_seam.seam_tiles = 4;
    vp.render(&cam, &s_seam, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
    let (_, _, px_seam) = vp.readback_rgba();
    assert_ne!(px_lit, px_seam, "Seam grid inspector must overlay boundary lines");

    let mut s_water = ViewportSettings::default();
    s_water.water_enabled = true;
    s_water.water_level = 0.45;
    vp.render(&cam, &s_water, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
    let (_, _, px_water) = vp.readback_rgba();
    assert_ne!(px_lit, px_water, "Depth-tinted water plane & foam must render visibly");
}

#[test]
fn test_view06_adaptive_clipmap_lod_geometry_and_render() {
    use orogenax::viewport::mesh::build_clipmap_geometry;

    let (verts, idxs) = build_clipmap_geometry(4, 48);
    assert!(!verts.is_empty() && !idxs.is_empty());
    assert_eq!(idxs.len() % 3, 0);
    assert!(idxs.len() < 255 * 255 * 6, "Clipmap must use fewer triangles than brute 256^2 grid");
    for &idx in &idxs {
        assert!((idx as usize) < verts.len());
    }
    let min_x = verts.iter().map(|v| v.pos[0]).fold(f32::INFINITY, f32::min);
    let max_x = verts.iter().map(|v| v.pos[0]).fold(f32::NEG_INFINITY, f32::max);
    assert!((min_x + 1.0).abs() < 1e-5 && (max_x - 1.0).abs() < 1e-5);
}

#[test]
fn test_exp02_adaptive_mesh_lods_skirts_and_collision() {
    use orogenax::engine::cpu_fallback::cpu_perlin_fbm;
    use orogenax::export::mesh_export::{
        build_adaptive_terrain_mesh, export_lod_chain_and_collision, save_mesh_buffers_glb,
        MeshExportMode, MeshExportOptions,
    };

    let heights = cpu_perlin_fbm(128, 6.0, 5, 0.55, 2.1, 77, [0.0, 0.0], [0.0, 0.0, 1.0, 1.0]);
    let opts = MeshExportOptions {
        mode: MeshExportMode::AdaptiveQuadtree,
        max_grid_res: 128,
        error_threshold: 0.25,
        skirt_depth_m: 12.0,
        bake_vertex_colors: true,
        export_lods: true,
        export_collision: true,
    };

    let mesh = build_adaptive_terrain_mesh(&heights, 128, 128, &opts, 2048.0, 400.0);
    let mut no_skirt_opts = opts.clone();
    no_skirt_opts.skirt_depth_m = 0.0;
    let mesh_no_skirt = build_adaptive_terrain_mesh(&heights, 128, 128, &no_skirt_opts, 2048.0, 400.0);
    assert!(mesh.positions.len() > 25);
    assert!(mesh.positions.len() > mesh_no_skirt.positions.len());
    assert_eq!(mesh.indices.len() % 3, 0);
    assert!(mesh.colors.as_ref().is_some_and(|c| c.len() == mesh.positions.len()));
    let min_mesh_boundary_y = mesh_no_skirt
        .positions
        .iter()
        .filter(|p| p[0].abs() >= 1023.5 || p[2].abs() >= 1023.5)
        .map(|p| p[1])
        .fold(f32::INFINITY, f32::min);
    assert!(
        mesh.pos_min[1] <= (min_mesh_boundary_y - 12.0) + 1e-3,
        "Expected watertight skirt extending 12m below min_mesh_boundary_y={min_mesh_boundary_y}, got pos_min[1]={}",
        mesh.pos_min[1]
    );

    let tmp = std::env::temp_dir().join("orogenax_test_exp02_lods");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    save_mesh_buffers_glb(&tmp.join("terrain.glb"), &mesh).unwrap();
    let files = export_lod_chain_and_collision(&tmp, &heights, 128, 128, 2048.0, 400.0, &opts).unwrap();
    assert!(files.contains(&"terrain_lod0.glb".to_string()));
    assert!(files.contains(&"terrain_lod4.glb".to_string()));
    assert!(files.contains(&"terrain_collision.glb".to_string()));
    assert!(files.contains(&"terrain_collision.obj".to_string()));

    let mut tri_counts = Vec::new();
    for lod in 0..=4 {
        let bytes = std::fs::read(tmp.join(format!("terrain_lod{lod}.glb"))).unwrap();
        assert_eq!(&bytes[0..4], b"glTF");
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(&bytes[16..20], b"JSON");
        let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
        let attrs = &gltf["meshes"][0]["primitives"][0]["attributes"];
        assert!(attrs.get("COLOR_0").is_some(), "Missing COLOR_0 in LOD{lod}");
        assert!(attrs.get("TEXCOORD_1").is_some(), "Missing TEXCOORD_1 in LOD{lod}");
        let idx_acc = gltf["meshes"][0]["primitives"][0]["indices"].as_u64().unwrap() as usize;
        let icount = gltf["accessors"][idx_acc]["count"].as_u64().unwrap() as usize;
        tri_counts.push(icount / 3);
    }
    assert!(tri_counts[0] > tri_counts[1] && tri_counts[1] >= tri_counts[2] && tri_counts[2] >= tri_counts[4], "Expected LOD tri reduction, got {tri_counts:?}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_exp03_engine_presets_ue5_unity_godot_bevy() {
    use orogenax::export::presets::{
        apply_preset_to_settings, compute_ue5_z_scale, EnginePreset,
    };

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = GraphDoc::default();
    let base_tmp = std::env::temp_dir().join("orogenax_test_exp03_presets");
    let _ = std::fs::remove_dir_all(&base_tmp);

    // UE5
    let mut ue_s = ExportSettings {
        resolution: 256,
        mesh_lod: 32,
        height_scale_meters: 512.0,
        export_obj: false,
        export_glb: false,
        export_png16: false,
        export_normal: false,
        export_albedo: false,
        export_extra_masks: false,
        ..Default::default()
    };
    apply_preset_to_settings(EnginePreset::UnrealEngine5, &mut ue_s);
    ue_s.export_normal = false;
    let ue_rep = export_game_pack(&mut engine, &doc, &base_tmp.join("ue5"), &ue_s).unwrap();
    assert!(ue_rep.files_written.contains(&"ue5/Heightmap_x0_y0.r16".to_string()));
    assert_eq!(std::fs::metadata(base_tmp.join("ue5/ue5/Heightmap_x0_y0.r16")).unwrap().len(), 505 * 505 * 2);
    assert!((compute_ue5_z_scale(512.0) - 100.0).abs() < 1e-4);

    // Unity
    let mut un_s = ue_s.clone();
    apply_preset_to_settings(EnginePreset::Unity, &mut un_s);
    un_s.export_normal = false;
    let un_rep = export_game_pack(&mut engine, &doc, &base_tmp.join("unity"), &un_s).unwrap();
    assert!(un_rep.files_written.contains(&"unity/heightmap.raw".to_string()));
    assert_eq!(std::fs::metadata(base_tmp.join("unity/unity/heightmap.raw")).unwrap().len(), 513 * 513 * 2);

    // Godot
    let mut gd_s = ue_s.clone();
    apply_preset_to_settings(EnginePreset::GodotTerrain3D, &mut gd_s);
    gd_s.export_normal = false;
    gd_s.export_glb = false;
    let gd_rep = export_game_pack(&mut engine, &doc, &base_tmp.join("godot"), &gd_s).unwrap();
    assert!(gd_rep.files_written.contains(&"godot/heightmap.exr".to_string()));
    assert!(gd_rep.files_written.contains(&"godot/region_manifest.json".to_string()));

    // Bevy
    let mut bv_s = ue_s.clone();
    apply_preset_to_settings(EnginePreset::BevyRust, &mut bv_s);
    bv_s.export_glb = false;
    bv_s.export_mesh_lods = false;
    let bv_rep = export_game_pack(&mut engine, &doc, &base_tmp.join("bevy"), &bv_s).unwrap();
    assert!(bv_rep.files_written.contains(&"bevy/heightmap.f32.bin".to_string()));
    assert!(bv_rep.files_written.contains(&"bevy/world_manifest.json".to_string()));
    assert_eq!(std::fs::metadata(base_tmp.join("bevy/bevy/heightmap.f32.bin")).unwrap().len(), 256 * 256 * 4);

    let _ = std::fs::remove_dir_all(&base_tmp);
}

#[test]
fn test_exp05_water_river_ribbon_and_lake_mesh_export() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let perlin = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let hydro = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_rivers_lakes());
    let spline = snarl.insert_node(pos2(400.0, 0.0), TerrainNode::default_spline());
    let out = snarl.insert_node(pos2(600.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: perlin, output: 0 }, InPinId { node: hydro, input: 0 });
    snarl.connect(OutPinId { node: hydro, output: 0 }, InPinId { node: spline, input: 0 });
    snarl.connect(OutPinId { node: spline, output: 0 }, InPinId { node: out, input: 0 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 128,
        build_res: 128,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    let tmp = std::env::temp_dir().join("orogenax_test_exp05_water");
    let _ = std::fs::remove_dir_all(&tmp);
    let settings = ExportSettings {
        resolution: 128,
        mesh_lod: 32,
        export_obj: false,
        export_glb: false,
        export_png16: false,
        export_r16: false,
        export_normal: false,
        export_albedo: false,
        export_splatmap: false,
        export_extra_masks: false,
        export_water_meshes: true,
        ..Default::default()
    };
    let report = export_game_pack(&mut engine, &doc, &tmp, &settings).unwrap();
    assert!(report.files_written.contains(&"water/river_ribbons.glb".to_string()));
    assert!(report.files_written.contains(&"water/river_ribbons.obj".to_string()));

    let bytes = std::fs::read(tmp.join("water/river_ribbons.glb")).unwrap();
    assert_eq!(&bytes[0..4], b"glTF");
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    assert!(gltf["meshes"][0]["primitives"][0]["attributes"].get("COLOR_0").is_some());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_exp06_tactical_minimap_and_tile_pyramid_export() {
    use orogenax::core::{WorldBounds, DEFAULT_WORLD_SEED};
    use orogenax::graph::node::SplineKind;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let perlin = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let hydro = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_rivers_lakes());
    let mut road = TerrainNode::default_spline();
    if let TerrainNode::Spline { ref mut kind, .. } = road {
        *kind = SplineKind::Road;
    }
    let road_id = snarl.insert_node(pos2(400.0, 0.0), road);
    let poi = snarl.insert_node(pos2(600.0, 0.0), TerrainNode::default_poi_zone());
    let out = snarl.insert_node(pos2(800.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: perlin, output: 0 }, InPinId { node: hydro, input: 0 });
    snarl.connect(OutPinId { node: hydro, output: 0 }, InPinId { node: road_id, input: 0 });
    snarl.connect(OutPinId { node: road_id, output: 0 }, InPinId { node: poi, input: 0 });
    snarl.connect(OutPinId { node: poi, output: 0 }, InPinId { node: out, input: 0 });

    let doc = GraphDoc {
        snarl,
        selected: None,
        inspected: None,
        preview_res: 256,
        build_res: 256,
        extra_sheets: Vec::new(),
        active_sheet: 0,
        inspected_sheet: 0,
        world_bounds: WorldBounds::default(),
        world_seed: DEFAULT_WORLD_SEED,
        node_flags: std::collections::BTreeMap::new(),
        compare_node: None,
        backdrops: Vec::new(),
        meta: Default::default(),
    };

    let tmp = std::env::temp_dir().join("orogenax_test_exp06_minimap");
    let _ = std::fs::remove_dir_all(&tmp);
    let settings = ExportSettings {
        resolution: 256,
        mesh_lod: 32,
        export_obj: false,
        export_glb: false,
        export_png16: false,
        export_r16: false,
        export_normal: false,
        export_albedo: false,
        export_splatmap: false,
        export_extra_masks: false,
        export_minimap: true,
        minimap_tile_levels: 2,
        ..Default::default()
    };
    let report = export_game_pack(&mut engine, &doc, &tmp, &settings).unwrap();
    assert!(report.files_written.contains(&"minimap.png".to_string()));
    assert!(report.files_written.contains(&"minimap_tiles/z0_x0_y0.png".to_string()));
    assert!(report.files_written.contains(&"minimap_tiles/z1_x1_y1.png".to_string()));
    assert!(report.files_written.contains(&"minimap_tiles/z2_x3_y3.png".to_string()));
    assert!(report.files_written.contains(&"minimap_tiles/tiles.json".to_string()));

    let img = image::open(tmp.join("minimap.png")).unwrap().to_rgba8();
    assert_eq!(img.dimensions(), (256, 256));
    let distinct_lumas: std::collections::HashSet<u8> = img.pixels().map(|p| p[0]).collect();
    assert!(distinct_lumas.len() > 16, "Minimap should have rich cartographic variation");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_alloc_field_no_buffer_aliasing_on_unbypass_and_reroute_slot_reuse() {
    use std::sync::Arc;
    use orogenax::core::hash::assert_finite_and_bounded;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");

    let mut snarl = Snarl::new();
    let per = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let mtn = snarl.insert_node(pos2(0.0, 140.0), TerrainNode::default_mountain());
    let comb = snarl.insert_node(pos2(220.0, 60.0), TerrainNode::default_combine());
    let warp = snarl.insert_node(pos2(440.0, 60.0), TerrainNode::default_warp());
    let out = snarl.insert_node(pos2(660.0, 60.0), TerrainNode::Output);

    snarl.connect(OutPinId { node: per, output: 0 }, InPinId { node: comb, input: 0 });
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: comb, input: 1 });
    snarl.connect(OutPinId { node: comb, output: 0 }, InPinId { node: warp, input: 0 });
    snarl.connect(OutPinId { node: warp, output: 0 }, InPinId { node: out, input: 0 });

    let mut doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);

    let comb_buf_initial = engine
        .get_cached_output(comb, 0)
        .expect("Combine output cached")
        .clone();
    let comb_vals_initial = read_scalar_field(&engine.device, &engine.queue, &comb_buf_initial);

    // 1. Bypass -> Unbypass on Warp (used to alias Combine buffer into Warp's cache slot)
    doc.node_flags_mut(0, warp).bypassed = true;
    engine.evaluate(&doc, 64);
    let warp_bypassed = engine.get_cached_output(warp, 0).unwrap();
    assert!(
        Arc::ptr_eq(&comb_buf_initial.buffer, &warp_bypassed.buffer),
        "Bypassed Warp should forward upstream Combine GpuField"
    );

    doc.node_flags_mut(0, warp).bypassed = false;
    engine.evaluate(&doc, 64);

    let comb_after_unbypass = engine.get_cached_output(comb, 0).unwrap().clone();
    let warp_after_unbypass = engine.get_cached_output(warp, 0).unwrap().clone();
    assert!(
        !Arc::ptr_eq(&comb_after_unbypass.buffer, &warp_after_unbypass.buffer),
        "Un-bypassed Warp must allocate its own output buffer rather than aliasing Combine's"
    );
    let comb_vals_after = read_scalar_field(&engine.device, &engine.queue, &comb_after_unbypass);
    let warp_vals_after = read_scalar_field(&engine.device, &engine.queue, &warp_after_unbypass);
    assert_eq!(comb_vals_initial, comb_vals_after, "Combine buffer must remain untouched");
    assert_ne!(comb_vals_after, warp_vals_after, "Warp must compute warped terrain");

    // 2. Delete pass-through Reroute and immediately reuse its NodeId slot for a new Warp
    let rr = doc
        .snarl
        .insert_node(pos2(330.0, 200.0), TerrainNode::default_reroute());
    doc.snarl
        .connect(OutPinId { node: comb, output: 0 }, InPinId { node: rr, input: 0 });
    engine.evaluate(&doc, 64);
    assert!(Arc::ptr_eq(
        &engine.get_cached_output(rr, 0).unwrap().buffer,
        &comb_after_unbypass.buffer
    ));

    let _removed = doc.snarl.remove_node(rr);
    let new_warp = doc
        .snarl
        .insert_node(pos2(330.0, 200.0), TerrainNode::default_warp());
    assert_eq!(
        new_warp, rr,
        "Expected Snarl slab to reuse deleted Reroute NodeId slot"
    );
    doc.snarl
        .connect(OutPinId { node: comb, output: 0 }, InPinId { node: new_warp, input: 0 });
    engine.evaluate(&doc, 64);

    let new_warp_out = engine.get_cached_output(new_warp, 0).unwrap().clone();
    assert!(
        !Arc::ptr_eq(&new_warp_out.buffer, &comb_after_unbypass.buffer),
        "Reused NodeId slot must not alias upstream Combine buffer"
    );
    let new_warp_vals = read_scalar_field(&engine.device, &engine.queue, &new_warp_out);
    assert_finite_and_bounded(&new_warp_vals, -1.0, 3.0).unwrap();

    // 3. External GpuField clone held (simulating viewport / readback reader) while upstream updates
    let held_clone = comb_after_unbypass;
    if let Some(TerrainNode::Combine { ratio, .. }) = doc.snarl.get_node_mut(comb) {
        *ratio = 0.85;
    }
    engine.evaluate(&doc, 64);
    let comb_updated = engine.get_cached_output(comb, 0).unwrap();
    assert!(
        !Arc::ptr_eq(&held_clone.buffer, &comb_updated.buffer),
        "Re-evaluating Combine while an external clone is held must allocate a fresh buffer"
    );
}

#[test]
fn test_diorama_skirt_mesh_watertight_and_env_presets_render() {
    use orogenax::viewport::mesh::create_diorama_skirt_mesh;
    use orogenax::viewport::{EnvironmentPreset, MeshQuality};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let skirt_64 = create_diorama_skirt_mesh(&engine.device, 64);
    assert_eq!(
        skirt_64.index_count,
        (64 - 1) * 24 + 6,
        "Watertight 4-wall diorama + bottom cap index count mismatch"
    );

    let doc = build_preset(PresetKind::AlpinePeaks);
    engine.evaluate(&doc, 64);
    let (h_opt, c_opt, _) = engine.get_output_node_fields(&doc);
    let hf = h_opt.unwrap();
    let dummy_s = engine.dummy_scalar_field(64);
    let dummy_c = engine.dummy_color_field(64);

    let mut vp = ViewportRenderer::new(engine.device.clone(), engine.queue.clone());
    vp.resize_headless([160, 160]);
    vp.set_mesh_quality(MeshQuality::Draft);
    assert_eq!(vp.mesh_quality(), MeshQuality::Draft);
    vp.set_mesh_quality(MeshQuality::High);
    assert_eq!(vp.mesh_quality(), MeshQuality::High);

    let cam = OrbitCamera::default();
    let mut frames = Vec::new();
    for preset in EnvironmentPreset::ALL {
        let mut settings = ViewportSettings::default();
        settings.env_preset = preset;
        let (az, el) = preset.recommended_sun();
        settings.sun_azimuth_deg = az;
        settings.sun_elevation_deg = el;
        settings.water_enabled = true;
        settings.water_level = 0.25;
        settings.diorama_base = true;
        settings.ground_grid = true;
        vp.render(&cam, &settings, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
        let (w, h, px) = vp.readback_rgba();
        assert_eq!((w, h), (160, 160));
        frames.push((preset, px));
    }

    assert_ne!(
        frames[0].1, frames[1].1,
        "AlpineSky and GoldenHour must render distinct atmospheric frames"
    );
    assert_ne!(
        frames[0].1, frames[3].1,
        "AlpineSky and StudioDark must render distinct background/lighting"
    );

    let mut no_diorama = ViewportSettings::default();
    no_diorama.diorama_base = false;
    no_diorama.ground_grid = false;
    vp.render(&cam, &no_diorama, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
    let (_, _, px_no_diorama) = vp.readback_rgba();

    let mut with_diorama = ViewportSettings::default();
    with_diorama.diorama_base = true;
    with_diorama.ground_grid = true;
    vp.render(&cam, &with_diorama, &hf, c_opt.as_ref(), None, &dummy_s, &dummy_c);
    let (_, _, px_with_diorama) = vp.readback_rgba();
    assert_ne!(
        px_no_diorama, px_with_diorama,
        "Diorama skirt + ground grid must be visibly rendered when enabled"
    );
}

#[test]
fn test_extended_inline_modifiers_levels_spline_and_mute() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::graph::modifiers::{apply_inline_modifiers, eval_spline_curve, InlineModifier};

    // 1. Verify monotone cubic Hermite spline curve stays bounded and exact at control points
    let s_curve = [[0.0, 0.0], [0.3, 0.15], [0.7, 0.85], [1.0, 1.0]];
    assert!((eval_spline_curve(&s_curve, 0.0) - 0.0).abs() < 1e-5);
    assert!((eval_spline_curve(&s_curve, 0.3) - 0.15).abs() < 1e-4);
    assert!((eval_spline_curve(&s_curve, 0.7) - 0.85).abs() < 1e-4);
    assert!((eval_spline_curve(&s_curve, 1.0) - 1.0).abs() < 1e-5);
    let mut prev = -1.0f32;
    for i in 0..=40 {
        let y = eval_spline_curve(&s_curve, i as f32 / 40.0);
        assert!(y >= prev - 1e-5 && (0.0..=1.0).contains(&y));
        prev = y;
    }

    // 2. Verify catalog has all 21 modifiers and serde roundtrips cleanly
    let cat = InlineModifier::catalog();
    assert_eq!(cat.len(), 21);
    let all_mods: Vec<InlineModifier> = cat.iter().map(|(_, _, m)| m.clone()).collect();
    let json = serde_json::to_string(&all_mods).expect("serialize InlineModifier catalog");
    let decoded: Vec<InlineModifier> =
        serde_json::from_str(&json).expect("deserialize InlineModifier catalog");
    assert_eq!(all_mods, decoded);

    // 3. Apply every new modifier individually on a synthetic ramp and assert finite/effective output
    let res = 32usize;
    let base: Vec<f32> = (0..res * res)
        .map(|i| i as f32 / (res * res - 1) as f32)
        .collect();
    for (_, _, m) in &cat {
        let mut buf = base.clone();
        apply_inline_modifiers(&mut buf, res, std::slice::from_ref(m));
        assert_finite_and_bounded(&buf, -1.0, 2.5).unwrap();
    }

    // Levels output remapping check
    let mut lvl = base.clone();
    apply_inline_modifiers(
        &mut lvl,
        res,
        &[InlineModifier::Levels {
            in_min: 0.2,
            in_max: 0.8,
            gamma: 1.0,
            out_min: 0.1,
            out_max: 0.9,
        }],
    );
    assert!((lvl[0] - 0.1).abs() < 1e-4);
    assert!((lvl[lvl.len() - 1] - 0.9).abs() < 1e-4);

    // 4. Verify NodeFlags::active_modifiers() muting inside GPU evaluation
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let p = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let out = snarl.insert_node(pos2(220.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: p, output: 0 }, InPinId { node: out, input: 0 });
    let mut doc = make_single_sheet_doc(snarl);

    engine.evaluate(&doc, 64);
    let orig = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());

    let flags = doc.node_flags_mut(0, p);
    flags.modifiers = vec![InlineModifier::Invert];
    flags.modifier_muted = vec![true];
    assert!(flags.active_modifiers().is_empty());
    engine.evaluate(&doc, 64);
    let muted_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());
    assert_eq!(orig, muted_vals, "Muted modifier must not alter GPU node output");

    doc.node_flags_mut(0, p).modifier_muted = vec![false];
    doc.node_flags_mut(0, p).modifiers.push(InlineModifier::SplineCurve {
        points: s_curve.to_vec(),
    });
    engine.evaluate(&doc, 64);
    let active_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(p, 0).unwrap());
    assert_ne!(orig, active_vals, "Active Invert + SplineCurve must alter GPU output");
}

#[test]
fn test_standalone_modifier_nodes_levels_spline_and_mask_gpu() {
    use std::collections::HashSet;
    use orogenax::graph::modifiers::InlineModifier;
    use orogenax::graph::node::NodeCategory;

    // 1. All catalog entries must have unique shortcodes, and standalone modifiers must sit under Modifier
    let catalog = TerrainNode::catalog();
    let mut shortcodes = HashSet::new();
    for e in catalog {
        assert!(
            shortcodes.insert(e.shortcode),
            "Duplicate catalog shortcode '{}' on '{}'",
            e.shortcode,
            e.name
        );
    }
    let has_levels = catalog
        .iter()
        .any(|e| e.name == "Levels" && e.category == NodeCategory::Modifier);
    let has_spline = catalog
        .iter()
        .any(|e| e.name == "Spline Curve" && e.category == NodeCategory::Modifier);
    assert!(has_levels, "Levels must appear in Modifier catalog");
    assert!(has_spline, "Spline Curve must appear in Modifier catalog");

    // 2. Evaluate Mountain -> Levels -> Spline Curve (with Mix + Mask) on GPU
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let mask = snarl.insert_node(pos2(0.0, 180.0), TerrainNode::default_height_mask());
    let lvl = snarl.insert_node(
        pos2(240.0, 0.0),
        TerrainNode::ModifierOp {
            modifier: InlineModifier::Levels {
                in_min: 0.15,
                in_max: 0.85,
                gamma: 1.4,
                out_min: 0.05,
                out_max: 0.95,
            },
            mix: 0.85,
        },
    );
    let crv = snarl.insert_node(
        pos2(480.0, 0.0),
        TerrainNode::ModifierOp {
            modifier: InlineModifier::SplineCurve {
                points: vec![[0.0, 0.0], [0.35, 0.15], [0.65, 0.85], [1.0, 1.0]],
            },
            mix: 1.0,
        },
    );
    let out = snarl.insert_node(pos2(720.0, 0.0), TerrainNode::Output);

    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: mask, input: 0 });
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: lvl, input: 0 });
    snarl.connect(OutPinId { node: mask, output: 0 }, InPinId { node: lvl, input: 1 });
    snarl.connect(OutPinId { node: lvl, output: 0 }, InPinId { node: crv, input: 0 });
    snarl.connect(OutPinId { node: crv, output: 0 }, InPinId { node: out, input: 0 });

    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);

    let mtn_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mtn, 0).unwrap());
    let lvl_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(lvl, 0).unwrap());
    let crv_vals = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(crv, 0).unwrap());

    assert!(
        lvl_vals.iter().all(|v| v.is_finite() && (-0.5..=2.0).contains(v)),
        "Masked Levels values must stay finite and bounded"
    );
    assert!(
        crv_vals.iter().all(|v| v.is_finite() && (-0.5..=2.0).contains(v)),
        "Spline Curve values must stay finite and bounded"
    );
    assert_ne!(mtn_vals, lvl_vals, "Masked Levels node must modify heightfield");
    assert_ne!(lvl_vals, crv_vals, "Spline Curve node must further modify heightfield");
}

fn spike_metrics(h: &[f32], res: usize) -> (f32, f32, usize) {
    let mut max_lap = 0.0f32;
    let mut sum_lap = 0.0f32;
    let mut spike_cnt = 0usize;
    let mut n = 0usize;
    for y in 1..(res - 1) {
        for x in 1..(res - 1) {
            let i = y * res + x;
            let avg = 0.25 * (h[i - 1] + h[i + 1] + h[i - res] + h[i + res]);
            let lap = (h[i] - avg).abs();
            if lap > max_lap {
                max_lap = lap;
            }
            sum_lap += lap;
            if lap > 0.045 {
                spike_cnt += 1;
            }
            n += 1;
        }
    }
    (max_lap, sum_lap / (n.max(1) as f32), spike_cnt)
}

#[test]
fn test_reworked_hydraulic_no_spikes_on_terraced_canyon_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::graph::presets::{build_preset, PresetKind};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let doc = build_preset(PresetKind::ErodedCanyon);
    let res = 256u32;
    engine.evaluate(&doc, res);

    let (warp_id, hyd_id) = {
        let mut w = None;
        let mut h = None;
        for (nid, node) in doc.snarl.node_ids() {
            if matches!(node, TerrainNode::Warp { .. }) {
                w = Some(nid);
            } else if matches!(node, TerrainNode::HydraulicErosion { .. }) {
                h = Some(nid);
            }
        }
        (w.unwrap(), h.unwrap())
    };

    let pre = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(warp_id, 0).unwrap());
    let post = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(hyd_id, 0).unwrap());
    let flow = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(hyd_id, 1).unwrap());
    let wear = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(hyd_id, 2).unwrap());
    let dep = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(hyd_id, 3).unwrap());

    assert_finite_and_bounded(&post, -1.0, 2.5).unwrap();
    assert_finite_and_bounded(&flow, 0.0, 1.0001).unwrap();
    assert_finite_and_bounded(&wear, 0.0, 1.0001).unwrap();
    assert_finite_and_bounded(&dep, 0.0, 1.0001).unwrap();

    let (pre_max_lap, pre_mean_lap, pre_spikes) = spike_metrics(&pre, res as usize);
    let (post_max_lap, post_mean_lap, post_spikes) = spike_metrics(&post, res as usize);
    let mean_abs_delta: f32 = pre
        .iter()
        .zip(post.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / (pre.len() as f32);

    assert!(mean_abs_delta > 0.002, "Hydraulic erosion must meaningfully sculpt canyon (delta={mean_abs_delta})");
    assert!(
        post_max_lap <= pre_max_lap * 1.5 + 0.020,
        "Hydraulic erosion must NOT amplify vertical spikes (pre_max_lap={pre_max_lap}, post_max_lap={post_max_lap})"
    );
    assert!(
        post_spikes <= pre_spikes + 20,
        "Hydraulic erosion must NOT introduce spike curtains (pre_spikes={pre_spikes}, post_spikes={post_spikes})"
    );
    assert!(
        post_mean_lap <= pre_mean_lap * 1.6 + 0.005,
        "Mean roughness must stay smooth and geological (pre={pre_mean_lap}, post={post_mean_lap})"
    );
    assert!(flow.iter().copied().fold(0.0f32, f32::max) > 0.05, "Flow mask should be rich");
    assert!(wear.iter().copied().fold(0.0f32, f32::max) > 0.05, "Wear mask should be rich");
    assert!(dep.iter().copied().fold(0.0f32, f32::max) > 0.05, "Deposition mask should be rich");
}

#[test]
fn test_reworked_thermal_mass_conservation_and_no_oscillation_gpu() {
    use orogenax::core::hash::assert_finite_and_bounded;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let res = 64u32;
    let n = res as usize;
    let mut cliff = vec![0.0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            cliff[y * n + x] = if x < n / 2 { 0.15 } else { 0.85 };
        }
    }

    let tmp_path = std::env::temp_dir().join("orogenax_thermal_cliff_test.r16");
    let r16_bytes: Vec<u8> = cliff
        .iter()
        .flat_map(|&v| ((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes())
        .collect();
    std::fs::write(&tmp_path, &r16_bytes).unwrap();

    let mut snarl = Snarl::new();
    let src = snarl.insert_node(
        pos2(0.0, 0.0),
        TerrainNode::FileInput {
            path: tmp_path.to_string_lossy().to_string(),
            is_color: false,
            normalize: false,
            invert: false,
            r16_size: res,
        },
    );
    let thm = snarl.insert_node(
        pos2(240.0, 0.0),
        TerrainNode::ThermalErosion {
            iterations: 36,
            talus_angle: 32.0,
            strength: 0.85,
            hardness_repose_boost: 0.0,
            strata_strength: 0.0,
            strata_freq: 12.0,
        },
    );
    let out = snarl.insert_node(pos2(480.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: src, output: 0 }, InPinId { node: thm, input: 0 });
    snarl.connect(OutPinId { node: thm, output: 0 }, InPinId { node: out, input: 0 });

    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, res);

    let h0 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(src, 0).unwrap());
    let h1 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(thm, 0).unwrap());
    let _ = std::fs::remove_file(&tmp_path);

    assert_finite_and_bounded(&h1, 0.0, 1.0).unwrap();

    let sum0: f64 = h0.iter().map(|&v| v as f64).sum();
    let sum1: f64 = h1.iter().map(|&v| v as f64).sum();
    assert!(
        (sum0 - sum1).abs() < 1e-2,
        "2-pass thermal erosion must strictly conserve mass (sum0={sum0}, sum1={sum1})"
    );

    // Middle row must be monotonically non-decreasing across the cliff (zero oscillation).
    let row = &h1[(n / 2) * n..(n / 2 + 1) * n];
    for x in 0..(n - 1) {
        assert!(
            row[x + 1] + 1e-4 >= row[x],
            "Thermal talus profile must be monotonic without checkerboard oscillation at x={x}: {} -> {}",
            row[x],
            row[x + 1]
        );
    }
}

#[test]
fn test_new_erosion_nodes_stream_power_wind_coastal_gpu() {
    use orogenax::core::hash::{assert_finite_and_bounded, sha256_f32_slice};
    use orogenax::graph::schema::TerrainNodeMeta;
    use std::collections::HashSet;

    // Verify catalog shortcode uniqueness across all nodes (including 3 new erosion nodes).
    let mut codes = HashSet::new();
    for entry in TerrainNode::catalog() {
        assert!(codes.insert(entry.shortcode), "Duplicate catalog shortcode: {}", entry.shortcode);
    }
    assert!(codes.contains("spe"));
    assert!(codes.contains("wind"));
    assert!(codes.contains("coast"));

    // Verify schema round-trip on all 3 new nodes.
    for node in [
        TerrainNode::default_stream_power_erosion(),
        TerrainNode::default_wind_erosion(),
        TerrainNode::default_coastal_erosion(),
    ] {
        let mut copy = node.clone();
        for p in node.param_schema() {
            let v = node.get_param(p.key).expect(p.key);
            assert!(copy.set_param(p.key, v.clone()));
            assert_eq!(copy.get_param(p.key).as_ref(), Some(&v));
        }
    }

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let res = 96u32;

    let build_and_eval = |engine: &mut GpuEngine, erosion_node: TerrainNode| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>) {
        let mut snarl = Snarl::new();
        let src = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
        let er = snarl.insert_node(pos2(240.0, 0.0), erosion_node);
        let out = snarl.insert_node(pos2(500.0, 0.0), TerrainNode::Output);
        snarl.connect(OutPinId { node: src, output: 0 }, InPinId { node: er, input: 0 });
        snarl.connect(OutPinId { node: er, output: 0 }, InPinId { node: out, input: 0 });
        let doc = make_single_sheet_doc(snarl);
        engine.clear_cache();
        engine.evaluate(&doc, res);
        let base = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(src, 0).unwrap());
        let h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(er, 0).unwrap());
        let m1 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(er, 1).unwrap());
        let m2 = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(er, 2).unwrap());
        let m3 = engine.get_cached_output(er, 3).map(|f| read_scalar_field(&engine.device, &engine.queue, f));
        assert_finite_and_bounded(&h, -1.5, 3.0).unwrap();
        assert_finite_and_bounded(&m1, 0.0, 1.0001).unwrap();
        assert_finite_and_bounded(&m2, 0.0, 1.0001).unwrap();
        if let Some(ref v3) = m3 {
            assert_finite_and_bounded(v3, 0.0, 1.0001).unwrap();
        }
        (base, h, m1, m2, m3)
    };

    // 1. StreamPowerErosion
    let (base, sp_h, sp_drain, sp_wear, sp_dep) =
        build_and_eval(&mut engine, TerrainNode::default_stream_power_erosion());
    let (_, sp_h2, _, _, _) =
        build_and_eval(&mut engine, TerrainNode::default_stream_power_erosion());
    assert_eq!(sha256_f32_slice(&sp_h), sha256_f32_slice(&sp_h2), "StreamPower must be deterministic");
    assert_ne!(base, sp_h, "StreamPower must modify terrain");
    assert!(sp_drain.iter().copied().fold(0.0f32, f32::max) > 0.15, "StreamPower drainage mask must be rich");
    assert!(sp_wear.iter().copied().fold(0.0f32, f32::max) > 0.05, "StreamPower wear mask must be non-empty");
    assert!(sp_dep.is_some());

    // 2. WindErosion
    let (base_w, w_h, w_scour, w_sand, _) =
        build_and_eval(&mut engine, TerrainNode::default_wind_erosion());
    assert_ne!(base_w, w_h, "WindErosion must modify terrain");
    assert!(w_scour.iter().copied().fold(0.0f32, f32::max) > 0.02, "Wind scour mask must be non-empty");
    assert!(w_sand.iter().copied().fold(0.0f32, f32::max) > 0.02, "Wind sand mask must be non-empty");

    // 3. CoastalErosion
    let (base_c, c_h, c_beach, c_cliff, c_shoal) =
        build_and_eval(&mut engine, TerrainNode::default_coastal_erosion());
    assert_ne!(base_c, c_h, "CoastalErosion must modify terrain");
    assert!(c_beach.iter().copied().fold(0.0f32, f32::max) > 0.05, "Coastal beach mask must be non-empty");
    assert!(c_cliff.iter().copied().fold(0.0f32, f32::max) > 0.02 || c_shoal.unwrap().iter().copied().fold(0.0f32, f32::max) > 0.05);
}

#[test]
fn test_output_inline_modifiers_gpu_fast_path_and_multi_res_cache() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::graph::{apply_inline_modifiers, InlineModifier};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut snarl = Snarl::new();
    let mtn = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let hyd = snarl.insert_node(pos2(240.0, 0.0), TerrainNode::default_hydraulic());
    let out = snarl.insert_node(pos2(480.0, 0.0), TerrainNode::Output);
    snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: hyd, input: 0 });
    snarl.connect(OutPinId { node: hyd, output: 0 }, InPinId { node: out, input: 0 });

    let mut doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, 64);
    let base_out = read_scalar_field(
        &engine.device,
        &engine.queue,
        &engine.get_output_node_fields(&doc).0.unwrap(),
    );

    // 1. Inline BiasGain modifier directly on Output MUST execute on GPU and match CPU math.
    let bg_mod = InlineModifier::BiasGain {
        bias: 0.72,
        gain: 0.38,
    };
    doc.node_flags_mut(0, out).modifiers.push(bg_mod.clone());
    doc.node_flags_mut(0, out).modifier_muted.push(false);
    let r_mod = engine.evaluate(&doc, 64);
    assert_eq!(r_mod.nodes_dispatched, 1, "Only Output modifier pass should dispatch (upstream cached)");
    let gpu_out = read_scalar_field(
        &engine.device,
        &engine.queue,
        &engine.get_output_node_fields(&doc).0.unwrap(),
    );
    assert_finite_and_bounded(&gpu_out, -0.5, 2.0).unwrap();
    let mut cpu_ref = base_out.clone();
    apply_inline_modifiers(&mut cpu_ref, 64, &[bg_mod]);
    let max_err = gpu_out
        .iter()
        .zip(cpu_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "GPU BiasGain on Output must match CPU apply_inline_modifiers (max_err={max_err})"
    );
    assert_ne!(base_out, gpu_out);

    // 2. Multi-resolution cache preservation: evaluating at 128 must NOT evict 64 cache!
    engine.evaluate(&doc, 128);
    let r_back = engine.evaluate(&doc, 64);
    assert_eq!(
        r_back.nodes_dispatched, 0,
        "Returning to 64 after 128 idle-upgrade must hit cache with zero dispatches"
    );

    // 3. Pre-mod cache fast path on heavy HydraulicErosion node:
    // First attach Levels (computes base + saves pre-mod), then tweak Levels -> only 1 dispatch!
    doc.node_flags_mut(0, hyd).modifiers.push(InlineModifier::Levels {
        in_min: 0.05,
        in_max: 0.95,
        gamma: 1.2,
        out_min: 0.0,
        out_max: 1.0,
    });
    doc.node_flags_mut(0, hyd).modifier_muted.push(false);
    engine.evaluate(&doc, 64);
    let mut hyd_vals_1 = read_scalar_field(
        &engine.device,
        &engine.queue,
        engine.get_cached_output(hyd, 0).unwrap(),
    );

    doc.node_flags_mut(0, hyd).modifiers[0] = InlineModifier::SplineCurve {
        points: vec![[0.0, 0.0], [0.35, 0.75], [0.7, 0.45], [1.0, 1.0]],
    };
    let r_tweak = engine.evaluate(&doc, 64);
    // Only hyd (via fast pre_mod_cache) + out modifier should dispatch; mtn stays cached.
    assert_eq!(r_tweak.nodes_dispatched, 2);
    let hyd_vals_2 = read_scalar_field(
        &engine.device,
        &engine.queue,
        engine.get_cached_output(hyd, 0).unwrap(),
    );
    assert_finite_and_bounded(&hyd_vals_2, -0.5, 2.0).unwrap();
    assert_ne!(hyd_vals_1, hyd_vals_2);
    hyd_vals_1.clear();
}

#[test]
fn test_stratify_node_gpu_tilted_folded_and_mask() {
    use orogenax::core::hash::assert_finite_and_bounded;

    let mut engine = GpuEngine::new_headless().expect("headless wgpu engine");
    let mut doc = GraphDoc::default();
    doc.snarl = Snarl::new();
    let mtn = doc
        .snarl
        .insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let strat = doc
        .snarl
        .insert_node(pos2(200.0, 0.0), TerrainNode::default_stratify());
    let out = doc.snarl.insert_node(pos2(400.0, 0.0), TerrainNode::Output);
    doc.snarl.connect(
        OutPinId { node: mtn, output: 0 },
        InPinId { node: strat, input: 0 },
    );
    doc.snarl.connect(
        OutPinId { node: strat, output: 0 },
        InPinId { node: out, input: 0 },
    );
    doc.inspected = Some((out, 0));

    let res = engine.evaluate(&doc, 128);
    assert!(res.nodes_dispatched >= 2);
    let mtn_vals = read_scalar_field(
        &engine.device,
        &engine.queue,
        engine.get_cached_output(mtn, 0).unwrap(),
    );
    let strat_h = read_scalar_field(
        &engine.device,
        &engine.queue,
        engine.get_cached_output(strat, 0).unwrap(),
    );
    let strat_m = read_scalar_field(
        &engine.device,
        &engine.queue,
        engine.get_cached_output(strat, 1).unwrap(),
    );
    assert_finite_and_bounded(&strat_h, -1.0, 2.0).unwrap();
    assert_finite_and_bounded(&strat_m, 0.0, 1.0).unwrap();

    let mean = |xs: &[f32]| xs.iter().copied().sum::<f32>() / xs.len() as f32;
    let range = |xs: &[f32]| {
        let mn = xs.iter().copied().fold(f32::INFINITY, f32::min);
        let mx = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        mx - mn
    };
    let mean_diff = (mean(&strat_h) - mean(&mtn_vals)).abs();
    assert!(
        mean_diff < 0.05,
        "Stratify must not drift mean height excessively (got {mean_diff})"
    );
    assert!(range(&strat_m) > 0.2, "Strata mask must be non-constant");
    let max_delta = mtn_vals
        .iter()
        .zip(&strat_h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_delta > 0.01, "Stratify must measurably shape terrain");

    let hash_a = orogenax::core::hash::sha256_f32_slice(&strat_h);

    // Changing tilt & folding changes output deterministically
    if let Some(TerrainNode::Stratify {
        tilt_deg,
        warp_strength,
        ..
    }) = doc.snarl.get_node_mut(strat)
    {
        *tilt_deg = -24.0;
        *warp_strength = 0.85;
    }
    let _ = engine.evaluate(&doc, 128);
    let strat_h_b = read_scalar_field(
        &engine.device,
        &engine.queue,
        engine.get_cached_output(strat, 0).unwrap(),
    );
    let hash_b = orogenax::core::hash::sha256_f32_slice(&strat_h_b);
    assert_ne!(hash_a, hash_b);

    // CPU fallback parity bounds check (using Perlin, which cpu_fallback implements natively)
    let mut cpu_doc = GraphDoc::default();
    cpu_doc.snarl = Snarl::new();
    let p_node = cpu_doc
        .snarl
        .insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let s_node = cpu_doc
        .snarl
        .insert_node(pos2(200.0, 0.0), TerrainNode::default_stratify());
    let o_node = cpu_doc
        .snarl
        .insert_node(pos2(400.0, 0.0), TerrainNode::Output);
    cpu_doc.snarl.connect(
        OutPinId { node: p_node, output: 0 },
        InPinId { node: s_node, input: 0 },
    );
    cpu_doc.snarl.connect(
        OutPinId { node: s_node, output: 0 },
        InPinId { node: o_node, input: 0 },
    );
    let cpu_h = orogenax::engine::cpu_fallback::cpu_evaluate_heightfield(&cpu_doc, 64)
        .expect("cpu fallback stratify");
    assert_finite_and_bounded(&cpu_h, -1.0, 2.0).unwrap();
    assert!(range(&cpu_h) > 0.05);
}

#[test]
fn test_fracture_fault_transpose_gpu_and_cpu_parity() {
    use orogenax::core::hash::assert_finite_and_bounded;
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut doc = GraphDoc::default();
    doc.snarl = Snarl::new();
    let mtn = doc
        .snarl
        .insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let detail = doc
        .snarl
        .insert_node(pos2(0.0, 140.0), TerrainNode::default_perlin());
    let frac = doc
        .snarl
        .insert_node(pos2(180.0, 0.0), TerrainNode::default_fracture());
    let flt = doc
        .snarl
        .insert_node(pos2(360.0, 0.0), TerrainNode::default_fault());
    let trp = doc
        .snarl
        .insert_node(pos2(540.0, 60.0), TerrainNode::default_transpose());
    let out = doc
        .snarl
        .insert_node(pos2(720.0, 60.0), TerrainNode::Output);

    doc.snarl.connect(
        OutPinId { node: mtn, output: 0 },
        InPinId { node: frac, input: 0 },
    );
    doc.snarl.connect(
        OutPinId { node: frac, output: 0 },
        InPinId { node: flt, input: 0 },
    );
    doc.snarl.connect(
        OutPinId { node: flt, output: 0 },
        InPinId { node: trp, input: 0 },
    );
    doc.snarl.connect(
        OutPinId { node: detail, output: 0 },
        InPinId { node: trp, input: 1 },
    );
    doc.snarl.connect(
        OutPinId { node: trp, output: 0 },
        InPinId { node: out, input: 0 },
    );

    let _ = engine.evaluate(&doc, 96);
    let range = |v: &[f32]| {
        let mn = v.iter().copied().fold(f32::INFINITY, f32::min);
        let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        mx - mn
    };
    let mean = |v: &[f32]| v.iter().copied().sum::<f32>() / v.len().max(1) as f32;

    let frac_h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(frac, 0).unwrap());
    let frac_m = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(frac, 1).unwrap());
    assert_finite_and_bounded(&frac_h, -1.0, 2.0).unwrap();
    assert_finite_and_bounded(&frac_m, 0.0, 1.0).unwrap();
    assert!(range(&frac_m) > 0.25, "Fracture Cracks mask must be non-trivial");

    let flt_h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(flt, 0).unwrap());
    let flt_m = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(flt, 1).unwrap());
    assert_finite_and_bounded(&flt_h, -1.0, 2.0).unwrap();
    assert_finite_and_bounded(&flt_m, 0.0, 1.0).unwrap();
    assert!(range(&flt_m) > 0.25, "Fault FaultLine mask must be non-trivial");

    let trp_h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(trp, 0).unwrap());
    let trp_d = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(trp, 1).unwrap());
    assert_finite_and_bounded(&trp_h, -1.0, 2.0).unwrap();
    assert_finite_and_bounded(&trp_d, 0.0, 1.0).unwrap();
    assert!(range(&trp_d) > 0.05, "Transpose DetailDelta mask must carry detail");
    assert!(
        (mean(&trp_h) - mean(&flt_h)).abs() < 0.03,
        "Transpose must preserve target mean elevation (delta={})",
        (mean(&trp_h) - mean(&flt_h)).abs()
    );

    // CPU fallback parity over Mountain -> Warp -> Fracture -> Fault -> Stratify -> Transpose -> Output
    let mut cpu_doc = GraphDoc::default();
    cpu_doc.snarl = Snarl::new();
    let cm = cpu_doc.snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let cw = cpu_doc.snarl.insert_node(pos2(160.0, 0.0), TerrainNode::default_warp());
    let cf = cpu_doc.snarl.insert_node(pos2(320.0, 0.0), TerrainNode::default_fracture());
    let cfl = cpu_doc.snarl.insert_node(pos2(480.0, 0.0), TerrainNode::default_fault());
    let cs = cpu_doc.snarl.insert_node(pos2(640.0, 0.0), TerrainNode::default_stratify());
    let cd = cpu_doc.snarl.insert_node(pos2(640.0, 140.0), TerrainNode::default_perlin());
    let ct = cpu_doc.snarl.insert_node(pos2(800.0, 40.0), TerrainNode::default_transpose());
    let co = cpu_doc.snarl.insert_node(pos2(960.0, 40.0), TerrainNode::Output);
    cpu_doc.snarl.connect(OutPinId { node: cm, output: 0 }, InPinId { node: cw, input: 0 });
    cpu_doc.snarl.connect(OutPinId { node: cw, output: 0 }, InPinId { node: cf, input: 0 });
    cpu_doc.snarl.connect(OutPinId { node: cf, output: 0 }, InPinId { node: cfl, input: 0 });
    cpu_doc.snarl.connect(OutPinId { node: cfl, output: 0 }, InPinId { node: cs, input: 0 });
    cpu_doc.snarl.connect(OutPinId { node: cs, output: 0 }, InPinId { node: ct, input: 0 });
    cpu_doc.snarl.connect(OutPinId { node: cd, output: 0 }, InPinId { node: ct, input: 1 });
    cpu_doc.snarl.connect(OutPinId { node: ct, output: 0 }, InPinId { node: co, input: 0 });

    let cpu_h = orogenax::engine::cpu_fallback::cpu_evaluate_heightfield(&cpu_doc, 64)
        .expect("CPU fallback full chain");
    assert_finite_and_bounded(&cpu_h, -1.0, 2.0).unwrap();
    assert!(range(&cpu_h) > 0.10, "CPU fallback must produce meaningful relief");

    // Verify recursive Group macro evaluation on CPU fallback
    let mut sel = std::collections::HashSet::new();
    sel.insert(cf);
    sel.insert(cfl);
    let _gid = orogenax::graph::collapse_to_group(&mut cpu_doc.snarl, &sel, "RockWeather".to_string())
        .expect("collapse group");
    let cpu_group_h = orogenax::engine::cpu_fallback::cpu_evaluate_heightfield(&cpu_doc, 64)
        .expect("CPU fallback recursive Group macro");
    assert_finite_and_bounded(&cpu_group_h, -1.0, 2.0).unwrap();
    assert!(range(&cpu_group_h) > 0.10);
}

#[test]
fn test_river_water_surface_resolution_and_viewport_render() {
    use orogenax::viewport::camera::OrbitCamera;
    use orogenax::viewport::{EnvironmentPreset, ViewportRenderer, ViewportSettings};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut doc = GraphDoc::default();
    doc.snarl = Snarl::new();
    let mtn = doc.snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let rl = doc.snarl.insert_node(pos2(220.0, 0.0), TerrainNode::default_rivers_lakes());
    let out = doc.snarl.insert_node(pos2(440.0, 0.0), TerrainNode::Output);
    doc.snarl.connect(OutPinId { node: mtn, output: 0 }, InPinId { node: rl, input: 0 });
    doc.snarl.connect(OutPinId { node: rl, output: 0 }, InPinId { node: out, input: 0 });
    doc.inspected = Some((out, 0));
    doc.inspected_sheet = 0;

    let _ = engine.evaluate(&doc, 64);
    let (river_w, river_f) = engine.resolve_river_water_fields(&doc);
    assert!(river_w.is_some(), "Expected river water surface from RiversLakes");
    assert!(river_f.is_some(), "Expected river flow map from RiversLakes");

    let mut vp = ViewportRenderer::new(engine.device.clone(), engine.queue.clone());
    vp.resize_headless([256, 160]);
    let cam = OrbitCamera::default();
    let mut settings = ViewportSettings::default();
    settings.apply_env_preset(EnvironmentPreset::DesertSun);
    settings.elapsed_sec = 1.25;
    let dummy_s = engine.dummy_scalar_field(64);
    let dummy_c = engine.dummy_color_field(64);
    let h_field = engine.get_cached_output(rl, 0).unwrap();

    vp.render_full(
        &cam,
        &settings,
        h_field,
        None,
        None,
        None,
        None,
        river_w.as_ref(),
        river_f.as_ref(),
        &dummy_s,
        &dummy_c,
    );
    let (rw, rh, rgba) = vp.readback_rgba();
    assert_eq!((rw, rh), (256, 160));
    assert_eq!(rgba.len(), (rw * rh * 4) as usize);
    let variance: u32 = rgba.chunks_exact(4).take(4096).map(|p| p[0] as u32 + p[1] as u32 + p[2] as u32).sum();
    assert!(variance > 1000, "Viewport render must produce non-empty image");
}

#[test]
fn test_scatter_removed_and_bypassed_clears_viewport_instances() {
    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let mut doc = GraphDoc::default();
    doc.snarl = Snarl::new();
    let mtn = doc
        .snarl
        .insert_node(pos2(0.0, 0.0), TerrainNode::default_mountain());
    let asset = doc
        .snarl
        .insert_node(pos2(220.0, 0.0), TerrainNode::default_asset_scatter());
    let debris = doc
        .snarl
        .insert_node(pos2(220.0, 140.0), TerrainNode::default_debris_scatter());
    let out = doc
        .snarl
        .insert_node(pos2(440.0, 0.0), TerrainNode::Output);
    doc.snarl.connect(
        OutPinId { node: mtn, output: 0 },
        InPinId { node: asset, input: 0 },
    );
    doc.snarl.connect(
        OutPinId { node: mtn, output: 0 },
        InPinId { node: debris, input: 0 },
    );
    doc.snarl.connect(
        OutPinId { node: mtn, output: 0 },
        InPinId { node: out, input: 0 },
    );

    let _ = engine.evaluate(&doc, 64);
    assert!(
        !engine.all_scatter_instances().is_empty(),
        "Expected AssetScatter instances before bypass/removal"
    );
    assert!(
        !engine.all_scatter_points().is_empty(),
        "Expected DebrisScatter points before removal"
    );

    // Bypass AssetScatter -> viewport instances must clear immediately
    doc.node_flags_mut(0, asset).bypassed = true;
    let _ = engine.evaluate(&doc, 64);
    assert!(
        engine.all_scatter_instances().is_empty(),
        "Bypassed AssetScatter must not remain in scatter_instances"
    );
    assert!(
        !engine.all_scatter_points().is_empty(),
        "DebrisScatter should remain while active"
    );

    // Unbypass -> instances reappear
    doc.node_flags_mut(0, asset).bypassed = false;
    let _ = engine.evaluate(&doc, 64);
    assert!(
        !engine.all_scatter_instances().is_empty(),
        "Unbypassed AssetScatter should repopulate instances"
    );

    // Remove both scatter nodes -> both caches must clear
    doc.snarl.remove_node(asset);
    doc.snarl.remove_node(debris);
    let _ = engine.evaluate(&doc, 64);
    assert!(
        engine.all_scatter_instances().is_empty(),
        "Deleted AssetScatter must be pruned from scatter_instances"
    );
    assert!(
        engine.all_scatter_points().is_empty(),
        "Deleted DebrisScatter must be pruned from scatter_clouds"
    );
}

#[test]
fn test_gaea2_catalog_subgroups_and_unique_shortcodes() {
    use std::collections::HashSet;
    use std::hash::DefaultHasher;
    use std::hash::Hasher;
    use orogenax::graph::schema::TerrainNodeMeta;

    let cat = TerrainNode::catalog();
    assert!(
        cat.len() >= 118,
        "Expected at least 118 catalog nodes after Gaea 2 expansion, got {}",
        cat.len()
    );

    let mut names = HashSet::new();
    let mut codes = HashSet::new();
    for entry in cat {
        assert!(
            names.insert(entry.name),
            "Duplicate catalog node name: {}",
            entry.name
        );
        assert!(
            codes.insert(entry.shortcode),
            "Duplicate catalog shortcode '{}' on node {}",
            entry.shortcode,
            entry.name
        );
        assert!(
            !entry.description.trim().is_empty(),
            "Empty description on {}",
            entry.name
        );
        let node = (entry.make)();
        let mut h = DefaultHasher::new();
        node.hash_params(&mut h);
        let _ = h.finish();
        for p in node.param_schema() {
            assert!(
                node.get_param(p.key).is_some(),
                "Schema key '{}' missing from get_param on {}",
                p.key,
                entry.name
            );
        }
        let json = serde_json::to_string(&node).expect("serialize catalog node");
        let back: TerrainNode = serde_json::from_str(&json).expect("deserialize catalog node");
        assert_eq!(back.title(), node.title());
    }
}

#[test]
fn test_gaea2_all_new_nodes_gpu_evaluate() {
    use orogenax::core::hash::assert_finite_and_bounded;
    use orogenax::graph::node::{
        ApertureMode, CombineMode, CompareOp, DenoiseMode, EdgeMode, SatMapPreset, SeamlessMode,
        ShaperMode, SlopeBlurMode,
    };

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let res = 64u32;

    let mut snarl = Snarl::new();
    let perlin = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::default_perlin());
    let ridged = snarl.insert_node(pos2(0.0, 100.0), TerrainNode::default_ridged());
    let grad = snarl.insert_node(pos2(0.0, 200.0), TerrainNode::default_gradient());
    let c_const = snarl.insert_node(pos2(0.0, 300.0), TerrainNode::Constant { value: 0.42 });

    let crater_f = snarl.insert_node(pos2(200.0, 0.0), TerrainNode::default_crater_field());
    let outcrops = snarl.insert_node(pos2(200.0, 100.0), TerrainNode::default_outcrops());
    let stones = snarl.insert_node(pos2(200.0, 200.0), TerrainNode::default_stones());
    let fterr = snarl.insert_node(pos2(200.0, 300.0), TerrainNode::default_fractal_terraces());
    let sand = snarl.insert_node(pos2(200.0, 400.0), TerrainNode::default_sandstone());
    let shear = snarl.insert_node(pos2(200.0, 500.0), TerrainNode::default_shear());
    let swirl = snarl.insert_node(pos2(200.0, 600.0), TerrainNode::default_swirl());
    let swarp = snarl.insert_node(pos2(200.0, 700.0), TerrainNode::default_slope_warp());

    let sblur = snarl.insert_node(
        pos2(400.0, 0.0),
        TerrainNode::SlopeBlur {
            mode: SlopeBlurMode::Both,
            samples: 6,
            radius: 5.0,
            strength: 0.8,
            slope_scale: 1.4,
        },
    );
    let aperture = snarl.insert_node(
        pos2(400.0, 100.0),
        TerrainNode::Aperture {
            mode: ApertureMode::Open,
            radius: 2,
            strength: 1.0,
            iterations: 1,
        },
    );
    let denoise = snarl.insert_node(
        pos2(400.0, 200.0),
        TerrainNode::Denoise {
            mode: DenoiseMode::Bilateral,
            radius: 2,
            edge_preserve: 0.08,
            strength: 0.9,
            iterations: 2,
        },
    );
    let seamless = snarl.insert_node(
        pos2(400.0, 300.0),
        TerrainNode::Seamless {
            mode: SeamlessMode::OffsetCrossfade,
            margin: 0.25,
            noise_breakup: 0.2,
            seed: 9,
        },
    );
    let shaper = snarl.insert_node(
        pos2(400.0, 400.0),
        TerrainNode::Shaper {
            mode: ShaperMode::ConcavePeaks,
            strength: 0.85,
            exponent: 1.8,
            midpoint: 0.5,
        },
    );
    let layers = snarl.insert_node(
        pos2(400.0, 500.0),
        TerrainNode::Layers {
            mode1: CombineMode::Add,
            opacity1: 0.4,
            mode2: CombineMode::Max,
            opacity2: 0.5,
            mode3: CombineMode::SoftLight,
            opacity3: 0.3,
            smoothness: 0.15,
        },
    );
    let cmp_eq = snarl.insert_node(
        pos2(400.0, 600.0),
        TerrainNode::Compare {
            op: CompareOp::DiffAbs,
            tolerance: 0.02,
            gain: 2.0,
        },
    );
    let cmp_diff = snarl.insert_node(
        pos2(400.0, 700.0),
        TerrainNode::Compare {
            op: CompareOp::DiffAbs,
            tolerance: 0.02,
            gain: 2.0,
        },
    );

    let crumble = snarl.insert_node(pos2(600.0, 0.0), TerrainNode::default_crumble());
    let alluvium = snarl.insert_node(pos2(600.0, 100.0), TerrainNode::default_alluvium());
    let anasto = snarl.insert_node(pos2(600.0, 200.0), TerrainNode::default_anastomosis());
    let dusting = snarl.insert_node(pos2(600.0, 300.0), TerrainNode::default_dusting());

    let texbase = snarl.insert_node(pos2(800.0, 0.0), TerrainNode::default_texture_base());
    let flowmap = snarl.insert_node(pos2(800.0, 100.0), TerrainNode::default_flow_map());
    let sunlight = snarl.insert_node(pos2(800.0, 200.0), TerrainNode::default_sunlight());
    let peaks = snarl.insert_node(pos2(800.0, 300.0), TerrainNode::default_peaks());
    let edge = snarl.insert_node(
        pos2(800.0, 400.0),
        TerrainNode::Edge {
            threshold: 0.5,
            width: 3.0,
            mode: EdgeMode::Both,
            feather: 0.4,
        },
    );

    let satmap = snarl.insert_node(
        pos2(1000.0, 0.0),
        TerrainNode::SatMap {
            preset: SatMapPreset::Canyon,
            range_min: 0.0,
            range_max: 1.0,
            bias: 0.5,
            jitter: 0.05,
            reverse: false,
            seed: 42,
        },
    );
    let hsl = snarl.insert_node(
        pos2(1000.0, 100.0),
        TerrainNode::HSL {
            hue_deg: 25.0,
            saturation: 1.2,
            lightness: 0.05,
            contrast: 1.1,
            gamma: 1.0,
            tint: [1.0, 0.9, 0.8],
            tint_strength: 0.1,
        },
    );
    let cpack = snarl.insert_node(pos2(1000.0, 200.0), TerrainNode::default_channel_packer());
    let rgbsplit = snarl.insert_node(pos2(1000.0, 300.0), TerrainNode::RGBSplit { normalize: false });
    let weather = snarl.insert_node(pos2(1000.0, 400.0), TerrainNode::default_weathering());
    let out = snarl.insert_node(pos2(1200.0, 0.0), TerrainNode::Output);

    let c = |snarl: &mut Snarl<TerrainNode>, from: egui_snarl::NodeId, fo: usize, to: egui_snarl::NodeId, ti: usize| {
        snarl.connect(OutPinId { node: from, output: fo }, InPinId { node: to, input: ti });
    };

    c(&mut snarl, perlin, 0, crater_f, 0);
    c(&mut snarl, perlin, 0, outcrops, 0);
    c(&mut snarl, perlin, 0, stones, 0);
    c(&mut snarl, perlin, 0, fterr, 0);
    c(&mut snarl, perlin, 0, sand, 0);
    c(&mut snarl, perlin, 0, shear, 0);
    c(&mut snarl, perlin, 0, swirl, 0);
    c(&mut snarl, perlin, 0, swarp, 0);
    c(&mut snarl, ridged, 0, swarp, 1);

    c(&mut snarl, perlin, 0, sblur, 0);
    c(&mut snarl, perlin, 0, aperture, 0);
    c(&mut snarl, perlin, 0, denoise, 0);
    c(&mut snarl, perlin, 0, seamless, 0);
    c(&mut snarl, perlin, 0, shaper, 0);
    c(&mut snarl, perlin, 0, layers, 0);
    c(&mut snarl, ridged, 0, layers, 1);
    c(&mut snarl, grad, 0, layers, 3);
    c(&mut snarl, c_const, 0, layers, 5);
    c(&mut snarl, perlin, 0, cmp_eq, 0);
    c(&mut snarl, perlin, 0, cmp_eq, 1);
    c(&mut snarl, perlin, 0, cmp_diff, 0);
    c(&mut snarl, c_const, 0, cmp_diff, 1);

    c(&mut snarl, ridged, 0, crumble, 0);
    c(&mut snarl, perlin, 0, alluvium, 0);
    c(&mut snarl, perlin, 0, anasto, 0);
    c(&mut snarl, perlin, 0, dusting, 0);

    c(&mut snarl, perlin, 0, texbase, 0);
    c(&mut snarl, perlin, 0, flowmap, 0);
    c(&mut snarl, perlin, 0, sunlight, 0);
    c(&mut snarl, ridged, 0, peaks, 0);
    c(&mut snarl, grad, 0, edge, 0);

    c(&mut snarl, texbase, 0, satmap, 0);
    c(&mut snarl, satmap, 0, hsl, 0);
    c(&mut snarl, grad, 0, cpack, 0);
    c(&mut snarl, perlin, 0, cpack, 1);
    c(&mut snarl, ridged, 0, cpack, 2);
    c(&mut snarl, c_const, 0, cpack, 3);
    c(&mut snarl, cpack, 0, rgbsplit, 0);
    c(&mut snarl, hsl, 0, weather, 0);
    c(&mut snarl, perlin, 0, weather, 1);
    c(&mut snarl, flowmap, 0, weather, 2);

    c(&mut snarl, outcrops, 0, out, 0);
    c(&mut snarl, weather, 0, out, 1);

    let doc = make_single_sheet_doc(snarl);
    engine.evaluate(&doc, res);

    // 1. Constant == 0.42
    let cv = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(c_const, 0).unwrap());
    assert!(cv.iter().all(|&v| (v - 0.42).abs() < 1e-4), "Constant mismatch");

    // 2. Compare identical == 0, Compare different > 0
    let ceq = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(cmp_eq, 0).unwrap());
    let cdf = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(cmp_diff, 0).unwrap());
    assert!(ceq.iter().all(|&v| v.abs() < 1e-5), "Compare(DiffAbs) on same input must be 0");
    assert!(cdf.iter().copied().fold(0.0_f32, f32::max) > 0.05, "Compare(DiffAbs) on different inputs must be > 0");

    // 3. RGBSplit recovers ChannelPacker channels accurately
    let src_g = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(grad, 0).unwrap());
    let sr = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rgbsplit, 0).unwrap());
    let sa = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(rgbsplit, 3).unwrap());
    let max_r_err = src_g
        .iter()
        .zip(sr.iter())
        .map(|(a, b)| (a.clamp(0.0, 1.0) - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_r_err < 0.02, "RGBSplit R channel error too large: {max_r_err}");
    assert!(sa.iter().all(|&v| (v - 0.42).abs() < 0.02), "RGBSplit A channel mismatch");

    // 4. Scalar outputs finite & valid range
    for (name, nid, pin, lo, hi) in [
        ("CraterField.H", crater_f, 0, -1.0, 2.5),
        ("CraterField.M", crater_f, 1, 0.0, 1.01),
        ("Outcrops.H", outcrops, 0, -1.0, 2.5),
        ("Outcrops.M", outcrops, 1, 0.0, 1.01),
        ("Stones.H", stones, 0, -1.0, 2.5),
        ("Stones.M", stones, 1, 0.0, 1.01),
        ("FractalTerraces.H", fterr, 0, -1.0, 2.5),
        ("FractalTerraces.M", fterr, 1, 0.0, 1.01),
        ("Sandstone.H", sand, 0, -1.0, 2.5),
        ("Sandstone.M", sand, 1, 0.0, 1.01),
        ("Shear.H", shear, 0, -1.0, 2.5),
        ("Swirl.H", swirl, 0, -1.0, 2.5),
        ("SlopeWarp.H", swarp, 0, -1.0, 2.5),
        ("SlopeBlur.H", sblur, 0, -1.0, 2.5),
        ("Aperture.H", aperture, 0, -1.0, 2.5),
        ("Denoise.H", denoise, 0, -1.0, 2.5),
        ("Seamless.H", seamless, 0, -1.0, 2.5),
        ("Shaper.H", shaper, 0, -1.0, 2.5),
        ("Layers.H", layers, 0, -1.0, 3.0),
        ("Crumble.H", crumble, 0, -1.0, 2.5),
        ("Crumble.D", crumble, 1, 0.0, 1.01),
        ("Alluvium.H", alluvium, 0, -1.0, 2.5),
        ("Alluvium.M", alluvium, 1, 0.0, 1.01),
        ("Anastomosis.H", anasto, 0, -1.0, 2.5),
        ("Anastomosis.M", anasto, 1, 0.0, 1.01),
        ("Dusting.H", dusting, 0, -1.0, 2.5),
        ("Dusting.M", dusting, 1, 0.0, 1.01),
        ("TextureBase", texbase, 0, 0.0, 1.01),
        ("FlowMap.Flow", flowmap, 0, 0.0, 1.01),
        ("FlowMap.Primary", flowmap, 1, 0.0, 1.01),
        ("Sunlight.Lit", sunlight, 0, 0.0, 1.01),
        ("Sunlight.Shadow", sunlight, 1, 0.0, 1.01),
        ("Peaks", peaks, 0, 0.0, 1.01),
        ("Edge", edge, 0, 0.0, 1.01),
    ] {
        let f = engine
            .get_cached_output(nid, pin)
            .unwrap_or_else(|| panic!("Missing cached output for {name}"));
        let vals = read_scalar_field(&engine.device, &engine.queue, f);
        assert_finite_and_bounded(&vals, lo, hi)
            .unwrap_or_else(|e| panic!("{name} failed bounds: {e}"));
    }

    // 5. Color outputs non-empty & non-black
    for (name, nid) in [("SatMap", satmap), ("HSL", hsl), ("Weathering", weather)] {
        let f = engine
            .get_cached_output(nid, 0)
            .unwrap_or_else(|| panic!("Missing color output for {name}"));
        let rgba = read_color_field(&engine.device, &engine.queue, f);
        assert_eq!(rgba.len(), (res * res * 4) as usize);
        let sum_rgb: u64 = rgba.chunks_exact(4).map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64).sum();
        assert!(sum_rgb > 10_000, "{name} color output unexpectedly dark: sum_rgb={sum_rgb}");
    }
}

#[test]
fn test_transform_clamp_edges_toggle_gpu() {
    use orogenax::graph::node::ResampleFilter;

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let res = 64u32;

    for (clamp_edges, expected_left) in [(false, 0.0_f32), (true, 0.8_f32)] {
        let mut snarl = Snarl::new();
        let src = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::Constant { value: 0.8 });
        let xform = snarl.insert_node(
            pos2(200.0, 0.0),
            TerrainNode::Transform {
                scale: 1.0,
                rotation_deg: 0.0,
                offset: [0.35, 0.0],
                tile_mode: false,
                clamp_edges,
                flip_x: false,
                flip_y: false,
                crop_min: [0.0, 0.0],
                crop_max: [1.0, 1.0],
                filter: ResampleFilter::Bilinear,
            },
        );
        let out = snarl.insert_node(pos2(400.0, 0.0), TerrainNode::Output);
        snarl.connect(OutPinId { node: src, output: 0 }, InPinId { node: xform, input: 0 });
        snarl.connect(OutPinId { node: xform, output: 0 }, InPinId { node: out, input: 0 });

        let doc = make_single_sheet_doc(snarl);
        engine.clear_cache();
        engine.evaluate(&doc, res);
        let h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(xform, 0).unwrap());
        let left_val = h[32 * res as usize + 2];
        let right_val = h[32 * res as usize + 50];
        assert!(
            (left_val - expected_left).abs() < 1e-3,
            "clamp_edges={clamp_edges}: expected left={expected_left}, got {left_val}"
        );
        assert!(
            (right_val - 0.8).abs() < 1e-3,
            "clamp_edges={clamp_edges}: expected right=0.8, got {right_val}"
        );
    }
}

#[test]
fn test_multicombine_8_inputs_modes_and_mask_gpu() {
    use orogenax::graph::node::{CombineMode, GradientKind};

    let mut engine = GpuEngine::new_headless().expect("Headless wgpu adapter required");
    let res = 64u32;

    for (mode, use_mask, expected_right) in [
        (CombineMode::Average, false, 0.5_f32),
        (CombineMode::Max, false, 0.8_f32),
        (CombineMode::Min, false, 0.2_f32),
        (CombineMode::Max, true, 0.8_f32),
    ] {
        let mut snarl = Snarl::new();
        let c0 = snarl.insert_node(pos2(0.0, 0.0), TerrainNode::Constant { value: 0.2 });
        let c1 = snarl.insert_node(pos2(0.0, 80.0), TerrainNode::Constant { value: 0.4 });
        let c2 = snarl.insert_node(pos2(0.0, 160.0), TerrainNode::Constant { value: 0.6 });
        let c3 = snarl.insert_node(pos2(0.0, 240.0), TerrainNode::Constant { value: 0.8 });
        let mc = snarl.insert_node(
            pos2(240.0, 100.0),
            TerrainNode::MultiCombine {
                mode,
                ratio: 1.0,
                smoothness: 0.15,
                equal_weight: true,
            },
        );
        let out = snarl.insert_node(pos2(480.0, 100.0), TerrainNode::Output);
        snarl.connect(OutPinId { node: c0, output: 0 }, InPinId { node: mc, input: 0 });
        snarl.connect(OutPinId { node: c1, output: 0 }, InPinId { node: mc, input: 1 });
        snarl.connect(OutPinId { node: c2, output: 0 }, InPinId { node: mc, input: 2 });
        snarl.connect(OutPinId { node: c3, output: 0 }, InPinId { node: mc, input: 3 });
        if use_mask {
            let g = snarl.insert_node(
                pos2(0.0, 340.0),
                TerrainNode::Gradient {
                    kind: GradientKind::Linear,
                    angle: 0.0,
                    falloff: 1.0,
                    invert: false,
                },
            );
            snarl.connect(OutPinId { node: g, output: 0 }, InPinId { node: mc, input: 8 });
        }
        snarl.connect(OutPinId { node: mc, output: 0 }, InPinId { node: out, input: 0 });

        let doc = make_single_sheet_doc(snarl);
        engine.clear_cache();
        engine.evaluate(&doc, res);
        let h = read_scalar_field(&engine.device, &engine.queue, engine.get_cached_output(mc, 0).unwrap());
        let left_v = h[32 * res as usize];
        let right_v = h[32 * res as usize + (res as usize - 1)];
        assert!(
            (right_v - expected_right).abs() < 0.01,
            "mode={mode:?} mask={use_mask}: expected right={expected_right}, got {right_v}"
        );
        if use_mask {
            assert!(
                (left_v - 0.2).abs() < 0.01,
                "masked left edge should stay In0 (0.2), got {left_v}"
            );
        }
    }
}





