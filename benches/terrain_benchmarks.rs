use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use orogenax::core::WorldBounds;
use orogenax::engine::cpu_fallback::cpu_perlin_fbm;
use orogenax::engine::hydrology::solve_hydrology;
use orogenax::engine::scatter::{generate_asset_scatter, AssetScatterParams};
use orogenax::engine::GpuEngine;
use orogenax::export::mesh_export::{
    build_adaptive_terrain_mesh, MeshExportMode, MeshExportOptions,
};
use orogenax::graph::node::{FlowRoutingMode, ScatterAlgorithm, TerrainNode};
use orogenax::graph::GraphDoc;

fn bench_noise_and_erosion(c: &mut Criterion) {
    let mut group = c.benchmark_group("noise_and_erosion");
    group.sample_size(10);

    for &res in &[256u32, 1024u32] {
        group.bench_with_input(BenchmarkId::new("cpu_perlin_fbm", res), &res, |b, &r| {
            b.iter(|| {
                black_box(cpu_perlin_fbm(
                    r,
                    4.0,
                    5,
                    0.5,
                    2.0,
                    42,
                    [0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.0],
                ))
            });
        });
    }

    if let Ok(mut engine) = GpuEngine::new_headless() {
        let doc = GraphDoc::default();
        group.bench_function("gpu_graph_eval_1024", |b| {
            b.iter(|| {
                black_box(engine.evaluate(&doc, 1024));
            });
        });

        let mut erosion_doc = GraphDoc::default();
        erosion_doc.snarl = egui_snarl::Snarl::new();
        let n_id = erosion_doc
            .snarl
            .insert_node(eframe::egui::pos2(0.0, 0.0), TerrainNode::default_perlin());
        let e_id = erosion_doc
            .snarl
            .insert_node(eframe::egui::pos2(220.0, 0.0), TerrainNode::default_hydraulic());
        let o_id = erosion_doc
            .snarl
            .insert_node(eframe::egui::pos2(440.0, 0.0), TerrainNode::Output);
        erosion_doc.snarl.connect(
            egui_snarl::OutPinId { node: n_id, output: 0 },
            egui_snarl::InPinId { node: e_id, input: 0 },
        );
        erosion_doc.snarl.connect(
            egui_snarl::OutPinId { node: e_id, output: 0 },
            egui_snarl::InPinId { node: o_id, input: 0 },
        );
        group.bench_function("gpu_hydraulic_erosion_512", |b| {
            b.iter(|| {
                erosion_doc.world_seed = erosion_doc.world_seed.wrapping_add(1);
                black_box(engine.evaluate(&erosion_doc, 512));
            });
        });
    }

    group.finish();
}

fn bench_hydrology_scatter_meshing(c: &mut Criterion) {
    let mut group = c.benchmark_group("hydrology_scatter_meshing");
    group.sample_size(10);

    let h_256 = cpu_perlin_fbm(256, 4.0, 4, 0.5, 2.0, 77, [0.0, 0.0], [0.0, 0.0, 1.0, 1.0]);
    let h_1024 = cpu_perlin_fbm(1024, 4.0, 4, 0.5, 2.0, 77, [0.0, 0.0], [0.0, 0.0, 1.0, 1.0]);

    group.bench_function("hydrology_dinfinity_256", |b| {
        b.iter(|| {
            black_box(solve_hydrology(
                &h_256,
                256,
                0.38,
                0.10,
                2,
                0.004,
                0.35,
                FlowRoutingMode::DInfinity,
                true,
            ))
        });
    });

    let bounds = WorldBounds::default();
    let scatter_params = AssetScatterParams {
        asset_id: "pine".to_string(),
        algorithm: ScatterAlgorithm::PoissonDisk,
        min_spacing_m: 32.0,
        density: 0.8,
        min_elevation: 0.1,
        max_elevation: 0.9,
        min_slope_deg: 0.0,
        max_slope_deg: 55.0,
        normal_align: 0.5,
        scale_min: 0.8,
        scale_max: 1.4,
        ground_sink_m: 0.15,
        biome_id: 1,
        seed: 42,
    };
    group.bench_function("bridson_poisson_scatter_256", |b| {
        b.iter(|| {
            black_box(generate_asset_scatter(
                &h_256,
                None,
                None,
                None,
                256,
                &bounds,
                &scatter_params,
            ))
        });
    });

    let mesh_opts = MeshExportOptions {
        mode: MeshExportMode::AdaptiveQuadtree,
        max_grid_res: 256,
        error_threshold: 0.35,
        skirt_depth_m: 8.0,
        bake_vertex_colors: true,
        export_lods: false,
        export_collision: false,
    };
    group.bench_function("adaptive_quadtree_mesh_1024", |b| {
        b.iter(|| {
            black_box(build_adaptive_terrain_mesh(
                &h_1024,
                1024,
                1024,
                &mesh_opts,
                2048.0,
                420.0,
            ))
        });
    });

    group.finish();
}

criterion_group!(benches, bench_noise_and_erosion, bench_hydrology_scatter_meshing);
criterion_main!(benches);

