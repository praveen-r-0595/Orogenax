use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use eframe::egui;
use egui_snarl::NodeId;
use rayon::prelude::*;

use crate::engine::buffers::{read_color_field, read_scalar_field, FieldFormat, GpuField};
use crate::engine::scatter::ScatterInstance;
use crate::engine::{EvalProfile, EvalProgress, EvalResult, GpuEngine};
use crate::graph::GraphDoc;

pub struct ComputeJobResult {
    pub generation: u64,
    pub profile: EvalProfile,
    pub eval: EvalResult,
    pub insp_h: Option<GpuField>,
    pub insp_c: Option<GpuField>,
    pub insp_m: Option<GpuField>,
    pub compare_h: Option<GpuField>,
    pub hole_h: Option<GpuField>,
    pub river_water_h: Option<GpuField>,
    pub river_flow: Option<GpuField>,
    pub scatter_preview: Vec<ScatterInstance>,
    pub source_label: String,
    pub raycast_heights: Vec<f32>,
    pub raycast_res: u32,
    pub preview_rgba: Vec<u8>,
    pub preview_dim: u32,
    pub preview_min: f32,
    pub preview_max: f32,
    pub preview_min_m: f32,
    pub preview_max_m: f32,
    pub preview_mem_bytes: u64,
    pub slope_hist: [f32; 16],
    pub elev_hist: [f32; 64],
    pub node_cook_ms: HashMap<(usize, NodeId), f32>,
    pub node_thumbs: HashMap<(usize, NodeId), Vec<u8>>,
    pub non_finite_nodes: HashSet<(usize, NodeId)>,
    pub cache_bytes: u64,
}

struct ComputeJob {
    generation: u64,
    doc: GraphDoc,
    profile: EvalProfile,
    resolution_override: Option<u32>,
    debounce_ms: u64,
    cancel: Arc<AtomicBool>,
    repaint_ctx: Option<egui::Context>,
}

pub struct AsyncComputeScheduler {
    engine: Arc<Mutex<GpuEngine>>,
    latest_gen: Arc<AtomicU64>,
    completed_gen: Arc<AtomicU64>,
    active_cancel: Arc<Mutex<Arc<AtomicBool>>>,
    job_tx: mpsc::Sender<ComputeJob>,
    progress_rx: mpsc::Receiver<EvalProgress>,
    result_rx: mpsc::Receiver<ComputeJobResult>,
    busy: Arc<AtomicBool>,
}

impl AsyncComputeScheduler {
    pub fn new(engine: Arc<Mutex<GpuEngine>>) -> Self {
        let latest_gen = Arc::new(AtomicU64::new(0));
        let completed_gen = Arc::new(AtomicU64::new(0));
        let active_cancel = Arc::new(Mutex::new(Arc::new(AtomicBool::new(false))));
        let busy = Arc::new(AtomicBool::new(false));
        let (job_tx, job_rx) = mpsc::channel::<ComputeJob>();
        let (progress_tx, progress_rx) = mpsc::channel::<EvalProgress>();
        let (result_tx, result_rx) = mpsc::channel::<ComputeJobResult>();

        let worker_engine = engine.clone();
        let worker_latest = latest_gen.clone();
        let worker_completed = completed_gen.clone();
        let worker_busy = busy.clone();

        thread::Builder::new()
            .name("orogenax-compute".to_string())
            .spawn(move || {
                let mut thumb_cache: HashMap<(usize, NodeId), (u64, u32, Vec<u8>)> =
                    HashMap::new();
                while let Ok(mut job) = job_rx.recv() {
                    while let Ok(newer) = job_rx.try_recv() {
                        job = newer;
                    }

                    // Debounce before acquiring GPU lock so rapid drags coalesce cleanly.
                    if job.debounce_ms > 0 {
                        let mut waited = 0u64;
                        while waited < job.debounce_ms {
                            if job.cancel.load(Ordering::Relaxed)
                                || worker_latest.load(Ordering::Acquire) != job.generation
                            {
                                break;
                            }
                            let step = (job.debounce_ms - waited).min(4);
                            thread::sleep(Duration::from_millis(step));
                            waited += step;
                        }
                        while let Ok(newer) = job_rx.try_recv() {
                            job = newer;
                        }
                    }

                    if job.cancel.load(Ordering::Relaxed)
                        || worker_latest.load(Ordering::Acquire) != job.generation
                    {
                        if job.cancel.load(Ordering::Relaxed) {
                            worker_completed.fetch_max(job.generation, Ordering::Release);
                        }
                        continue;
                    }

                    worker_busy.store(true, Ordering::Release);
                    let _ = progress_tx.send(EvalProgress {
                        generation: job.generation,
                        current_node: "Preparing…".to_string(),
                        completed_nodes: 0,
                        total_nodes: 1,
                        percent: -1.0,
                        elapsed_ms: 0.0,
                        profile: job.profile,
                        cancelled: false,
                    });
                    if let Some(ctx) = &job.repaint_ctx {
                        ctx.request_repaint();
                    }
                    let resolution = job.resolution_override.unwrap_or_else(|| match job.profile {
                        EvalProfile::Preview => job.doc.preview_res,
                        EvalProfile::Bake => job.doc.build_res,
                    });

                    let eval_out = {
                        let mut eng = worker_engine.lock().expect("GpuEngine mutex poisoned");
                        let ptx = progress_tx.clone();
                        let rctx = job.repaint_ctx.clone();
                        let eval_opt = eng.evaluate_cancellable(
                            &job.doc,
                            resolution,
                            job.generation,
                            job.profile,
                            &job.cancel,
                            &mut |prog| {
                                let _ = ptx.send(prog);
                                if let Some(ctx) = &rctx {
                                    ctx.request_repaint();
                                }
                            },
                        );
                        eval_opt.map(|eval| {
                            let _ = ptx.send(EvalProgress {
                                generation: job.generation,
                                current_node: "Updating preview".to_string(),
                                completed_nodes: 1,
                                total_nodes: 1,
                                percent: 0.96,
                                elapsed_ms: eval.eval_ms,
                                profile: job.profile,
                                cancelled: false,
                            });
                            if let Some(ctx) = &rctx {
                                ctx.request_repaint();
                            }
                            build_job_result(
                                &eng,
                                &job.doc,
                                job.generation,
                                job.profile,
                                eval,
                                &mut thumb_cache,
                            )
                        })
                    };

                    worker_busy.store(false, Ordering::Release);
                    worker_completed.fetch_max(job.generation, Ordering::Release);

                    if let Some(res) = eval_out {
                        if !job.cancel.load(Ordering::Relaxed) {
                            let _ = result_tx.send(res);
                            if let Some(ctx) = &job.repaint_ctx {
                                ctx.request_repaint();
                            }
                        }
                    } else if let Some(ctx) = &job.repaint_ctx {
                        ctx.request_repaint();
                    }
                }
            })
            .expect("Failed to spawn async compute worker");

        Self {
            engine,
            latest_gen,
            completed_gen,
            active_cancel,
            job_tx,
            progress_rx,
            result_rx,
            busy,
        }
    }

    pub fn engine_arc(&self) -> &Arc<Mutex<GpuEngine>> {
        &self.engine
    }

    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
            || self.latest_gen.load(Ordering::Acquire) > self.completed_gen.load(Ordering::Acquire)
    }

    pub fn cancel_active(&self) {
        if let Ok(guard) = self.active_cancel.lock() {
            guard.store(true, Ordering::Release);
        }
        let latest = self.latest_gen.load(Ordering::Acquire);
        self.completed_gen.fetch_max(latest, Ordering::Release);
    }

    pub fn submit(
        &self,
        doc: GraphDoc,
        profile: EvalProfile,
        debounce_ms: u64,
        repaint_ctx: Option<egui::Context>,
    ) -> u64 {
        self.submit_internal(doc, None, profile, debounce_ms, repaint_ctx)
    }

    pub fn submit_at_res(
        &self,
        doc: GraphDoc,
        resolution: u32,
        profile: EvalProfile,
        debounce_ms: u64,
        repaint_ctx: Option<egui::Context>,
    ) -> u64 {
        self.submit_internal(doc, Some(resolution), profile, debounce_ms, repaint_ctx)
    }

    fn submit_internal(
        &self,
        doc: GraphDoc,
        resolution_override: Option<u32>,
        profile: EvalProfile,
        debounce_ms: u64,
        repaint_ctx: Option<egui::Context>,
    ) -> u64 {
        let gen_id = self.latest_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let cancel = Arc::new(AtomicBool::new(false));
        if let Ok(mut guard) = self.active_cancel.lock() {
            guard.store(true, Ordering::Release);
            *guard = cancel.clone();
        }
        let _ = self.job_tx.send(ComputeJob {
            generation: gen_id,
            doc,
            profile,
            resolution_override,
            debounce_ms,
            cancel,
            repaint_ctx,
        });
        gen_id
    }

    pub fn poll_progress(&self) -> Option<EvalProgress> {
        let mut latest = None;
        while let Ok(p) = self.progress_rx.try_recv() {
            latest = Some(p);
        }
        latest
    }

    pub fn poll_result(&self) -> Option<ComputeJobResult> {
        let mut latest = None;
        while let Ok(r) = self.result_rx.try_recv() {
            latest = Some(r);
        }
        latest
    }

    pub fn evaluate_sync(&self, doc: &GraphDoc, resolution: u32) -> ComputeJobResult {
        self.cancel_active();
        let gen_id = self.latest_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let mut eng = self.engine.lock().expect("GpuEngine mutex poisoned");
        let eval = eng.evaluate(doc, resolution);
        self.completed_gen.fetch_max(gen_id, Ordering::Release);
        let mut empty_thumbs = HashMap::new();
        build_job_result(&eng, doc, gen_id, EvalProfile::Preview, eval, &mut empty_thumbs)
    }
}

fn build_job_result(
    eng: &GpuEngine,
    doc: &GraphDoc,
    generation: u64,
    profile: EvalProfile,
    eval: EvalResult,
    thumb_cache: &mut HashMap<(usize, NodeId), (u64, u32, Vec<u8>)>,
) -> ComputeJobResult {
    let (insp_h, insp_c, insp_m, source_label) = eng.resolve_inspected_fields(doc);
    let compare_h = eng.resolve_compare_height(doc);
    let hole_h = eng.get_output_hole_mask(doc);
    let (river_water_h, river_flow) = eng.resolve_river_water_fields(doc);
    let mut scatter_preview = eng.all_scatter_instances();
    scatter_preview.truncate(1500);
    let node_cook_ms = eng.node_cook_ms().clone();
    let cache_bytes = eng.cache_bytes();

    let insp_h_vals: Option<Vec<f32>> = insp_h
        .as_ref()
        .map(|h_field| read_scalar_field(&eng.device, &eng.queue, h_field));

    let (raycast_heights, raycast_res) = if let (Some(h_field), Some(vals)) =
        (insp_h.as_ref(), insp_h_vals.as_ref())
    {
        let w = h_field.width as usize;
        let ray_n = 128usize;
        let mut down = vec![0.0f32; ray_n * ray_n];
        down.par_chunks_mut(ray_n).enumerate().for_each(|(y, row)| {
            let sy = (y * w / ray_n).min(w - 1);
            for (x, cell) in row.iter_mut().enumerate() {
                let sx = (x * w / ray_n).min(w - 1);
                *cell = vals[sy * w + sx];
            }
        });
        (down, ray_n as u32)
    } else {
        (Vec::new(), 0)
    };

    let preview_field = insp_m.as_ref().or(insp_c.as_ref()).or(insp_h.as_ref());
    let preview_mem_bytes = preview_field.map(|f| f.byte_len()).unwrap_or(0);
    let thumb_n = 128usize;
    let mut preview_rgba = vec![0u8; thumb_n * thumb_n * 4];
    let (mut preview_min, mut preview_max) = (0.0f32, 1.0f32);

    let mut slope_hist = [0.0f32; 16];
    if raycast_res >= 3 && raycast_heights.len() >= (raycast_res as usize) * (raycast_res as usize) {
        let rr = raycast_res as usize;
        let elev_m = doc.world_bounds.elevation_range_m();
        let cell_m = doc.world_bounds.cell_size_m(raycast_res, raycast_res);
        let dx_m = (cell_m.x * 2.0).max(1e-3);
        let dy_m = (cell_m.y * 2.0).max(1e-3);
        let mut counts = [0u32; 16];
        let mut total = 0u32;
        for y in 1..rr - 1 {
            for x in 1..rr - 1 {
                let dhdx = (raycast_heights[y * rr + x + 1] - raycast_heights[y * rr + x - 1]) * elev_m / dx_m;
                let dhdy = (raycast_heights[(y + 1) * rr + x] - raycast_heights[(y - 1) * rr + x]) * elev_m / dy_m;
                let slope_deg = (dhdx * dhdx + dhdy * dhdy).sqrt().atan().to_degrees().clamp(0.0, 89.9);
                let bin = ((slope_deg / 90.0) * 16.0) as usize;
                counts[bin.min(15)] += 1;
                total += 1;
            }
        }
        let max_bin = counts.iter().copied().max().unwrap_or(1).max(1) as f32;
        if total > 0 {
            for i in 0..16 {
                slope_hist[i] = counts[i] as f32 / max_bin;
            }
        }
    }

    let mut elev_hist = [0.0f32; 64];
    if !raycast_heights.is_empty() {
        let mut counts = [0u32; 64];
        for &v in &raycast_heights {
            if v.is_finite() {
                let bin = (v.clamp(0.0, 0.9999) * 64.0) as usize;
                counts[bin.min(63)] += 1;
            }
        }
        let peak = counts[1..63]
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(counts[0] / 2)
            .max(counts[63] / 2)
            .max(1) as f32;
        for i in 0..64 {
            elev_hist[i] = (counts[i] as f32 / peak).min(1.0);
        }
    }

    if let Some(field) = preview_field {
        let w = field.width as usize;
        match field.format {
            FieldFormat::ScalarF32 => {
                let owned_vals;
                let vals: &[f32] = if let (Some(hf), Some(hv)) = (insp_h.as_ref(), insp_h_vals.as_ref()) {
                    if Arc::ptr_eq(&field.buffer, &hf.buffer) {
                        hv.as_slice()
                    } else {
                        owned_vals = read_scalar_field(&eng.device, &eng.queue, field);
                        owned_vals.as_slice()
                    }
                } else {
                    owned_vals = read_scalar_field(&eng.device, &eng.queue, field);
                    owned_vals.as_slice()
                };
                let (min_v, max_v) = vals
                    .par_iter()
                    .copied()
                    .fold(
                        || (f32::INFINITY, f32::NEG_INFINITY),
                        |(mn, mx), v| {
                            if v.is_finite() {
                                (mn.min(v), mx.max(v))
                            } else {
                                (mn, mx)
                            }
                        },
                    )
                    .reduce(
                        || (f32::INFINITY, f32::NEG_INFINITY),
                        |(mn0, mx0), (mn1, mx1)| (mn0.min(mn1), mx0.max(mx1)),
                    );
                if min_v.is_finite() && max_v.is_finite() {
                    preview_min = min_v;
                    preview_max = max_v;
                }
                let span = (preview_max - preview_min).max(1e-6);
                preview_rgba
                    .par_chunks_mut(thumb_n * 4)
                    .enumerate()
                    .for_each(|(y, row)| {
                        let sy = (y * w / thumb_n).min(w - 1);
                        for x in 0..thumb_n {
                            let sx = (x * w / thumb_n).min(w - 1);
                            let v = vals[sy * w + sx];
                            let t = ((v - preview_min) / span).clamp(0.0, 1.0);
                            let g = (t * 255.0) as u8;
                            let p = x * 4;
                            row[p] = g;
                            row[p + 1] = g;
                            row[p + 2] = g;
                            row[p + 3] = 255;
                        }
                    });
            }
            FieldFormat::RgbaU8Packed => {
                let rgba = read_color_field(&eng.device, &eng.queue, field);
                preview_rgba
                    .par_chunks_mut(thumb_n * 4)
                    .enumerate()
                    .for_each(|(y, row)| {
                        let sy = (y * w / thumb_n).min(w - 1);
                        for x in 0..thumb_n {
                            let sx = (x * w / thumb_n).min(w - 1);
                            let src_p = (sy * w + sx) * 4;
                            let dst_p = x * 4;
                            row[dst_p] = rgba[src_p];
                            row[dst_p + 1] = rgba[src_p + 1];
                            row[dst_p + 2] = rgba[src_p + 2];
                            row[dst_p + 3] = 255;
                        }
                    });
            }
        }
    }

    let mut node_thumbs: HashMap<(usize, NodeId), Vec<u8>> = HashMap::new();
    let mut non_finite_nodes: HashSet<(usize, NodeId)> = HashSet::new();
    if doc.preview_res > 1024 {
        if let (Some((insp_nid, _)), Some(vals)) = (doc.inspected, insp_h_vals.as_ref()) {
            if vals.iter().any(|v| !v.is_finite()) {
                non_finite_nodes.insert((doc.inspected_sheet, insp_nid));
            }
        }
    }
    let sheet = doc.active_sheet;
    if doc.preview_res <= 1024 {
        if let Some(snarl) = doc.snarl_at(sheet) {
        let thumb_side = 32usize;
        for (nid, _) in snarl.node_ids().take(24) {
            let Some(field) = eng.get_cached_output_in_sheet(sheet, nid, 0) else {
                continue;
            };
            let w = field.width as usize;
            if w == 0 {
                continue;
            }
            if let Some((out_hash, out_res)) = eng.get_cached_output_hash_in_sheet(sheet, nid, 0) {
                if let Some((cached_hash, cached_res, cached_rgba)) = thumb_cache.get(&(sheet, nid)) {
                    if *cached_hash == out_hash && *cached_res == out_res {
                        node_thumbs.insert((sheet, nid), cached_rgba.clone());
                        continue;
                    }
                }
            }
            let mut rgba = vec![0u8; thumb_side * thumb_side * 4];
            match field.format {
                FieldFormat::ScalarF32 => {
                    let vals = read_scalar_field(&eng.device, &eng.queue, field);
                    if vals.iter().any(|v| !v.is_finite()) {
                        non_finite_nodes.insert((sheet, nid));
                    }
                    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
                    for &v in &vals {
                        if v.is_finite() {
                            mn = mn.min(v);
                            mx = mx.max(v);
                        }
                    }
                    if !mn.is_finite() || !mx.is_finite() {
                        mn = 0.0;
                        mx = 1.0;
                    }
                    let span = (mx - mn).max(1e-6);
                    for y in 0..thumb_side {
                        let sy = (y * w / thumb_side).min(w - 1);
                        for x in 0..thumb_side {
                            let sx = (x * w / thumb_side).min(w - 1);
                            let v = vals[sy * w + sx];
                            let g = if v.is_finite() {
                                (((v - mn) / span).clamp(0.0, 1.0) * 255.0) as u8
                            } else {
                                0
                            };
                            let p = (y * thumb_side + x) * 4;
                            rgba[p] = g;
                            rgba[p + 1] = g;
                            rgba[p + 2] = g;
                            rgba[p + 3] = 255;
                        }
                    }
                }
                FieldFormat::RgbaU8Packed => {
                    let src = read_color_field(&eng.device, &eng.queue, field);
                    for y in 0..thumb_side {
                        let sy = (y * w / thumb_side).min(w - 1);
                        for x in 0..thumb_side {
                            let sx = (x * w / thumb_side).min(w - 1);
                            let sp = (sy * w + sx) * 4;
                            let dp = (y * thumb_side + x) * 4;
                            rgba[dp] = src[sp];
                            rgba[dp + 1] = src[sp + 1];
                            rgba[dp + 2] = src[sp + 2];
                            rgba[dp + 3] = 255;
                        }
                    }
                }
            }
            if let Some((out_hash, out_res)) = eng.get_cached_output_hash_in_sheet(sheet, nid, 0) {
                thumb_cache.insert((sheet, nid), (out_hash, out_res, rgba.clone()));
            }
            node_thumbs.insert((sheet, nid), rgba);
        }
    }
    }

    let base_y = doc.world_bounds.min_y_m;
    let span_y = doc.world_bounds.elevation_range_m();
    let preview_min_m = base_y + preview_min * span_y;
    let preview_max_m = base_y + preview_max * span_y;

    ComputeJobResult {
        generation,
        profile,
        eval,
        insp_h,
        insp_c,
        insp_m,
        compare_h,
        hole_h,
        river_water_h,
        river_flow,
        scatter_preview,
        source_label,
        raycast_heights,
        raycast_res,
        preview_rgba,
        preview_dim: thumb_n as u32,
        preview_min,
        preview_max,
        preview_min_m,
        preview_max_m,
        preview_mem_bytes,
        slope_hist,
        elev_hist,
        node_cook_ms,
        node_thumbs,
        non_finite_nodes,
        cache_bytes,
    }
}
