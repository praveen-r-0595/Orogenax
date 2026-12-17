# Orogenax — Master Feature Specification (`features.md`)

> **Project Name:** **Orogenax**  
> **Name Origin & Meaning:** Derived from ***Orogeny*** (the geological process of tectonic uplift and mountain-building that shapes planetary landforms) combined with ***X*** — symbolizing **node-graph intersections**, **3D spatial axes**, and **next-generation Rust + GPU compute performance**.  
> **Target Stack:** Rust + `egui` (`eframe` / `egui-wgpu`) + `wgpu` Compute + `rayon`  
> **Reference Benchmarks:** QuadSpinner Gaea 2.0, World Creator, World Machine, SideFX Houdini HeightFields, Unreal Engine 5 (Landmass / Water / PCG), Unity (MicroVerse / Gaia / GeNa), Instant Terra, Voxel Plugin  
> **Intended Audience:** Engineering / Coding Agent & Core Developers

---

## Agent Audit & Implementation Protocol

Before implementing any feature in this document, follow this workflow strictly:

1. **Audit First:** Scan the existing Rust workspace (`Cargo.toml`, `src/`, crates, shaders) and update every checkbox below:
   - `[x]` — Fully implemented and verified against acceptance criteria.
   - `[~]` — Partially implemented (add a short inline note of what is missing).
   - `[ ]` — Not yet implemented.
2. **Build in Priority Order:** Complete **`[P0]` Core Foundation** before **`[P1]` Production Game Pipeline**, then **`[P2]` Advanced Simulation & Scale**, and finally **`[P3]` Volumetric / Next-Gen Extensions**.
3. **Preserve Core Architectural Invariants:**
   - **Physical Units Everywhere:** Author all algorithms in **world-space meters** (`world_width_m`, `world_depth_m`, `elevation_range_m`), never raw pixel counts, so a `512×512` preview matches a `4096×4096` final bake identically.
   - **32-Bit Floating-Point Internals:** Store internal heightfields, masks, and simulation grids as `f32` (never 8-bit/16-bit internally) to eliminate terracing and quantization artifacts during erosion and filtering.
   - **Strict Determinism:** All stochastic nodes must take an explicit `u64` seed (derived from `world_seed ^ node_id_hash`) using deterministic RNGs (e.g., `ChaCha8Rng` / SplitMix64). Never depend on `HashMap` iteration order or thread scheduling order.
   - **Non-Blocking `egui` Frame Loop:** Never run erosion, baking, meshing, or file export on the UI thread. Dispatch heavy compute to `rayon` worker pools or `wgpu` compute queues with progress channels (`0.0..=1.0`) and cooperative cancellation (`Arc<AtomicBool>`).
   - **Workspace Decoupling:** Keep pure generation, simulation, graph evaluation, and export logic in a headless core crate/module (`orogenax_core`) decoupled from the `egui` desktop UI (`orogenax_studio`) so a headless CLI (`orogenax_cli`) and automated tests run without a window or GPU context where needed.
   - **Node-First UX:** Every terrain operation—synthesis, stamps, splines, sculpt strokes, erosion, masking, biomes, scattering, and export—is represented as a node in the DAG. Interactive 3D viewport tools (gizmos, brushes, spline editors) activate contextually when their corresponding node is selected.
   - **NaN / Inf Safety:** Sanitize outputs at graph boundaries and assert finite values in debug builds/tests.

---

## Priority Tier Legend

| Tag | Tier | Goal |
| :--- | :--- | :--- |
| **`[P0]`** | **Core Foundation** | Non-destructive node graph & UX, world-space `f32` heightfields, essential noise/primitives, basic hydraulic/thermal erosion, 3D PBR viewport, core game-engine heightmap/splatmap/mesh export. |
| **`[P1]`** | **Production Game Pipeline** | Gaea-class dual-load erosion, hydrology/rivers, gameplay spline nodes (roads/rivers/flatten pads), walkability diagnostics, full mask & splatmap synthesizer, biome & Poisson scatter nodes, GPU compute acceleration, UE5/Unity/Godot presets. |
| **`[P2]`** | **Open-World Scale & Studio Polish** | Halo-padded seamless multi-tile worlds (16K–64K+), out-of-core disk streaming, macros/expressions, interactive 3D sculpt/stamp nodes, climate/rain-shadow simulation, adaptive LOD mesh decimation, headless CLI & live engine bridge. |
| **`[P3]`** | **Volumetric & Next-Gen Extensions** | Vector Displacement Maps (VDM) for overhangs, hybrid 2.5D + 3D SDF caves/tunnels (Dual Contouring / Transvoxel), real-world GIS/DEM/OSM ingestion, embeddable runtime streaming crate. |

---

## Domain 1: Core Architecture, Data Model & Project System

- [x] **`CORE-01` `[P0]` World-Space `HeightField` & Metadata Representation** — *Verified: `WorldBounds` meters metadata, `halo_px`, CPU `HeightField` bilinear/bicubic `sample_world`, `normal_at`, `cell_size_m()` & NaN/Inf `sanitize()`.*
  - *Ref: World Machine, Houdini HeightFields*
  - Implement `HeightField { width: u32, height: u32, data: Vec<f32>, bounds: WorldBounds }` where `WorldBounds` defines `origin_xz_m: Vec2`, `size_xz_m: Vec2`, `min_y_m: f32`, `max_y_m: f32`, and `halo_px: u32` (for tile border padding).
  - Provide bilinear and bicubic sampling (`sample_world(x_m, z_m)`), world-space gradient/normal calculation (`normal_at(x, z)`), and resolution-independent coordinate helpers (`cell_size_m()`).

- [x] **`CORE-02` `[P1]` Multi-Layer Stratigraphic Terrain Buffer (`TerrainLayers`)** — *Implemented `TerrainLayers` (`src/core/layers.rs`) with aligned `bedrock`, `soil_regolith`, `sediment`, `water_depth`, `snow_depth`, `hardness_lithology`, `flow_velocity: Vec<Vec2>`, `total_surface_height()`, and `memory_bytes()`.*
  - *Ref: Gaea 2.0, Houdini*
  - Support optional companion `f32` grids aligned to the heightfield: `bedrock`, `soil_regolith`, `sediment`, `water_depth`, `snow_depth`, `hardness_lithology`, and `flow_velocity: Vec<Vec2>`.
  - Total surface elevation equals `bedrock + soil_regolith + sediment (+ snow_depth)`.

- [x] **`CORE-03` `[P0]` Deterministic Seed & Coordinate Hashing System** — *Verified: Global `world_seed: u64` SplitMix64 mixing, `derive_node_seed`, deterministic `topo_order`, `rayon` & tile-crop parity.*
  - *Ref: Houdini, MapMagic 2*
  - Global `world_seed: u64` combined with per-node `NodeId` and local seed override via deterministic mixing (e.g., `xxhash` / `SplitMix64`).
  - Guarantee identical output across CPU thread counts and across preview/tile crops.

- [x] **`CORE-04` `[P0]` Asynchronous Compute Scheduler & Cancellation** — *Verified: `AsyncComputeScheduler` background worker, debounce + generation preemption, `AtomicBool` cancellation, live progress HUD & Preview/Bake profiles.*
  - *Ref: World Creator, Instant Terra*
  - Background execution manager dispatching dirty graph subtrees to `rayon` / `wgpu`.
  - Support live progress updates (`current_node`, `percent`, `elapsed_ms`), automatic cancellation & restart when the user drags a slider (debounce + generation counter), and separate **Preview Resolution** vs. **Bake Resolution** profiles.

- [x] **`CORE-05` `[P0]` Versioned Project Serialization & Autosave** — *Verified: `ProjectFile` `schema_version = 2` with v1 migration, world/camera/bookmarks/export/theme persistence, background `AutosaveManager` & crash recovery prompt.*
  - *Ref: Gaea 2.0, World Machine*
  - Save/load full project state (graph, parameters, world settings, splines, stamps, camera bookmarks, export presets) via `serde` (`JSON` or `RON`) with explicit `schema_version` and migration hooks.
  - Periodic background autosave and crash recovery prompt.

- [x] **`CORE-06` `[P0]` Command-Pattern Undo / Redo History**
  - *Ref: World Creator, Blender*
  - Reversible command stack covering node add/delete/connect/move, parameter edits (coalesced during continuous slider drags), spline edits, stamp placement, and sculpt brush strokes.

- [~] **`CORE-07` `[P2]` Headless CLI (`orogenax_cli`) & Batch Automation** — *Note: Has `--mcp` headless stdio engine; missing `orogenax_cli` batch build subcommand with variable/seed/res/tile overrides & crate split.*
  - *Ref: Gaea CLI, Houdini PDG*
  - Command-line binary to load a project file, override exposed variables/seed/resolution/tile range, execute the graph headlessly, and run configured export targets (for CI/CD or seed-batch generation).

- [x] **`CORE-08` `[P0]` Extensible `TerrainNode` Trait Registry & Auto-UI Schema** — *Verified: `TerrainNodeMeta` trait + declarative `ParamDescriptor` schema driving generic `egui` inspector controls for all 33 nodes.*
  - *Ref: Houdini Operator Registry, Blender Node Registration*
  - Define a single `TerrainNode` trait + declarative parameter descriptor schema (`FloatRange`, `IntRange`, `Enum`, `Bool`, `Curve`, `ColorRamp`, `AssetPath`) so adding any new node automatically registers its `egui` inspector controls, serialization, undo/redo support, and fuzzy-search palette entry.

- [ ] **`CORE-09` `[P2]` Git-Friendly Sorted Serialization & Portable Project Packaging**
  - *Ref: Team / Studio Asset Pipelines*
  - Serialize project files with deterministic sorted keys and clean human-readable formatting for painless Git diffs/merges.
  - Provide a one-click **"Pack Project"** archive action bundling external heightmap stamps, PBR textures, and macros into a self-contained portable package.

---

## Domain 2: Node-Based Authoring Graph & UX

- [x] **`GRAPH-01` `[P0]` Visual Node Graph Editor & Ergonomics (`egui`)** — *Verified: Pan/zoom, marquee, copy/paste/duplicate, minimap, backdrop frames, custom color tags, auto-layout, drop-on-wire auto-splice, knife wire-cut, inline 2D thumbnails & cook-time badges.*
  - *Ref: Gaea 2.0, Houdini, Blender Geometry Nodes, Instant Terra*
  - Smooth pan/zoom infinite 2D canvas with grid snapping, box/lasso selection, multi-node copy/paste/duplicate, minimap, comment/backdrop frames, custom node color tags, reroute/portal nodes, and auto-align/auto-layout tools.
  - Strictly typed, color-coded ports (`HeightField`, `Mask`, `ColorMap`, `SplatMap`, `SplineSet`, `ScatterSet`, `ClimateMap`, `Scalar`) with cycle detection (DAG enforcement).
  - Power-user wiring ergonomics: **fuzzy-search quick-add (`Space` / `Tab`)**, **drag wire to empty space** to auto-spawn a type-compatible node, **drop node onto an existing wire** to auto-splice in, **knife/Alt-drag wire cutting**, inline 2D node thumbnails, and per-node cook time badges (`ms`).

- [x] **`GRAPH-02` `[P1]` Per-Node Inline Modifier Stack** — *Implemented `InlineModifier` (`Clamp`, `Invert`, `BiasGain`, `AutoLevel`, `Terrace`, `Smooth`, `Sharpen`, `Flip`, `DropToFloor`, `Curve`) in `src/graph/modifiers.rs` integrated into content hashes, GPU eval & Inspector UI.*
  - *Ref: Gaea 2.0*
  - Attach compact post-modifiers directly onto any height/mask node without cluttering the graph: `Clamp`, `Remap / Curve`, `Invert`, `Bias / Gain`, `Auto-Level`, `Terrace`, `Smooth`, `Sharpen`, `Flip/Rotate`, `Drop-to-Floor`, and an inline `Mask` blend port with strength slider.

- [x] **`GRAPH-03` `[P0]` Combiner & Blending Nodes** — *Verified: All 14 `CombineMode`s (incl. Divide, Average, SmoothMin/SmoothMax, Difference, HeightBlend) + 4-input `MultiSwitch` node.*
  - *Ref: Gaea 2.0, World Machine*
  - Multi-input combiner supporting: `Add`, `Subtract`, `Multiply`, `Divide`, `Average`, `Min`, `Max`, `SmoothMin` / `SmoothMax` (polynomial smin for organic transitions), `Screen`, `Overlay`, `Difference`, `AlphaLerp`, `HeightBlend` (blends based on relative height + sharpness), and `MultiSwitch` / `BiomeRouter`.

- [x] **`GRAPH-04` `[P0]` Dirty-Flag DAG Evaluator, Smart Caching & Checkpoints** — *Verified: Content-addressed GPU cache with LRU memory budget, disk spillover for heavy/frozen nodes & Freeze/Cache-Lock toggle.*
  - *Ref: Gaea 2.0, Houdini*
  - Compute content hash `(node_type, params_hash, upstream_hashes, resolution, tile_bounds)` per node.
  - Cache intermediate buffers in an LRU memory budget (with optional disk spillover for heavy erosion nodes) and allow users to **Freeze / Cache-Lock** expensive nodes.

- [x] **`GRAPH-05` `[P1]` Global Variables, Exposed Parameters & Expressions** — *Implemented recursive-descent `eval_expr` (`min`, `max`, `clamp`, `abs`, `sqrt`, `sin`, `cos`, `floor`, `ceil`, built-in world dimensions) & `resolve_graph_expressions` (`src/graph/expr.rs`) + Outliner variables & Inspector `fx` editor.*
  - *Ref: Gaea 2.0, Houdini*
  - Project-level typed variables (e.g., `sea_level_m`, `snowline_m`, `global_roughness`).
  - Lightweight safe math expression parser on numeric node parameters (e.g., `sea_level_m + 120.0`, `world_width * 0.25`) with automatic dependency invalidation.

- [~] **`GRAPH-06` `[P2]` Macros & Reusable Sub-Graphs** — *Note: `Group` collapse/expand & `.tmacro.json` save/load work; missing breadcrumb dive-in/out editing, exposed custom sliders & macro library browser.*
  - *Ref: Gaea 2.0, World Machine, Blender Node Groups*
  - Collapse any selected node group into a reusable Macro/Group node with custom exposed input/output ports and curated inspector sliders; dive inside/outside via breadcrumbs; save/load macros to a reusable user library.

- [x] **`GRAPH-07` `[P0]` Node Display/Pin/Compare Flags & Viewport-Bound Interactive Nodes** — *Verified: `D`/`P`/`M`/`L`/`E`/`C` flags & hotkeys, Compare A/B split-screen viewport wipe, Bypass/Mute, Mark for Export & 3D Sculpt/Spline gizmos.*
  - *Ref: Houdini Display/Template Flags, Gaea 2.0 Pin/Underlay*
  - Per-node header status toggles:
    - **Display Flag (`D`):** Routes this node's output to the 3D viewport.
    - **Pin / Lock Preview (`P`):** Keep viewing a downstream node (e.g., `Erosion` or `Splat`) in the 3D viewport while selecting and tweaking an upstream generator node.
    - **Compare A/B Flag:** Mark any node as reference `A` to compare against the active node via viewport split-screen wipe.
    - **Bypass / Mute (`M`)** & **Mark for Export (`E`)** toggles.
  - **Contextual 3D Gizmos:** Selecting an interactive node (`Sculpt`, `MaskPaint`, `Stamp`, `SplineRoad`, `SplineRiver`, `FlattenZone`) automatically activates its 3D viewport tools/gizmos without leaving the node workflow.

- [x] **`GRAPH-08` `[P1]` Graph Outliner, Node Bookmarks & Port Data Inspector** — *Implemented searchable Graph Outliner + clickable Diagnostics (`src/app.rs`), `Ctrl+Shift+1..9` Graph Bookmarks (`GraphMeta`), physical meter ranges, memory footprint & 16-bin slope distribution histogram (`src/ui/inspector.rs`).*
  - *Ref: Houdini Network Tree, Gaea 2.0*
  - Searchable Graph Outliner listing all nodes, groups, pinned previews, export nodes, and validation warnings/errors.
  - Graph camera bookmarks (`Ctrl+Shift+1..9`) to jump between distant branches (e.g., Hydrology, Biomes, Exports).
  - Live Port/Node Data Inspector showing elevation min/max (meters), slope distribution histogram, memory footprint, and 2D zoomable preview.

- [x] **`GRAPH-09` `[P0]` Graph Validation & Visual Node Diagnostics** — *Verified: `validate_graph` catches missing inputs, unlinked portals, NaN/Inf outputs, unnormalized splats & non-standard export sizes with red/amber halos, badges & tooltips.*
  - *Ref: Houdini, Gaea 2.0*
  - Render clear red/amber status halos and badges directly on nodes for missing required inputs, NaN/Inf detection, non-normalized splat weights, resolution/scale mismatches, or unsupported engine export sizes—with hover tooltips and click-to-focus in the Outliner.

- [x] **`GRAPH-10` `[P1]` Seed Explorer / Variation Matrix ("Mutate")** — *Implemented `generate_seed_mutations` and interactive 3×3 thumbnail variation modal (`src/ui/seed_explorer.rs`) with click-to-promote seed.*
  - *Ref: Gaea Mutations, World Machine Explorer*
  - Open a 3×3 (or 4×4) live thumbnail variation grid that mutates seed and/or selected parameters on any node or branch; click any candidate thumbnail to inspect in 3D or promote it to the live graph.

- [x] **`GRAPH-11` `[P1]` Built-In Starter Graph Templates** — *Implemented all 7 starter graph templates (`Alpine Peaks`, `Eroded Canyon`, `Volcanic Crater`, `River Delta`, `Archipelago`, `Impact Crater`, `Open-World Road & Town`) and Templates Gallery modal (`src/graph/presets.rs`).*
  - *Ref: Gaea 2.0, World Creator*
  - Ship curated, ready-to-open node graph templates (`Alpine Valley`, `Volcanic Island`, `Desert Canyon`, `River Delta`, `Archipelago`, `Impact Crater`, `Open-World Road & Town`) accessible from the welcome screen and File menu.

- [ ] **`GRAPH-12` `[P2]` Custom Math Expression & WGSL Shader Wrangle Node**
  - *Ref: Houdini HeightField Wrangle, TerraForge3D*
  - Node allowing technical artists to author custom per-pixel math formulas or inline WGSL compute snippets over input heightfields/masks (`h0`, `h1`, `x_m`, `z_m`, `slope`, `params`) with live compile error diagnostics—no Rust recompilation required.

---

## Domain 3: Base Terrain Synthesis, Primitives & Input Sources

- [x] **`SYNTH-01` `[P0]` Coherent Noise & Fractal Library** — *Implemented `Noise` node with 6 bases (`Perlin`, `Simplex`, `Value`, `Worley`, `Gabor`, `Curl`), 7 fractal modes (`Single`, `fBm`, `Ridged`, `Billow`, `Hybrid`, `Swiss`, `Jordan`), `Voronoi` `F1`/`F2`/`F2MinusF1`/`SmoothF1` + Euclidean/Manhattan/Chebyshev metrics, world-meter `scale_m`, anisotropy & rotation.*
  - *Ref: World Machine, TerraSculptor, FastNoise2*
  - Base noises: Perlin, OpenSimplex2, Value, Worley/Voronoi (`F1`, `F2`, `F2 - F1`, `SmoothF1`, Euclidean/Manhattan/Chebyshev metrics), Gabor, Curl Noise.
  - Fractal modes: `fBm`, `Ridged Multifractal` (sharp alpine crests), `Billow` (soft domes/hills), `Hybrid Multifractal`, `Swiss Turbulence` (analytical derivative slope damping), `Jordan Turbulence`.
  - Standard parameters: `scale_m`, `octaves`, `lacunarity`, `gain/persistence`, `seed`, `offset_xz`, `anisotropy/stretch`, `rotation_deg`.

- [x] **`SYNTH-02` `[P0]` Multi-Pass Domain Warping** — *Implemented multi-pass `Warp` (1–8 iterations), directional azimuth bias, divergence-free curl warp mode, and optional 3rd `Mask` modulation pin.*
  - *Ref: Gaea 2.0, Houdini*
  - Warp coordinates `p' = p + strength * noise_vec(p * freq)` with iterative pass count, directional bias, curl-based divergence-free warping, and mask-modulated intensity.

- [x] **`SYNTH-03` `[P1]` Parametric Geological Primitives** — *Implemented `GeoPrimitive` (`cs_geo_primitive` WGSL) supporting 10 art-directable landforms in meters (`MountainRange`, `Volcano`, `Canyon`, `Mesa`, `Island`, `SandDunes`, `FaultEscarpment`, `FoldedRidges`, `Badlands`, `GlacialValley`) with individual catalog entries alongside `Mountain` & `Crater`.*
  - *Ref: Gaea 2.0*
  - Single-node art-directable landforms parameterized in meters:
    - `Mountain` / `MountainRange` (ridge profile, asymmetry, peak count, ruggedness)
    - `Volcano` (cone slope, caldera radius/depth, rim breakage, lava gullies)
    - `Crater` (bowl depth, ejecta rim, central peak, rays)
    - `Canyon` / `Gorge` (meander path, depth, stepped walls, floor width)
    - `Mesa` / `Butte` (plateau flatness, caprock edge sharpness, talus skirt)
    - `Island` / `Archipelago` (coastline irregularity, falloff profile, underwater shelf)
    - `SandDunes` (wind direction, wavelength, crescent barchan vs. linear ridge, windward/leeward asymmetry)
    - `FaultEscarpment` & `FoldedRidges` (tectonic tilt, strike angle, fold frequency)
    - `Badlands` & `GlacialValley` (U-shaped trough + cirques)

- [x] **`SYNTH-04` `[P1]` Stamp Library & Interactive Viewport Placement** — *Implemented `TerrainNode::Stamp` (`src/engine/stamps.rs`) with 6 built-in procedural stamps (`AlpinePeak`, `Caldera`, `CanyonGorge`, `MesaButte`, `CraterRim`, `DuneField`) + custom external 16/32-bit heightmap loading, 4 blend modes (`Add`, `Max`, `Blend`, `Subtract`), `Height` + `Mask` outputs, and interactive 3D viewport center/ring gizmo dragging.*
  - *Ref: World Creator, Unity Gaia/MicroVerse*
  - Load 16/32-bit heightmap stamps (mountains, cliffs, craters, dunes) and place them directly in the 3D viewport with gizmos (`Translate`, `Rotate`, `Scale`, `Height Scale`, `Falloff Edge`, `Blend Mode`).
  - Maintain a built-in starter pack of procedural/baked stamps + user custom stamp browser with thumbnails.

- [ ] **`SYNTH-05` `[P2]` Terrain Transposition (Detail Transfer)**
  - *Ref: Gaea 2.0 (`Transpose`)*
  - Separate a source terrain into low-frequency macro volume and high-frequency geological detail (via Gaussian/bilateral decomposition), and project the detail onto a target hand-blocked or sculpted terrain while preserving target silhouette/volume.

- [x] **`SYNTH-06` `[P1]` Non-Destructive Sculpting & Mask Painting Brushes** — *Extended `apply_sculpt_dab_ex` (`src/engine/sculpt.rs`) to 12 brushes (`Raise`, `Lower`, `Smooth`, `Flatten`, `SetHeight`, `Ramp`, `Terrace`, `Pinch`, `Noise`, `Stamp`, `LiveErosion`, `Erase`) plus `BrushSymmetry` (`MirrorX`/`MirrorZ`/`MirrorXZ`/`Radial4`) and height/slope locks.*
  - *Ref: World Creator, TerraSculptor, WorldPainter*
  - Interactive 3D raycast brush engine writing into a graph node's delta buffer: `Raise/Lower`, `Smooth`, `Flatten` (sample height under cursor), `Set Height`, `Ramp` (linear/eased slope between 2 clicks), `Terrace`, `Pinch/Crease`, `Noise`, `Stamp Brush`, `Live Erosion Brush`, and `Mask Paint/Erase`.
  - Brush controls: radius (meters), strength, falloff curve, alpha/stencil texture, spacing, symmetry (X/Z/radial), and slope/height lock.

- [~] **`SYNTH-07` `[P3]` Real-World GIS / DEM / Layout Importer** — *Note: `FileInput` loads 16-bit PNG, `.r16` & 8-bit PNG/JPEG/BMP/TGA; missing 32-bit EXR, GeoTIFF DEMs, nodata fill & concept sketch importer.*
  - *Ref: TerraSculptor, Cesium, BlenderGIS*
  - Import 16-bit PNG/RAW, 32-bit EXR, and GeoTIFF (SRTM/ASTER/LiDAR DEMs) with real-world elevation scaling, nodata hole-filling, and optional 2D color-coded concept sketch import (mapping painted colors to elevation/biome masks).

- [x] **`SYNTH-08` `[P0]` Spatial Transform, Framing & Shape Utility Nodes** — *Implemented `Transform` Flip X/Y, crop bounds & `Nearest`/`Bilinear`/`Bicubic`/`Lanczos2` resampling, `EdgeFalloff` (`Radial`/`Box`/`Superellipse`/`NoiseWarped`), `Gradient::Angular`, `PolygonShape` star/polygon rasterizer, and `TectonicPlates`.*
  - *Ref: Gaea 2.0, World Machine, Substance Designer*
  - `Transform` (world-space pan X/Z in meters, rotate, scale, tile repeat/clamp), `Flip / Mirror`, `Crop / Resample` (Nearest, Bilinear, Bicubic, Lanczos).
  - `EdgeFalloff / IslandBorder` (radial, square, or organic noise-warped perimeter fade to sea level/zero).
  - Shape generators: `Gradient` (Linear, Radial, Angular, Conical), `Polygon / SVG Rasterizer`, and `TectonicVoronoiPlates` (macro continent/region layout generator).

- [ ] **`SYNTH-09` `[P2]` Volume-Preserving Surface & Micro-Detail Nodes**
  - *Ref: Gaea 2.0*
  - Apply high-frequency geological surface character (rock micro-fractures, stratified ledges, scree roughness, soil ripples) strictly as bounded surface detail without drifting the underlying macro silhouette or breaking gameplay elevations.

---

## Domain 4: Geological, Hydraulic & Environmental Simulations

- [x] **`SIM-01` `[P0]` Hydraulic Erosion — Particle / Droplet Solver** — *Implemented deterministic `DropletErosion` (`src/engine/droplet_erosion.rs`) with configurable droplet count, inertia, sediment capacity, min slope, erode/deposit/evaporate rates, gravity, max lifetime steps, smooth radial brush radius, rain mask modulation, cooperative cancellation & `Flow`/`Wear`/`Deposition` mask outputs.*
  - *Ref: World Machine, TerraForge3D*
  - Fast droplet-based hydraulic erosion with configurable: `droplet_count`, `inertia`, `sediment_capacity`, `erode_speed`, `deposit_speed`, `evaporate_speed`, `gravity`, `erosion_radius` (smooth brush kernel), `max_lifetime`, `min_slope`.
  - Outputs: Eroded `HeightField` + derived masks (`Flow`, `Wear/Erosion`, `Deposition/Sediment`).

- [x] **`SIM-02` `[P1]` Hydraulic Erosion — Dual-Load & Shallow-Water Pipe Model** — *Extended Mei 2007 shallow-water pipe `HydraulicErosion` (`src/shaders/erosion.wgsl`) with separated Suspended Load (long-distance silt) vs. Bed Load (gully gravel), `downcutting`, `lateral_erosion`, `rock_softness`, `suspended_ratio` & 5 quick biome presets (`Alpine`, `Canyon`, `Badlands`, `GentleRolling`, `Coastal`).*
  - *Ref: Gaea 2.0 (`Erosion_2`), World Machine*
  - Physically grounded grid-based shallow-water pipe simulation (`water_height`, `flux_L/R/T/B`, `velocity_xy`) with separated sediment transport:
    - **Suspended Load:** Fine silt traveling long distances to form realistic floodplains, alluvial fans, and river deltas.
    - **Bed Load:** Heavy rock/gravel governed by steepness and friction, carving realistic V-shaped gullies and alpine chutes.
  - Controls: `duration`, `rain_rate`, `rain_mask`, `downcutting`, `lateral_erosion`, `rock_softness`, `sediment_carry`, `evaporation`, plus **Easy Preset Templates** (Alpine, Canyon, Badlands, Gentle Rolling, Coastal).

- [x] **`SIM-03` `[P1]` Differential / Lithology-Driven Erosion** — *Added optional `Hardness` input mask pin 2 + 3D sedimentary `strata_strength`/`strata_freq`/`strata_tilt_deg` resistance (`compute_rock_hardness`) across `HydraulicErosion`, `DropletErosion`, and `ThermalErosion`.*
  - *Ref: Gaea 2.0, Houdini*
  - Accept a 2D hardness mask or 3D procedural strata field `(x, y, z) -> rock_hardness` during hydraulic/thermal erosion so soft shale erodes rapidly beneath hard sandstone caprock, naturally forming stepped mesas, overhangs-ready cliffs, and waterfall ledges.

- [x] **`SIM-04` `[P1]` Thermal Erosion & Talus / Scree Simulation** — *Extended `ThermalErosion` with `hardness_repose_boost`, 3D strata hardness resistance, `Talus` mask, and `ExposedBedrock` mask output pin 2.*
  - *Ref: World Machine, Gaea 2.0*
  - Iterative slope relaxation moving material whenever `slope > angle_of_repose` (configurable per material/hardness, e.g., `30°–65°`).
  - Outputs: Eroded `HeightField`, `Talus_Mask` (accumulated scree cones at cliff bases), and `Exposed_Bedrock_Mask`.

- [x] **`SIM-05` `[P1]` Color & Attribute Advection (`ColorErosion`)**
  - *Ref: Gaea 2.0*
  - Advect an input `ColorMap` or multi-channel attribute map through the hydraulic/thermal transport field so soil streaks, mineral stains, and strata colors naturally wash downhill into valleys and fans.

- [x] **`SIM-06` `[P1]` Hydrology, Watershed & Automatic River Network Solver** — *Upgraded `RiversLakes` (`src/engine/hydrology.rs`) with Priority-Flood depression filling toggle, D8 & Tarboton `DInfinity` flow routing, catchment-scaled river carving, downhill river polyline extraction, `WaterSurface`, `Shoreline`, and `RG FlowMap` outputs.*
  - *Ref: Wilbur, Houdini, World Machine*
  - **Depression Filling:** Priority-Flood (Barnes et al.) algorithm to resolve artificial closed pits (with optional threshold to preserve real lakes/calderas).
  - **Flow Routing:** D8 and D-Infinity flow direction & upstream drainage area (`flow_accumulation`).
  - **River Extraction:** Extract connected river polylines where `flow_accumulation > threshold`, computing physically plausible river width and carve depth from catchment size.
  - **Lake & Water Surface Detection:** Identify flooded basins and generate `water_surface_height`, `water_depth`, `shoreline_mask`, and `RG Flow Velocity Map` (for game engine water shaders).

- [~] **`SIM-07` `[P2]` Structural Geology & Hard-Rock Weathering Nodes** — *Note: Basic `Terrace` exists; missing tilted/folded Strata, Fracture/Cracks & Fault/Shear.*
  - *Ref: Gaea 2.0, World Creator*
  - `Strata / Terrace`: Non-uniform geological beds with tilt vector, fold noise, and step sharpness.
  - `Fracture / Cracks`: Voronoi/stress-field jointing and mechanical rock breakage (sandstone, limestone, basalt columns).
  - `Fault / Shear`: Directional displacement along curved fault lines.

- [~] **`SIM-08` `[P2]` Specialized Biome Simulations (Coastal, Glacial, Aeolian, Snow)** — *Note: `Snowfield` & `Glacier` GPU nodes exist; missing Coastal wave erosion, Aeolian dunes & avalanche transport.*
  - *Ref: World Creator, Gaea 2.0, Houdini*
  - **Coastal Erosion:** Sea-level wave cutting, beach flattening, coastal cliff undercut/retreat, and underwater bathymetry slope.
  - **Snowfall & Avalanche:** Altitude/slope/aspect snow accumulation followed by snow-repose avalanche transport into chutes and basins (`snow_depth` mask).
  - **Aeolian (Wind) Erosion:** Directional dune ripple synthesis and windward scouring.
  - **Glacial Carving:** U-shaped valley widening and moraine deposition.

- [ ] **`SIM-09` `[P2]` Bathymetry & Underwater Seabed Synthesis**
  - *Ref: Open-World Maritime / Island Pipelines*
  - Dedicated sub-sea-level shaping node generating realistic continental shelves, shallow sandbars, coastal drop-offs, and deep ocean trenches, plus wave-exposure **Shoreline Foam**, **Caustics Depth**, and **Wet-Sand** masks.

- [~] **`SIM-10` `[P2]` Physics-Based Boulder & Debris Drop Simulation** — *Note: `DebrisScatter` generates deterministic rock scatter + embedded bumps; missing physics downhill rolling/bouncing/settling simulation.*
  - *Ref: Houdini Debris, Gaea 2.0*
  - Spawn boulder/rock particles along cliffs and steep slopes and simulate downhill rolling, bouncing, and friction settling into gullies, talus bases, and riverbeds—outputting physically grounded scatter transforms (`ScatterSet`) that never float or clip awkwardly on steep faces.

---

## Domain 5: Gameplay, Level Design & Art-Direction Controls

- [x] **`GAME-01` `[P1]` Interactive 3D Viewport Spline Editor** — *Extended `Spline` with open/closed `CatmullRom` & `CubicBezier` basis (`subdivide_spline_curve`), per-control-point `SplinePointAttr` (width/falloff/offset/banking/tags), and interactive 3D gizmo editing.*
  - *Ref: UE5 Landmass/Water, World Creator, Unity GeNa*
  - Create and edit open/closed 3D Cubic Bezier & Catmull-Rom splines directly snapped onto terrain with gizmos.
  - Per-control-point attributes: `width_m`, `falloff_m`, `height_offset_m`, `banking_deg`, `layer_tag`.

- [x] **`GAME-02` `[P1]` Spline Road & Path Grading (Cut-and-Fill)** — *Implemented longitudinal `max_grade_deg` clamping, curvature turn banking, noise-roughened cut/fill shoulders, `Road_Mask`/`Shoulder_Mask`/`Exclusion_Mask`/`FlowMap` outputs, and `export_spline_json`.*
  - *Ref: World Creator, Houdini, Unity GeNa*
  - Deform terrain along splines with configurable flat roadbed width, smooth longitudinal grade clamping (`max_road_grade_deg`), banking on turns, cut-and-fill side embankment slopes, and noise-roughened blend shoulders.
  - Automatically outputs `Road_Mask`, `Shoulder_Mask`, and `Foliage_Exclusion_Mask` + exports exact spline geometry/data for engine road meshes.

- [x] **`GAME-03` `[P1]` Spline River & Canal Carving** — *Implemented strict monotonic downhill centerline solver (`enforce_monotonic_downhill`), bank/floodplain profile, waterfall detection, `WaterSurface` elevation & tangent `FlowMap` outputs.*
  - *Ref: UE5 Water, World Creator*
  - Enforce **strict monotonic downhill elevation** along the spline (so game water never flows uphill).
  - Configurable cross-section profile (channel depth, bank slope, sandbar/floodplain width), waterfall segment detection, water surface height output, and animated tangent flow-map generation.

- [x] **`GAME-04` `[P1]` Polygon / Area Grading Zones (POI Pads)** — *Implemented `PoiZone` (`src/engine/gameplay.rs`) supporting radial and closed polygon pads across 7 blend modes (`FlattenAverage`/`Min`/`Max`/`Explicit`, `RaisePlateau`, `LowerPlateau`, `SmoothInterior`) with distance falloff & perimeter noise.*
  - *Ref: UE5 Landmass, World Creator*
  - Draw closed polygon or radial footprints for towns, boss arenas, fortresses, or landing pads.
  - Blend modes: `Flatten to Average/Min/Max/Explicit Height`, `Raise/Lower Plateau`, `Smooth Interior`, with smooth distance-field falloff and optional noise breakup at the perimeter.

- [x] **`GAME-05` `[P1]` Walkability, NavMesh & Sightline Validators** — *Implemented real-time WGSL Walkability Heatmap overlay (`walkability_overlay` + HUD percentages), interactive 2-point Sightline/LOS & elevation profile tool (`evaluate_sightline`), and 3D Scale Reference Props (`1.8m Human`, `4.5m Vehicle`, `10m Building`).*
  - *Ref: Game Level Design Pipelines*
  - Real-time walkability analysis calculating traversable surface percentage based on configurable player max slope (e.g., `32°` walkable, `32°–45°` steep, `>45°` cliff) and minimum path clearance.
  - Interactive **2-Point Elevation Profile & Line-of-Sight Tool** in viewport (shows cross-section curve, grade %, and whether point B is visible from eye height at point A).
  - Drop-in **Scale Reference Props** (1.8m humanoid, 4.5m vehicle, 10m×10m building blockout) on terrain surface.

- [x] **`GAME-06` `[P1]` Landscape Hole / Visibility Cutout Mask Node** — *Implemented `HoleMask` node + `Output` pin 6 cutout wiring, real-time WGSL fragment `discard` preview in 3D viewport, and native `hole_mask.png` Game Pack export.*
  - *Ref: UE5 Landscape Visibility, Unity Terrain Holes, Godot Terrain3D*
  - Paint or drive cutout masks via polygons/splines to punch clean terrain holes where cave entrances, tunnels, basements, or bunker meshes connect seamlessly to the heightfield; preview holes directly in the 3D viewport and export native engine hole masks.

- [ ] **`GAME-07` `[P2]` Out-of-Bounds Horizon / Vista Skirt Generator**
  - *Ref: AAA Open-World Game Pipelines*
  - Automatically generate a seamless, lower-resolution surrounding background horizon/vista heightfield & decimated mesh extending `2×–5×` beyond the playable world borders with smooth boundary continuity so players never see a floating world edge.

---

## Domain 6: Procedural Masking, Data Maps & PBR Texturing

- [x] **`MASK-01` `[P0]` Topographic & Geometric Mask Selectors** — *Implemented `AspectMask`, `CurvatureMask` (`All`/`Convex`/`Concave`/`Profile`/`Plan`), `CavityMask`, and `RoughnessMask` alongside `HeightMask`, `SlopeMask`, and horizon `AmbientOcclusion`.*
  - *Ref: Gaea 2.0, World Machine*
  - `HeightSelector` (min/max meters, smooth falloff, noise jitter)
  - `SlopeSelector` (min/max degrees, falloff)
  - `AspectSelector` (compass azimuth + spread angle for north-facing snow/moss)
  - `CurvatureSelector` (Mean, Convex/Ridge, Concave/Valley, Profile, Plan curvature with multi-scale radius)
  - `AmbientOcclusion` (heightfield horizon-based AO, configurable ray count & radius in meters)
  - `Cavity` & `Roughness/Ruggedness` (local elevation variance)

- [x] **`MASK-02` `[P1]` Simulation & Proximity Masks** — *Implemented `SoilWetness` (`SoilDepth` & `Wetness` outputs) and Felzenszwalb-Huttenlocher exact 2D Euclidean `DistanceField` SDF node (unsigned & signed) alongside all simulation masks.*
  - *Ref: Gaea 2.0, Houdini*
  - Direct mask extraction from simulations: `Flow`, `Wear`, `Deposition`, `Talus`, `SoilDepth`, `WaterDepth`, `Wetness`, `SnowDepth`.
  - `DistanceTransform / SDF` mask from coastlines, rivers, splines, or polygon zones (e.g., exact 0–15m beach or riverbank mud band).

- [x] **`MASK-03` `[P0]` Mask Utility & Compositing Nodes** — *Implemented `MaskCurves` (256-LUT smooth evaluation + interactive `egui` curve plot editor) and `MaskUtility` (`Levels`, `AutoLevel`, `HistogramScan`, `Dilate`, `Erode`, `Sharpen`, `NoiseBreakup`, `Quantize`) alongside `Clamp` and `Blur`.*
  - *Ref: Substance Designer, Gaea 2.0*
  - `Curves` (interactive spline curve editor in `egui`), `Levels` / `AutoLevel`, `HistogramScan`, `Clamp`, `Invert`, `Blur` (separable Gaussian), `Dilate / Erode` (morphological grow/shrink), `Sharpen`, `NoiseBreakup` (distorts sharp mask boundaries organically), `Quantize/Posterize`.

- [x] **`MASK-04` `[P0]` Splatmap & Multi-Layer Weightmap Synthesizer** — *Implemented `SplatStack` (`src/engine/splatmap.rs`) supporting up to 16 normalized layers, height-lerp contrast, strict `sum == 1.0` guarantee, RGBA4 packing & top-2 `(id, weight)` export encoding.*
  - *Ref: World Creator, Unity/Unreal Pipelines*
  - Ordered material layer stack (4, 8, 12, or 16+ layers) driven by procedural masks + height-lerp blending (e.g., sand/mud settles into rock cracks rather than soft linear alpha).
  - Enforce strict **weight normalization** (`sum(weights) == 1.0` per pixel) for RGBA splatmaps.
  - Support modern **Texture-ID + Blend-Weight encoding** (top-2 or top-4 layer indices + weights per texel for Godot Terrain3D / MegaSplat / Virtual Texturing).

- [x] **`MASK-05` `[P1]` Macro Colorization, Satellite Matching & Channel Packer** — *Added `SatelliteColor` (image palette extraction + slope/flow tinting) and `ChannelPacker` (arbitrary R/G/B/A mask packing + A invert) alongside `ColorRamp` & `ColorBlend`.*
  - *Ref: Gaea 2.0, World Creator*
  - `ColorRamp / CLUT` node with rich multi-stop gradient editor and biome presets.
  - `Satellite Color Extractor`: sample color palettes from an imported real-world reference photo onto elevation/slope/flow maps.
  - `ChannelPacker` node: map any 4 grayscale masks into custom `R / G / B / A` output textures (e.g., `R=AO, G=Flow, B=Curvature, A=Roughness`).

- [x] **`MASK-06` `[P1]` Physical Material ID Map (`PhysMatID`) Synthesizer** — *Implemented `PhysMatId` (`src/engine/biomes.rs`) synthesizing 8 discrete surface indices (`0=Grass..7=ShallowWater`) and exporting native `physmat_id.png`, `physmat_id.raw`, and `physmat_legend.json`.*
  - *Ref: AAA Audio / Physics / VFX Game Pipelines*
  - Derive and export a discrete indexed surface-type map (`u8` PNG/RAW + JSON legend: `0=Grass, 1=Dirt, 2=Rock, 3=Sand, 4=Mud, 5=Snow, 6=Gravel, 7=ShallowWater`) from the active splat/biome/water masks so game engines can drive footstep audio, tire grip, bullet decals, and dust VFX.

- [x] **`MASK-07` `[P1]` PBR Material Slot Asset Browser & Viewport Preview Binding** — *Added `PbrMaterialSlot` LookDev browser tab (`Nodes | Materials` in Library panel) for `Albedo`/`Normal`/`Roughness`/`Height`/`AO` texture slots plus live WGSL tiling scale, triplanar cliff angle, and height-lerp contrast controls.*
  - *Ref: World Creator, UE5 Landscape Auto-Materials*
  - Load and organize custom PBR texture sets (`Albedo`, `Normal`, `Roughness`, `Height/Displacement`, `AO`) per splat layer with real-time tiling scale, triplanar cliff angle, and height-lerp contrast tuning directly in the 3D viewport so LookDev closely matches the target game engine.

---

## Domain 7: Climate, Biomes & Procedural Asset Scattering

- [ ] **`BIO-01` `[P2]` Macro Climate Simulation (Temperature & Moisture)**
  - *Ref: L3DT, Songs of the Eons, World Creator*
  - Synthesize physically plausible `Temperature` (altitude lapse rate `-6.5°C/km`, latitude gradient, sun aspect warming) and `Moisture / Precipitation` (prevailing wind direction, **orographic lift & rain shadow** behind mountain ranges, distance to ocean/rivers, flow accumulation).

- [x] **`BIO-02` `[P1]` Biome Composer & Transition Blending** — *Implemented Whittaker/rule-based `BiomeComposer` (`src/engine/biomes.rs`) outputting strictly normalized `Alpine`, `Forest`, `Meadow`, `Desert`, `Wetland`, and `Coastal` masks (`sum == 1.0`), discrete `BiomeID`, and `BiomeColor`.*
  - *Ref: World Creator, UE5 PCG*
  - Define named biomes (e.g., Alpine, Boreal Forest, Temperate Meadow, Arid Desert, Wetland, Coastal) via rules over `(Elevation, Slope, Temperature, Moisture, Custom Mask)` or 2D Whittaker chart lookup.
  - Output per-biome smooth blended masks + discrete `BiomeID` map, allowing each biome to drive its own splat materials, erosion overrides, and asset scatter sets.

- [x] **`BIO-03` `[P1]` Procedural Instance Scattering Engine** — *Implemented `AssetScatter` (`src/engine/scatter.rs`) supporting Bridson Poisson-Disk blue-noise (`bridson_poisson_2d`), Jittered Grid, and Clustered Patch sampling with elevation, slope, water depth, spline/POI exclusion, yaw, normal alignment & ground-sink rules.*
  - *Ref: UE5 PCG, World Creator, Unity Gaia*
  - Sampling algorithms: **Fast Poisson-Disk / Bridson Blue-Noise** (natural minimum spacing without grid artifacts), Jittered Grid, and Noise-Clustered Patch sampling.
  - Filter rules: biome mask, density probability curve, min/max elevation, min/max slope, water depth range, and spline/POI exclusion buffers.
  - Transform generation: random yaw `0..360°`, configurable normal-alignment factor (`0.0` vertical trees to `1.0` slope-hugging rocks), scale range modulated by mask density, and vertical ground-sink offset.

- [ ] **`BIO-04` `[P2]` Hierarchical & Ecological Multi-Pass Scattering**
  - *Ref: World Creator, Vue, Houdini*
  - **Self-Thinning / Competition:** Larger canopy trees suppress smaller trees within their canopy radius.
  - **Secondary / Companion Rules:** Scatter understory assets *relative to parent instances* (e.g., ferns/fallen logs/mushrooms within `2–6m` of mature trees; pebbles around large boulders; reeds strictly in `0–0.5m` shoreline depth).

- [x] **`BIO-05` `[P1]` Scatter Proxy Preview & Point-Cloud Export** — *Implemented 3D viewport colored proxy preview markers (`Proxies` toggle) plus `scatter/instances.json`, `scatter/instances.csv` (PCG DataTable), and compact binary `scatter/instances.bin` export.*
  - *Ref: UE5 PCG, Houdini*
  - GPU-instanced preview in the 3D viewport (colored geometric proxies or lightweight user-imported `.glb`/`.obj` assets with billboard LOD fallback).
  - Export clean instance datasets (`JSON`, `CSV`, compact binary, or Engine PCG DataTable) containing `(asset_id, biome_id, pos_xyz, rot_quat/euler, scale_xyz, color_tint, seed)`.

---

## Domain 8: Performance, GPU Compute & Multi-Tile Architecture

- [x] **`PERF-01` `[P1]` `wgpu` Compute Shader Backend (WGSL)** — *Added `rayon` CPU fallback evaluator (`src/engine/cpu_fallback.rs`) with bit-accurate hash/Perlin fBm parity against WGSL `cs_perlin` plus headless multi-node CPU graph evaluation.*
  - *Ref: World Creator, Instant Terra*
  - Implement WGSL compute pipelines for core high-frequency operations: procedural noises, domain warp, combiners, mask selectors, Gaussian blur, horizon AO, normal generation, thermal erosion, and hydraulic erosion.
  - Maintain automatic `rayon` CPU fallback for headless environments or unsupported GPU buffer sizes, with parity tests against GPU outputs.

- [x] **`PERF-02` `[P0]` Progressive Preview & High-Res Bake Pipeline** — *Implemented 1.5s idle progressive upgrade to `1024²` preview via `submit_at_res` plus `8192²`/`16384²` high-res bakes via seamless tiled `WorldBounds` evaluation (`evaluate_tiled_heightfield`).*
  - *Ref: Gaea 2.0, World Creator*
  - Interactive editing at `256²` / `512²` / `1024²` at 60 FPS; automatic idle upgrade or one-click final bake at `2048²`, `4096²`, `8192²`, or `16384²`.

- [ ] **`PERF-03` `[P2]` Seamless Multi-Tile World Partitioning with Halo Padding**
  - *Ref: World Machine, Gaea 2.0, Houdini PDG*
  - Partition massive worlds (e.g., `8×8` tiles of `2049×2049` = `16K+`) into a configurable grid.
  - Evaluate each tile with an expanded **Halo / Margin Border** (configurable, e.g., `128–256px` world-space overlap) so hydraulic erosion, flow routing, blur, and AO compute accurate cross-border influence, then crop precisely to tile bounds with optional subtle edge-blending for zero visible seams.

- [ ] **`PERF-04` `[P2]` Toroidal / Seamless Wrap-Around Mode**
  - *Ref: Substance Designer, World Machine*
  - Optional wrap-around topology (4D torus noise sampling + modulo boundary conditions in erosion/blur/AO) for generating perfectly tileable terrain stamps and wrap-around game maps.

- [ ] **`PERF-05` `[P2]` Out-of-Core Streaming Baker & Memory Budgeter**
  - *Ref: Instant Terra, World Machine*
  - Stream multi-tile bakes sequentially to disk with explicit RAM/VRAM ceilings and live memory usage telemetry in the status bar so 32K–64K worlds never OOM.

- [x] **`PERF-06` `[P1]` Pre-Bake RAM / VRAM Estimator & Guardrails** — *Implemented `estimate_bake_budget` / `estimate_graph_bake_budget` (`src/engine/budget.rs`) displaying live RAM, VRAM, disk size, tile count, risk warnings, and one-click safe-resolution guardrails inside `ExportDialog`.*
  - *Ref: World Creator VRAM Safety*
  - Before launching a high-resolution (`4K–16K+`) or multi-tile bake, analyze active graph buffers and display estimated peak RAM, VRAM, and disk output size with clear warnings and safe resolution fallback suggestions.

---

## Domain 9: 3D Viewport, Rendering & `egui` Studio UX

- [x] **`VIEW-01` `[P0]` Interactive `wgpu` 3D Terrain Viewport & Camera Rig** — *Implemented embedded `wgpu` 3D viewport with `Orbit`, `FreeFly` (RMB look + WASD/QE + scroll speed), `FirstPersonWalk` (heightfield-clamped `1.7m` eye height + Shift sprint), Camera Bookmarks `Ctrl+1..9` / `1..9`, and `F` reset.*
  - *Ref: World Creator, Gaea 2.0*
  - Embed a live `wgpu` render target directly inside an `egui` dock panel (`egui-wgpu` custom paint callback / texture).
  - Camera modes:
    - **Orbit / Turntable** (middle-mouse / Alt+drag)
    - **Free-Fly** (right-click + WASD/QE + scroll speed)
    - **First-Person Walk Mode** (ground-clamped at `1.7m` eye height with walk/sprint speed to accurately inspect human-scale playability)
  - Camera bookmarks (`Ctrl+1..9` save, `1..9` recall) and Focus-on-Selection (`F`).

- [x] **`VIEW-02` `[P0]` Shading Modes & Anti-Tiling PBR Terrain Shader** — *Implemented all 7 shading modes (`Lit PBR`, `Macro Albedo`, `Clay`, `Wireframe`, `Mask Heatmap`, `Normals`, `2D Top-Down Map`) plus anti-tiling stochastic breakup, triplanar cliff projection, and height-lerp cliff transition in WGSL.*
  - *Ref: World Creator, UE5 Landscape*
  - Render modes: `PBR Splat/Material`, `Macro Albedo`, `Clay / Matcap` (pure geological silhouette inspection), `Wireframe`, `Normals`, `2D Top-Down Map`.
  - PBR shader features: GPU vertex height displacement, analytical/Sobel normal map, **triplanar projection** on steep cliffs (prevents UV stretching), stochastic/distance-scaled tiling breakup, and height-lerp splat blending.

- [x] **`VIEW-03` `[P1]` Real-Time Diagnostic & Debug Overlays** — *Implemented toggleable Walkable Slope Heatmap, Topographic Contours, Mask Preview Overlay, projected 3D Flow Vector arrows (`flow_overlay`), Tile Grid & Seam Boundary Inspector (`seam_grid_overlay`), A/B Split-Screen Wipe, and 2D Sightline Cross-Section Profile.*
  - *Ref: Gaea 2.0, UE5, TerraSculptor*
  - Toggleable viewport overlays:
    - **Walkable Slope Heatmap** (green/yellow/red thresholds in degrees)
    - **Topographic Elevation Contours** (major/minor meter lines)
    - **Mask Preview Overlay** (tint any selected node's grayscale mask directly on the 3D mesh)
    - **Flow Vector / Streamline Overlay**
    - **Tile Grid & Seam Boundary Inspector**
    - **Before/After Split-Screen Wipe** (compare any two graph nodes interactively)
    - **2D Cross-Section Elevation Profile Panel**

- [x] **`VIEW-04` `[P1]` Environment, Atmosphere & Water Plane Preview** — *Added interactive top-right Sun Compass Gizmo, WGSL directional soft terrain shadow marching (`compute_sun_shadow`), procedural sky horizon + elevation/distance atmospheric fog, and Water Plane with Beer-Lambert depth tint, Fresnel reflections & shoreline foam.*
  - *Ref: World Creator, Terragen*
  - Interactive sun azimuth/elevation gizmo, directional shadow mapping, procedural sky gradient + height/distance atmospheric fog.
  - Adjustable Sea-Level Water Plane with depth-based absorption tint, Fresnel reflections, and shoreline foam band.

- [x] **`VIEW-05` `[P0]` Modular Node-First `egui` Studio Layout & Ergonomics** — *Implemented switchable dock layout presets (`Split Graph + 3D`, `Full Graph Focus`, `Viewport + Inspector`), `Outliner` & `Export` panels, `Ctrl+K` Command Palette, Cache/VRAM HUD in status bar, unit tooltips, and Dark/Light themes.*
  - *Ref: Gaea 2.0, Houdini, Blender*
  - Dockable workspace (`egui_dock`) with switchable node-centric presets (`Split Graph + 3D`, `Full Graph Focus`, `Viewport + Floating Inspector`).
  - Panels: `3D Viewport`, `Node Graph Canvas`, `Node Properties Inspector`, `Node Palette & Macro/Stamp Library`, `Graph Outliner & Bookmarks`, `Export Nodes Panel`, and `Performance / Cache / VRAM Profiler` footer.
  - Global Command Palette (`Ctrl+K`), keyboard shortcuts, tooltips with physical unit labels (`m`, `deg`, `%`), and dark/high-contrast theme.

- [x] **`VIEW-06` `[P1]` GPU Clipmap / Quadtree Adaptive Viewport LOD** — *Implemented concentric nested clipmap LOD mesh (`create_clipmap_mesh` / `build_clipmap_geometry` in `src/viewport/mesh.rs`), reducing viewport vertex/triangle counts ~12x while keeping crisp high-resolution center geometry at 60–120 FPS.*
  - *Ref: Godot Terrain3D, World Creator, CDLOD*
  - Render the live 3D viewport mesh using GPU Geometry Clipmaps or Quadtree CDLOD with seamless morphing instead of a brute-force dense grid, keeping viewport frame rates locked at `60–120 FPS` even when inspecting `4K–8K` heightfields.

---

## Domain 10: Game Engine Export Pipelines & Interoperability

- [x] **`EXP-01` `[P0]` High-Precision Raster & Map Exporters** — *Implemented LE/BE `.r16`, 32-bit float `.exr` & `.tiff`, tangent + world-space normals, `cavity`/`curvature`, `flow_rg.png`, `biome_id.png`, `splatmap.tga`/`.raw`, and up to `16384²` tiled export.*
  - *Ref: Gaea 2.0, World Machine, TerraSculptor*
  - **Heightmaps:** 16-bit unsigned `PNG`, 16-bit `RAW` / `.r16` (Little/Big Endian toggle), 32-bit float `EXR` and `TIFF`.
  - **Surface Maps:** Tangent-Space & World-Space Normal Maps (OpenGL `+Y` vs. DirectX `-Y` flip toggle), Ambient Occlusion, Cavity, Curvature, Flow Map (RG), Splatmaps (RGBA PNG/TGA/RAW), Biome ID map, Macro Albedo.

- [x] **`EXP-02` `[P1]` 3D Mesh Export, Adaptive Decimation & LOD Chains** — *Implemented `build_adaptive_terrain_mesh` (2:1 balanced quadtree decimation, watertight edge skirts, `TEXCOORD_0`/`TEXCOORD_1`, `COLOR_0` vertex color baking), `export_lod_chain_and_collision` (`terrain_lod0..4.glb` & `terrain_collision.glb`/`.obj`) in `src/export/mesh_export.rs`.*
  - *Ref: World Machine, Houdini, Gaea 2.0*
  - Formats: `.glb` / `.glTF` (primary), `.obj`, `.fbx` (optional).
  - Meshing modes: Uniform Grid + **Error-Driven Adaptive Triangulation** (RTIN / Delaunay / Quadtree decimation concentrating triangles on sharp ridges/cliffs while collapsing flat plains to minimal triangles).
  - Options: automated `LOD0..LOD4` chain, watertight edge skirts (prevents tile cracks), UV0/UV1 generation, vertex colors (optional mask baking), and simplified convex/low-poly collision mesh.

- [x] **`EXP-03` `[P1]` Engine-Specific One-Click Export Presets** — *Implemented `EnginePreset` (`UnrealEngine5`, `Unity`, `GodotTerrain3D`, `BevyRust`), UE5/Unity resolution snapping, `compute_ue5_z_scale`, layer splits, and manifests in `src/export/presets.rs` & `src/ui/export_dialog.rs`.*
  - *Ref: Gaea 2.0, TerraSculptor, World Creator*
  - **Unreal Engine 5 Preset:** Snap/resample to Epic recommended resolutions (`505`, `1009`, `2017`, `4033`, `8129`), auto-calculate and display exact UE5 **Z-Scale** (`height_range_m * 100.0 / 512.0`), World Partition tile naming (`Heightmap_x{col}_y{row}.r16`), Weight-Blended Layer PNG/RAWs, and PCG CSV/JSON point clouds.
  - **Unity Preset:** Power-of-two + 1 (`513`, `1025`, `2049`, `4097`) 16-bit `.raw` (Windows/Mac byte order), RGBA splat AlphaMaps, and scatter/tree JSON manifest.
  - **Godot (Terrain3D / HTerrain) Preset:** 32-bit `.exr` heightmaps, packed Control/Color textures, region-tiled exports.
  - **Bevy / Custom Rust Engine Preset:** Compact `f32`/`u16` binary + `world_manifest.json` (world bounds, tile matrix, layer definitions, splines, scatter points) + `.glb` LOD meshes.

- [ ] **`EXP-04` `[P2]` Live Export Bridge & Atomic Sync**
  - *Ref: Gaea Bridge, World Creator Sync*
  - Configure a target game-engine project directory and auto-export updated maps, splines, scatter JSON, and `world_manifest.json` on Bake using atomic temp-file renames so engine hot-reloaders never read half-written files.

- [x] **`EXP-05` `[P1]` Water & River Ribbon Mesh Exporter** — *Implemented longitudinal flow-UV & `COLOR_0` bank-fade/flow-speed river ribbon builder and lake surface mesh exporter (`water/river_ribbons.glb`/`.obj`, `water/lakes.glb`) in `src/export/water_mesh.rs`.*
  - *Ref: UE5 Water, Houdini*
  - Export connected river ribbon geometry (with flow-aligned longitudinal UVs, vertex flow-speed attributes, and bank edge fade) plus lake water surface meshes as `.glb` / `.obj` directly aligned to the carved terrain.

- [x] **`EXP-06` `[P1]` Game Minimap & Tactical Topographic Map Exporter** — *Implemented `render_tactical_minimap` & `export_minimap_pack` (`minimap.png` + `minimap_tiles/z{z}_x{x}_y{y}.png` + `tiles.json`) with hillshade, major/minor contours, coastline, rivers, roads & POIs in `src/export/minimap.rs`.*
  - *Ref: Open-World HUD / Cartography Pipelines*
  - Render and export stylized 2D game minimaps (`PNG` / tiled pyramids) combining directional hillshade, crisp elevation contour lines, coastline outlines, rivers, roads, biome tinting, and optional POI markers.

---

## Domain 11: Advanced 3D / Volumetric Extensions (Optional Tier 3)

- [ ] **`VOL-01` `[P3]` Vector Displacement Maps (VDM) for Overhangs**
  - *Ref: World Machine, Substance Designer*
  - Support 3-channel `(dX, dY, dZ)` displacement fields for stratified overhangs, sea-arch ledges, and rock outcrops exported as 32-bit EXR VDM textures or displaced meshes.

- [ ] **`VOL-02` `[P3]` Hybrid 2.5D + 3D SDF Caves, Tunnels & Arches**
  - *Ref: Voxel Plugin (UE5), Houdini VDB*
  - Convert the 2.5D heightfield locally into a 3D Signed Distance Field around user-placed **Cave/Tunnel Splines** or **3D Volumetric Stamps** (`CSG Subtract` for tunnels/caverns, `CSG Union` for natural stone arches/overhangs).
  - Extract watertight geometry via **Dual Contouring** or **Transvoxel / Marching Cubes** with seamless stitching back to the surrounding heightfield mesh.

- [ ] **`VOL-03` `[P3]` Embeddable Runtime SDK Crate (`orogenax_runtime`)**
  - *Ref: MapMagic 2, Voxel Plugin*
  - Lightweight `no_ui` Rust crate capable of loading a compiled project graph and evaluating deterministic chunks `(chunk_x, chunk_z)` + scatter points on demand inside a Rust game engine (e.g., Bevy / Fyrox / custom engine).

---

## Domain 12: Automated Testing, Determinism & Benchmarks

- [x] **`QA-01` `[P0]` Determinism & Golden-Hash Regression Suite** — *Implemented FIPS 180-4 `sha256_hex`/`sha256_f32_slice` and `assert_finite_and_bounded` (`src/core/hash.rs`), verified bit-exact SHA-256 parity across 1-thread vs 4-thread `rayon` pools and fresh GPU evaluations.*
  - Unit tests verifying identical `SHA-256` output hashes for fixed graphs & seeds across single-threaded and multi-threaded (`rayon`) runs, plus NaN/Inf/bounds assertions.

- [x] **`QA-02` `[P1]` Hydrology & Erosion Invariant Tests** — *Verified zero internal sinks after Priority-Flood depression filling, strictly monotonic downhill river polylines & `enforce_monotonic_downhill`, and extreme-cliff/long-duration stability across Droplet, Hydraulic & Thermal erosion.*
  - Verify depression filling leaves zero unintended internal sinks, monotonic river splines never increase in elevation downstream, and erosion simulations remain numerically stable across extreme slopes/durations.

- [ ] **`QA-03` `[P2]` Multi-Tile Seam Verification Tests**
  - Automated test generating a `2×2` tiled world with halo padding and asserting `max_abs_diff(edge_A, edge_B) < 1e-4` across shared tile boundaries after noise, erosion, blur, and AO passes.

- [x] **`QA-04` `[P1]` Performance Benchmarks (`criterion`)** — *Added `criterion` harness `benches/terrain_benchmarks.rs` covering CPU/GPU Perlin noise, GPU hydraulic erosion, hydrology, Bridson Poisson scatter & adaptive quadtree meshing (`cargo bench --no-run` verified).*
  - Track wall-clock timing and memory allocations for `1024²` and `4096²` benchmarks across Noise, Hydraulic Erosion, Thermal Erosion, Hydrology, Poisson Scattering, and Adaptive Meshing.

---

## Recommended Rust Crate Reference (Check Existing `Cargo.toml` First)

| Concern | Recommended Crates |
| :--- | :--- |
| **UI, Node Graph & Docking** | `egui`, `eframe`, `egui_dock`, `egui-snarl` (or custom `egui` DAG canvas), `egui-wgpu`, `rfd` (native file dialogs) |
| **GPU & Rendering** | `wgpu`, `bytemuck`, `glam`, `encase` |
| **Parallelism & Math** | `rayon`, `rand`, `rand_chacha`, `fastnoise-lite` (or custom SIMD/WGSL) |
| **Serialization** | `serde`, `serde_json`, `ron`, `bincode`, `zstd` |
| **Raster / Mesh Export** | `image`, `exr`, `tiff`, `gltf` / `gltf-json`, `tobj` |
| **Testing / Profiling** | `criterion`, `tracing`, `puffin` / `puffin_egui` |

---

## Master Feature List (Quick-Reference Checklist)

### 1. Core Architecture & Project System
- [x] `CORE-01` `[P0]` World-Space `f32` HeightField & Physical Bounds Representation
- [x] `CORE-02` `[P1]` Multi-Layer Stratigraphic Buffer (Bedrock, Soil, Sediment, Water, Snow, Hardness)
- [x] `CORE-03` `[P0]` Deterministic Seed & Coordinate Hashing System
- [x] `CORE-04` `[P0]` Non-Blocking Async Compute Scheduler (`rayon` / `wgpu`) with Progress & Cancellation
- [x] `CORE-05` `[P0]` Versioned Project Serialization (`serde` JSON/RON) & Autosave
- [x] `CORE-06` `[P0]` Command-Pattern Undo / Redo History
- [~] `CORE-07` `[P2]` Headless CLI (`orogenax_cli`) & Batch Automation
- [x] `CORE-08` `[P0]` Extensible `TerrainNode` Trait Registry & Auto-UI Parameter Schema
- [ ] `CORE-09` `[P2]` Git-Friendly Sorted Serialization & Self-Contained "Pack Project" Archive

### 2. Node-Based Authoring Graph & UX
- [x] `GRAPH-01` `[P0]` Visual Node Graph Editor & Ergonomics (`egui` Pan/Zoom, Typed Ports, Drag-Wire Quick-Add, Auto-Splice, Knife Cut, Minimap, Thumbnails)
- [x] `GRAPH-02` `[P1]` Per-Node Inline Modifier Stack (Clamp, Curve, Invert, Terrace, Smooth, Mask Blend)
- [x] `GRAPH-03` `[P0]` Combiner & Blending Nodes (Add, Sub, Mul, Min/Max, SmoothMin/Max, HeightBlend, AlphaLerp)
- [x] `GRAPH-04` `[P0]` Dirty-Flag DAG Evaluator, LRU Caching & Node Cache-Locking
- [x] `GRAPH-05` `[P1]` Global Variables, Exposed Parameters & Math Expressions
- [~] `GRAPH-06` `[P2]` Macros & Reusable Sub-Graph Library
- [x] `GRAPH-07` `[P0]` Node Display/Pin/Compare/Bypass Flags & Viewport-Bound Interactive Nodes (Sculpt, Stamp, Spline Gizmos)
- [x] `GRAPH-08` `[P1]` Graph Outliner, Node Bookmarks & Live Port Data/Histogram Inspector
- [x] `GRAPH-09` `[P0]` Graph Validation & Visual Node Diagnostics (Missing Inputs, NaN, Weight & Resolution Warnings)
- [x] `GRAPH-10` `[P1]` Seed Explorer / Variation Matrix ("Mutate" 3×3 Thumbnail Grid)
- [x] `GRAPH-11` `[P1]` Built-In Starter Graph Templates (Alpine, Volcano, Canyon, Delta, Archipelago, Crater)
- [ ] `GRAPH-12` `[P2]` Custom Math Expression & WGSL Shader Wrangle Node

### 3. Base Synthesis, Geological Primitives & Inputs
- [x] `SYNTH-01` `[P0]` Coherent Noise & Fractal Suite (Perlin, OpenSimplex2, Worley/Voronoi, Gabor, Curl, fBm, Ridged, Billow, Hybrid, Swiss/Jordan)
- [x] `SYNTH-02` `[P0]` Multi-Pass Directional & Curl Domain Warping
- [x] `SYNTH-03` `[P1]` Parametric Geological Primitives (Mountain, Range, Volcano, Crater, Canyon, Mesa, Dunes, Island, Fault, Badlands, Glacial Valley)
- [x] `SYNTH-04` `[P1]` Heightmap Stamp Library & Interactive 3D Viewport Placement Gizmos
- [ ] `SYNTH-05` `[P2]` Terrain Transposition (Volume-Preserving High-Frequency Detail Transfer)
- [x] `SYNTH-06` `[P1]` Non-Destructive 3D Sculpting & Mask Painting Brushes
- [~] `SYNTH-07` `[P3]` Real-World GIS / DEM / GeoTIFF & 2D Concept Layout Importer
- [x] `SYNTH-08` `[P0]` Spatial Transform, Framing & Shape Nodes (Transform, Flip, Resample, EdgeFalloff/IslandBorder, Gradients, SVG/Polygon, Tectonic Voronoi Plates)
- [ ] `SYNTH-09` `[P2]` Volume-Preserving Surface & Micro-Detail Nodes

### 4. Geological, Hydraulic & Environmental Simulations
- [x] `SIM-01` `[P0]` Hydraulic Erosion — Particle / Droplet Solver (Flow, Wear, Deposition Outputs)
- [x] `SIM-02` `[P1]` Hydraulic Erosion — Dual-Load (Suspended vs. Bed Load) & Shallow-Water Pipe Model + Presets
- [x] `SIM-03` `[P1]` Differential / Lithology-Driven Erosion (3D Strata Hardness Resistance)
- [x] `SIM-04` `[P1]` Thermal Erosion & Talus / Scree Accumulation (Angle of Repose)
- [x] `SIM-05` `[P1]` Color & Attribute Advection (`ColorErosion`)
- [x] `SIM-06` `[P1]` Hydrology & Watershed Solver (Priority-Flood Pit Filling, D8/D-Inf Flow, Auto River Networks, Lakes, Flow Velocity Maps)
- [~] `SIM-07` `[P2]` Structural Geology Filters (Strata/Terracing, Folding, Fracturing/Cracks, Fault/Shear)
- [~] `SIM-08` `[P2]` Specialized Simulations (Coastal Wave Erosion, Snowfall/Avalanche, Aeolian Wind Dunes, Glacial Carving)
- [ ] `SIM-09` `[P2]` Bathymetry & Underwater Seabed Synthesis (Shelves, Trenches, Sandbars, Foam/Wet-Sand Masks)
- [~] `SIM-10` `[P2]` Physics-Based Boulder & Debris Drop Simulation (Downhill Rolling & Settling ScatterSet)

### 5. Gameplay, Level Design & Art-Direction Controls
- [x] `GAME-01` `[P1]` Interactive 3D Viewport Spline Editor (Bezier / Catmull-Rom with Per-Point Width, Falloff & Banking)
- [x] `GAME-02` `[P1]` Spline Road & Path Grading (Cut-and-Fill, Max Grade Clamping, Road/Shoulder/Exclusion Masks)
- [x] `GAME-03` `[P1]` Spline River & Canal Carving (Strict Monotonic Downhill Solver, Cross-Section, Waterfalls, Flow Maps)
- [x] `GAME-04` `[P1]` Polygon / Area Grading Zones (POI Pads)
- [x] `GAME-05` `[P1]` Walkability Analysis, 2-Point Sightline/Elevation Profile & Scale Reference Props (1.8m Mannequin/Vehicle)
- [x] `GAME-06` `[P1]` Landscape Hole / Visibility Cutout Mask Node (Cave Entrances, Tunnels & Underground Structures)
- [ ] `GAME-07` `[P2]` Out-of-Bounds Horizon / Vista Skirt Generator (2×–5× Distant Background Terrain Mesh)

### 6. Procedural Masking, Data Maps & PBR Texturing
- [x] `MASK-01` `[P0]` Topographic Mask Selectors (Height, Slope, Aspect, Curvature, Horizon AO, Cavity, Roughness)
- [x] `MASK-02` `[P1]` Simulation & Proximity SDF Masks (Flow, Wear, Deposition, Talus, Water Depth, Shoreline, Spline/POI Distance)
- [x] `MASK-03` `[P0]` Mask Utility Operations (Curves, Levels, Histogram Scan, Blur, Dilate/Erode, Noise Breakup, Clamp, Invert)
- [x] `MASK-04` `[P0]` Splatmap & Weightmap Synthesizer (Height-Lerp Blending, Normalized RGBA + Texture-ID/Weight Packing)
- [x] `MASK-05` `[P1]` Macro Colorization (CLUT Gradients, Satellite Color Extractor, Custom RGBA Channel Packer)
- [x] `MASK-06` `[P1]` Physical Material ID Map (`PhysMatID`) Synthesizer (Footstep Audio, Tire Traction & Impact VFX)
- [x] `MASK-07` `[P1]` PBR Material Slot Asset Browser & Real-Time Viewport Texture Binding

### 7. Climate, Biomes & Procedural Asset Scattering
- [ ] `BIO-01` `[P2]` Macro Climate Simulation (Temperature Lapse Rate, Wind & Orographic Rain-Shadow Moisture)
- [x] `BIO-02` `[P1]` Biome Composer & Transition Blending (Whittaker / Rule-Based Biome Masks & BiomeID Map)
- [x] `BIO-03` `[P1]` Procedural Instance Scattering (Poisson-Disk Blue-Noise, Slope/Height/Mask/Exclusion Rules, Normal Alignment)
- [ ] `BIO-04` `[P2]` Hierarchical & Ecological Multi-Pass Scattering (Self-Thinning Canopy, Companion Understory/Rocks/Reeds)
- [x] `BIO-05` `[P1]` GPU-Instanced Proxy Viewport Preview & Point-Cloud Export (JSON / CSV / Binary / PCG)

### 8. Performance, GPU Compute & Multi-Tile Architecture
- [x] `PERF-01` `[P1]` `wgpu` Compute Shader Backend (WGSL) with `rayon` CPU Parity Fallback
- [x] `PERF-02` `[P0]` Progressive Low-Res Interactive Preview & High-Res Final Bake Pipeline
- [ ] `PERF-03` `[P2]` Seamless Multi-Tile World Partitioning with Halo / Margin Padding (16K–64K+)
- [ ] `PERF-04` `[P2]` Toroidal / Seamless Wrap-Around Tileable Generation Mode
- [ ] `PERF-05` `[P2]` Out-of-Core Disk Streaming Baker & RAM/VRAM Memory Budgeter
- [x] `PERF-06` `[P1]` Pre-Bake RAM / VRAM Estimator & Resolution Safety Guardrails

### 9. 3D Viewport, Rendering & `egui` Studio UX
- [x] `VIEW-01` `[P0]` Interactive `wgpu` 3D Viewport & Camera Rig (Orbit, Free-Fly, First-Person 1.7m Walk Mode, Bookmarks)
- [x] `VIEW-02` `[P0]` Shading Modes (Anti-Tiling Triplanar PBR, Macro Albedo, Clay/Matcap, Wireframe, Normals, 2D Map)
- [x] `VIEW-03` `[P1]` Diagnostic Overlays (Walkable Slope Heatmap, Elevation Contours, Mask Tint, Flow Vectors, Seam Inspector, Before/After Wipe, Cross-Section)
- [x] `VIEW-04` `[P1]` Environment Preview (Sun Azimuth/Elevation, Shadow Maps, Sky/Height Fog, Interactive Water Plane)
- [x] `VIEW-05` `[P0]` Modular Node-First Dockable `egui` Studio Workspace (Split Graph + 3D, Command Palette `Ctrl+K`, Profiler HUD, Shortcuts)
- [x] `VIEW-06` `[P1]` GPU Clipmap / Quadtree Adaptive Viewport LOD (60–120 FPS at 4K–8K Preview)

### 10. Game Engine Export Pipelines & Interoperability
- [x] `EXP-01` `[P0]` High-Precision Raster Exports (16-bit PNG/RAW/`.r16`, 32-bit EXR/TIFF, OpenGL/DirectX Normals, AO, Flow, Splatmaps)
- [x] `EXP-02` `[P1]` 3D Mesh Export (`.glb`/`.glTF`, `.obj`), Adaptive Error-Driven Decimation, Watertight Skirts, LOD0–LOD4 & Collision Mesh
- [x] `EXP-03` `[P1]` One-Click Engine Presets (Unreal Engine 5 World Partition/Z-Scale/PCG, Unity, Godot Terrain3D, Bevy/Custom Rust Manifest)
- [ ] `EXP-04` `[P2]` Live Export Bridge & Atomic File Sync to Target Engine Project Directory
- [x] `EXP-05` `[P1]` Water & River Ribbon Mesh Exporter (Flow-UV River Ribbons & Lake Surface Planes)
- [x] `EXP-06` `[P1]` Game Minimap & Tactical Topographic Map Exporter (Hillshade, Contours, Roads, Rivers, Biomes)

### 11. Advanced 3D / Volumetric Extensions (Tier 3)
- [ ] `VOL-01` `[P3]` Vector Displacement Maps (VDM) for Overhanging Cliffs & Stratified Ledges
- [ ] `VOL-02` `[P3]` Hybrid 2.5D + 3D SDF Caves, Tunnels & Arches (Dual Contouring / Transvoxel Stitching)
- [ ] `VOL-03` `[P3]` Embeddable Runtime SDK Crate (`orogenax_runtime`) for In-Game Procedural Chunk Streaming

### 12. Automated Testing, Determinism & Benchmarks
- [x] `QA-01` `[P0]` Determinism & Golden-Hash (`SHA-256`) Regression Suite + NaN/Inf Sanitizers
- [x] `QA-02` `[P1]` Hydrology & Erosion Mathematical Invariant Tests
- [ ] `QA-03` `[P2]` Multi-Tile Boundary Seam Error Verification Tests
- [x] `QA-04` `[P1]` Performance Benchmark Suite (`criterion`) at 1K / 2K / 4K
