# MatGen — Master Implementation Plan

**MatGen** is a native desktop 3D procedural terrain generation studio for game development inspired by QuadSpinner Gaea, built in pure native Rust with single-source WGSL compute shaders, an interactive node graph, a live 3D PBR viewport, and Universal Game Pack exports.

---

## Tech Stack

| Crate | Version | Role |
|---|---|---|
| `eframe` | `0.37.0` (`wgpu`) | Native windowing, `egui 0.37` UI, shared `wgpu 30.0` device/queue |
| `egui-snarl` | `0.13.0` (`serde`) | Node graph canvas, typed pins, pan/zoom, context menus |
| `wgpu` | `30.0` | WGSL compute shaders (all terrain nodes) + offscreen 3D PBR viewport |
| `glam` | `0.34` | Orbit camera & 3D projection math |
| `bytemuck` | `1.25` (`derive`) | `#[repr(C)]` uniform/vertex buffer casting |
| `image` | `0.25` (`png`) | Lossless 16-bit grayscale PNG (`Luma<u16>`) & 8-bit RGB/RGBA PNGs |
| `rfd` | `0.18` | Native Windows open/save & export folder picker dialogs |
| `serde` / `serde_json` | `1.0` | Project save/load (`.tgraph.json`), glTF JSON chunk, `metadata.json` |
| `pollster` | `1.0` | Synchronous GPU staging readback for Export & headless tests |

---

## Phase 1 — Core Studio, GPU Engine & Universal Export (MVP)

### Architecture
- **Single-Source WGSL Compute:** Every node executes as a WGSL compute shader on `wgpu::Device`. Heightfields and masks use `array<f32>` (`4 B/px`); Color/Splat grids pack RGBA8 into `array<u32>` via `pack4x8unorm`/`unpack4x8unorm` (`4 B/px`).
- **Zero-Copy 3D Preview:** Evaluated GPU buffers bind directly into the offscreen `Depth32Float` 3D terrain vertex/fragment shaders. CPU readback only runs on Export, 2D inspector thumbnail refresh, or headless tests.
- **Content-Addressed GPU Cache:** Topological DAG evaluation hashes `(node_params, resolution, upstream_hashes)` per node so unchanged upstream subgraphs reuse cached GPU buffers.
- **Future-Proof Hooks:** Compute uniforms include `EvalContext { resolution, world_origin, world_extent }` and `GraphDoc` wraps serializable graph state cleanly so Phases 2–5 drop in without rewrites.

### Node Library (21 Nodes + 3 Starter Presets)
Typed sockets: **Heightfield** (Cyan, `f32`), **Mask** (Amber, `f32`, cross-connectable with Heightfield), **Color** (Rose, packed RGBA8).
1. **Primitives (6):** `Perlin`, `Ridged`, `Voronoi` (`F1` / `F2MinusF1` / `SmoothF1`), `Mountain`, `Crater`, `Gradient` (`Linear` / `Radial` / `Cone` / `Plateau`).
2. **Modifiers & Warps (6):** `Combine` (`Add`/`Subtract`/`Multiply`/`Max`/`Min`/`Screen`/`Overlay`/`Blend` + optional Mask), `Warp`, `Terrace`, `Clamp` (remap/normalize/invert/bias/gain), `Blur` (separable Gaussian), `Transform` (scale/rotate/offset/tile).
3. **Erosion Simulations (2):**
   - `HydraulicErosion` — GPU Mei et al. (2007) shallow-water pipe model -> outputs `Height`, `Flow`, `Wear`, `Deposition`.
   - `ThermalErosion` — 8-neighbor talus-angle rockfall relaxation -> outputs `Height`, `Talus`.
4. **Data & Masks (4):** `SlopeMask`, `HeightMask`, `CurvatureMask`, `AmbientOcclusion`.
5. **Color & Texturing (2):** `ColorRamp` (up to 8 stops + *Alpine*, *Desert Canyon*, *Volcanic*, *Tundra*, *Coastal* presets), `ColorBlend`.
6. **Output (1):** `Output` (`Height`, `Color`, `MaskR`, `MaskG`, `MaskB`, `MaskA`).

**Starter Presets:** *Alpine Peaks*, *Eroded Canyon*, *Volcanic Crater*.

### Studio UI & Export
- **3D PBR Viewport:** `Lit PBR`, `Clay`, `Mask Heatmap`, `Normals`, Sun azimuth/elevation, Height scale, Water plane toggle & level, `fwidth` topographic contour lines, Orbit/Pan/Zoom + `F` reset, pin preview to any node/output pin.
- **Node Graph (`egui-snarl`):** Category-colored headers, cycle detection, `Space`/`Tab` Quick-Add Search Palette with Gaea shortcodes.
- **Inspector:** Dynamic parameter widgets, interactive `ColorRamp` editor, live `128x128` 2D preview + min/max elevation stats.
- **Universal Game Pack Export:** `heightmap.png` (16-bit `Luma<u16>`), `heightmap.r16` (16-bit LE RAW), `normal.png` (OpenGL Y+ / DirectX Y-), `albedo.png`, `splatmap.png` (RGBA), `masks/*.png`, `terrain.obj`, `terrain.glb` (binary glTF 2.0), `metadata.json`.

### File Layout
```text
f:\CodingProjects\MatGen\
├── PLAN.md
├── preview\ui_preview.html
├── Cargo.toml
├── src\
│   ├── lib.rs, main.rs, app.rs
│   ├── graph\      (mod.rs, node.rs, presets.rs, viewer.rs)
│   ├── engine\     (mod.rs, buffers.rs, uniforms.rs)
│   ├── shaders\    (common.wgsl, primitives.wgsl, filters.wgsl, erosion.wgsl, data_color.wgsl, terrain_render.wgsl)
│   ├── viewport\   (mod.rs, camera.rs, mesh.rs)
│   ├── ui\         (mod.rs, inspector.rs, viewport_bar.rs, export_dialog.rs)
│   └── export\     (mod.rs, heightmap.rs, mesh_export.rs)
└── tests\
    └── engine_export_tests.rs
```

---

## Phase 2 — Pro Graph Workflow & External Imports
- **Undo / Redo Stack:** Snapshot/command ring buffer on `GraphDoc` (`Ctrl+Z` / `Ctrl+Y`, slider drag coalescing).
- **Portals & Multi-Tab Subgraphs:** Named `PortalOut` / `PortalIn` wireless connectors + tabbed sheets.
- **Custom Macro / Group Nodes:** Collapse selected subgraph into reusable parameterized `.tmacro.json` node.
- **External Import Node:** `FileInput` loading 16-bit PNG, `.r16`, and 8-bit bitmaps/masks onto GPU.

## Phase 3 — Interactive Sculpting & Splines
- **Height & Mask Paint Brushes:** `Sculpt` / `MaskPaint` nodes backed by GPU `R32F` delta textures; raycast 3D viewport strokes (Raise, Lower, Smooth, Flatten, Pinch, Erase).
- **Spline Roads & Rivers:** Editable Bezier splines in 3D/2D viewport outputting distance fields, carved beds, embankments, and masks.

## Phase 4 — Advanced Natural Simulations & Scatter
- **ColorErosion:** Advect `RGBA` color buffers inside the Mei hydraulic solver for mineral/sediment streaks.
- **Rivers & Lakes Solvers:** Priority-flood depression fill (`Lakes` depth/surface) + steepest-descent drainage accumulation (`Rivers` network/carving).
- **Snowfield & Glacier:** Slope/altitude snow drift accumulation + directional viscous ice-flow valley carving.
- **Debris & Rock Scatter:** Slope/curvature/talus Poisson-disk instancer generating embedded detail + GPU/CPU point clouds (`pos`, `normal`, `scale`, `rot`, `id`).

## Phase 5 — Tiled Worlds, Point Clouds & Engine Bridges
- **Multi-Tile World Streaming & Tiled Builds:** `N×N` grid builds (e.g. `4×4` 4K) with gutter/apron overlap blending for seamless cross-tile erosion/blur + tile minimap.
- **Point-Cloud Export:** `.ply`, `.csv`, `.json`, and Unreal PCG/DataTable scatter exports.
- **Engine Bridges & Headless CLI:** `matgen --headless build` CLI + Unreal Python/PCG importer, Unity C# Editor importer, and Houdini SOP bridge.

---

## Built-in MCP Server & Live Control Bridge

- **Stdio MCP Server (`matgen --mcp`):** Zero-dependency JSON-RPC 2.0 server over stdin/stdout supporting headless evaluation, graph editing (`matgen_status`, `matgen_load_preset`, `matgen_list_nodes`, `matgen_add_node`, `matgen_connect`, `matgen_delete_node`, `matgen_select_node`, `matgen_set_param`, `matgen_evaluate`, `matgen_render_viewport`, `matgen_export_pack`, `matgen_undo_redo`), and offscreen `wgpu` PNG viewport rendering.
- **Live GUI Control Server (`matgen --control-port 7842`):** Exposes `GET /health` and `POST /rpc` on `127.0.0.1:<PORT>` inside the running studio window. Running `matgen --mcp --control-port 7842` proxies MCP tool calls directly to the live UI session.
- **Client Registration Example:**
  ```json
  {
    "mcpServers": {
      "matgen": {
        "command": "F:/CodingProjects/MatGen/target/release/matgen.exe",
        "args": ["--mcp"]
      }
    }
  }
  ```
