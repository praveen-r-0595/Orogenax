# Orogenax

Orogenax is a Procedural terrain generator built for game development, designed to author, inspect, and export game-ready landscapes, heightmaps, splatmaps, and 3D meshes. The current application binary is named `matgen`.

Designed for real-time engine pipelines (such as Unreal Engine, Unity, and Godot), the studio combines a non-destructive typed node graph, GPU-accelerated WGSL compute evaluation, a live 3D PBR viewport, and a universal game-pack exporter. It is built with `egui`, `egui-snarl`, `wgpu`, and WGSL compute shaders.

## Current Capabilities

- **Non-Destructive Terrain Graph:** Typed node graph built on `egui-snarl` with cycle detection, reusable node macros, starter terrain presets, JSON project serialization, and full undo/redo history.
- **GPU-Accelerated Terrain Generation:** Compute-shader-driven synthesis pipeline powered by `wgpu` and WGSL shaders covering terrain primitives, modifiers, masks, erosion, and color nodes.
- **Interactive Viewport & World Editing:** Real-time 3D PBR viewport with custom camera controls, raycasting, and mesh generation alongside a 2D preview, supporting direct terrain sculpting, spline-based shaping, and node-graph workflows.
- **Game Engine Export Pipeline:** Universal game-pack exporter producing game-ready heightmaps, normal maps, albedo textures, splatmaps, and masks alongside OBJ and glTF 3D meshes.
- **Automation & Remote Control:** Built-in Model Context Protocol (MCP) JSON-RPC server over `stdio` and a live control RPC bridge for external scripting and tool integration.
- **Headless Testing:** Automated integration suite covering graph serialization, GPU compute evaluation, export behavior, MCP requests, and headless `egui` UI interactions.

The detailed feature specification and implementation roadmap are maintained in [FEATURES.md](FEATURES.md) and [PLAN.md](PLAN.md).

## Architecture Overview

Orogenax separates terrain generation, GPU execution, viewport rendering, and game-asset export into distinct modules:

| Subsystem | Module | Responsibility |
| :--- | :--- | :--- |
| **Studio UI** | `src/app.rs`, `src/ui/` | Docked desktop interface, custom theme, property inspector, node library, window chrome, and export dialog. |
| **Node Graph** | `src/graph/` | Terrain node definitions, cycle validation, starter presets, macro encapsulation, undo/redo command history, and `egui-snarl` viewer. |
| **Compute Engine** | `src/engine/`, `src/shaders/` | `wgpu` device/queue management, GPU storage buffers, uniform bindings, sculpting passes, and WGSL terrain compute shaders. |
| **3D Viewport** | `src/viewport/`, `src/shaders/` | Interactive camera controller, viewport raycasting, terrain mesh generation, and WGSL PBR terrain rendering. |
| **Game Export** | `src/export/` | Game-ready texture map generation (heightmap, normal, albedo, splatmap, mask), 3D mesh serialization (OBJ, glTF), and packaged game-pack exports. |
| **Control & MCP** | `src/mcp/` | JSON-RPC MCP server (`stdio`) and live control RPC bridge for programmatic graph and viewport manipulation. |

## Requirements

- A recent Rust toolchain with **Rust 2024 edition** support
- A GPU and graphics driver supported by `wgpu` (Vulkan, DirectX 12, Metal, or WebGPU)
- Windows, Linux, or macOS for the native desktop application

## Build and Run

Build and launch the optimized release binary:

```powershell
cargo build --release
cargo run --release
```

The release executable is written to `target\release\matgen.exe` on Windows (and `target/release/matgen` on Linux/macOS).

## Command-Line Modes

Run the MCP JSON-RPC server over standard input/output for headless tool or pipeline integration:

```powershell
cargo run --release -- --mcp
```

Expose the live control RPC server on a local port while running the desktop studio:

```powershell
cargo run --release -- --control-port 7842
```

Display all available CLI arguments and flags:

```powershell
cargo run --release -- --help
```

## Testing

Run the complete test suite:

```powershell
cargo test
```

The test suite (`tests/`) validates:
- Graph topology, cycle detection, macros, and JSON serialization
- GPU compute shader evaluation and buffer readback
- Heightmap, splatmap, texture map, OBJ, glTF, and game-pack export outputs
- MCP JSON-RPC request/response handling
- Headless `egui` UI interactions

*Note: GPU tests require a compatible hardware or software `wgpu` adapter capable of headless execution.*

## Project Layout

```text
src/
  app.rs         Desktop application and docked studio UI
  engine/        wgpu compute engine, buffers, uniforms, and sculpting
  export/        Heightmap, mesh, and game-pack export
  graph/         Node definitions, presets, history, macros, and graph viewer
  mcp/           MCP server and live control bridge
  shaders/       WGSL compute and terrain-render shaders
  ui/            Theme, inspector, library, chrome, and export dialog
  viewport/      Camera, raycasting, mesh, and renderer
tests/           Headless graph, GPU, UI, MCP, and export tests
preview/         Standalone UI preview
```

## License

Open source under the [Apache License 2.0](LICENSE) — anyone can freely use, modify, and distribute this software.
