use std::sync::Arc;

use eframe::egui;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};

fn parse_args() -> Result<(bool, Option<u16>), String> {
    let mut mcp_mode = false;
    let mut control_port: Option<u16> = None;
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "--mcp" {
            mcp_mode = true;
        } else if arg == "--control-port" {
            let val = args
                .next()
                .ok_or_else(|| "--control-port requires a port number".to_string())?;
            let port = val
                .parse::<u16>()
                .map_err(|_| format!("Invalid --control-port '{val}'"))?;
            control_port = Some(port);
        } else if let Some(val) = arg.strip_prefix("--control-port=") {
            let port = val
                .parse::<u16>()
                .map_err(|_| format!("Invalid --control-port '{val}'"))?;
            control_port = Some(port);
        } else if arg == "--help" || arg == "-h" {
            println!("Orogenax — Procedural 3D Terrain Studio");
            println!("Usage: orogenax [--mcp] [--control-port <PORT>]");
            println!("  --mcp                 Run MCP JSON-RPC 2.0 server over stdio");
            println!("  --control-port <PORT> Expose live HTTP control RPC (or proxy target for --mcp)");
            std::process::exit(0);
        } else {
            return Err(format!("Unknown argument '{arg}' (try --help)"));
        }
    }
    Ok((mcp_mode, control_port))
}

fn main() -> eframe::Result<()> {
    let (mcp_mode, control_port) = match parse_args() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("orogenax: {e}");
            std::process::exit(2);
        }
    };

    if mcp_mode {
        if let Err(e) = orogenax::mcp::run_mcp_stdio(control_port) {
            eprintln!("orogenax --mcp error: {e}");
            std::process::exit(1);
        }
        return Ok(());
    }

    let control_bridge = match control_port {
        Some(port) => match orogenax::mcp::start_control_server(port) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("orogenax --control-port error: {e}");
                std::process::exit(1);
            }
        },
        None => None,
    };

    let mut wgpu_options = WgpuConfiguration::default();
    if let WgpuSetup::CreateNew(mut create_new) = wgpu_options.wgpu_setup {
        create_new.device_descriptor = Arc::new(|adapter| {
            let adapter_limits = adapter.limits();
            let mut limits = wgpu::Limits::default();
            let cap = 512 * 1024 * 1024;
            limits.max_storage_buffer_binding_size =
                adapter_limits.max_storage_buffer_binding_size.min(cap);
            limits.max_buffer_size = adapter_limits.max_buffer_size.min(cap as u64);
            limits.max_storage_buffers_per_shader_stage =
                adapter_limits.max_storage_buffers_per_shader_stage.min(10);
            wgpu::DeviceDescriptor {
                label: Some("matgen-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            }
        });
        wgpu_options.wgpu_setup = WgpuSetup::CreateNew(create_new);
    } else {
        wgpu_options.wgpu_setup = WgpuSetup::CreateNew(WgpuSetupCreateNew {
            device_descriptor: Arc::new(|adapter| {
                let adapter_limits = adapter.limits();
                let mut limits = wgpu::Limits::default();
                let cap = 512 * 1024 * 1024;
                limits.max_storage_buffer_binding_size =
                    adapter_limits.max_storage_buffer_binding_size.min(cap);
                limits.max_buffer_size = adapter_limits.max_buffer_size.min(cap as u64);
                limits.max_storage_buffers_per_shader_stage =
                    adapter_limits.max_storage_buffers_per_shader_stage.min(10);
                wgpu::DeviceDescriptor {
                    label: Some("matgen-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                }
            }),
            ..WgpuSetupCreateNew::without_display_handle()
        });
    }

    let prefs = orogenax::core::AppPreferences::load_default();
    let win_w = prefs.window_size[0].clamp(960.0, 3840.0);
    let win_h = prefs.window_size[1].clamp(640.0, 2160.0);
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Orogenax — Procedural 3D Terrain Studio")
        .with_decorations(false)
        .with_inner_size([win_w, win_h])
        .with_min_inner_size([960.0, 640.0]);
    if prefs.window_fullscreen {
        viewport = viewport.with_fullscreen(true);
    } else if prefs.window_maximized {
        viewport = viewport.with_maximized(true);
    }
    if let Some(icon) = orogenax::ui::icons::app_icon_data() {
        viewport = viewport.with_icon(icon);
    }

    let native_options = eframe::NativeOptions {
        viewport,
        wgpu_options,
        ..Default::default()
    };

    eframe::run_native(
        "Orogenax",
        native_options,
        Box::new(move |cc| {
            Ok(Box::new(orogenax::app::MatGenApp::new_with_control(
                cc,
                control_bridge,
            )))
        }),
    )
}
