use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=assets/orogenax.svg");

    #[cfg(target_os = "windows")]
    {
        if let Err(e) = embed_windows_icon() {
            println!("cargo:warning=Failed to embed Windows .exe icon: {e}");
        }
    }
}

#[cfg(target_os = "windows")]
fn embed_windows_icon() -> Result<(), Box<dyn std::error::Error>> {
    let svg_bytes = std::fs::read("assets/orogenax.svg")?;
    let opts = resvg::usvg::Options::default();
    let tree = resvg::usvg::Tree::from_data(&svg_bytes, &opts)?;
    let tree_size = tree.size();

    let sizes: &[u32] = &[16, 32, 48, 64, 256];
    let mut pngs: Vec<(u32, Vec<u8>)> = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        let mut pixmap = resvg::tiny_skia::Pixmap::new(sz, sz)
            .ok_or_else(|| format!("Failed to allocate {sz}x{sz} icon pixmap"))?;
        let sx = sz as f32 / tree_size.width().max(1e-3);
        let sy = sz as f32 / tree_size.height().max(1e-3);
        let transform = resvg::tiny_skia::Transform::from_scale(sx, sy);
        resvg::render(&tree, transform, &mut pixmap.as_mut());
        pngs.push((sz, pixmap.encode_png()?));
    }

    // Build PNG-in-ICO container (Vista+ standard supported by Windows Explorer & taskbar)
    let count = pngs.len() as u16;
    let header_len = 6usize + (pngs.len() * 16);
    let total_len: usize = header_len + pngs.iter().map(|(_, p)| p.len()).sum::<usize>();
    let mut ico = Vec::with_capacity(total_len);

    // ICONDIR
    ico.extend_from_slice(&0u16.to_le_bytes()); // reserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // type: 1 = icon
    ico.extend_from_slice(&count.to_le_bytes());

    let mut offset = header_len as u32;
    for (sz, png) in &pngs {
        let dim_byte = if *sz >= 256 { 0u8 } else { *sz as u8 };
        ico.push(dim_byte); // width
        ico.push(dim_byte); // height
        ico.push(0u8); // color palette count
        ico.push(0u8); // reserved
        ico.extend_from_slice(&1u16.to_le_bytes()); // color planes
        ico.extend_from_slice(&32u16.to_le_bytes()); // bits per pixel
        ico.extend_from_slice(&(png.len() as u32).to_le_bytes());
        ico.extend_from_slice(&offset.to_le_bytes());
        offset += png.len() as u32;
    }

    for (_, png) in &pngs {
        ico.extend_from_slice(png);
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let ico_path = out_dir.join("orogenax.ico");
    std::fs::write(&ico_path, ico)?;

    let mut res = winresource::WindowsResource::new();
    res.set_icon(ico_path.to_str().ok_or("Non-UTF8 OUT_DIR path")?)
        .set("ProductName", "Orogenax")
        .set("FileDescription", "Orogenax — Procedural 3D Terrain Studio");
    res.compile()?;
    Ok(())
}
