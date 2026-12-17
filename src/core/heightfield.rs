use std::hash::{Hash, Hasher};

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

pub const DEFAULT_WORLD_REF_M: f32 = 2048.0;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldBounds {
    pub origin_xz_m: Vec2,
    pub size_xz_m: Vec2,
    pub min_y_m: f32,
    pub max_y_m: f32,
    pub halo_px: u32,
}

impl Default for WorldBounds {
    fn default() -> Self {
        Self {
            origin_xz_m: Vec2::ZERO,
            size_xz_m: Vec2::splat(DEFAULT_WORLD_REF_M),
            min_y_m: 0.0,
            max_y_m: 512.0,
            halo_px: 0,
        }
    }
}

impl WorldBounds {
    pub fn elevation_range_m(&self) -> f32 {
        (self.max_y_m - self.min_y_m).max(1e-3)
    }

    pub fn cell_size_m(&self, width: u32, height: u32) -> Vec2 {
        Vec2::new(
            self.size_xz_m.x / (width.saturating_sub(1).max(1) as f32),
            self.size_xz_m.y / (height.saturating_sub(1).max(1) as f32),
        )
    }

    pub fn uv_to_world_xz(&self, u: f32, v: f32) -> Vec2 {
        self.origin_xz_m + Vec2::new(u, v) * self.size_xz_m
    }

    pub fn world_xz_to_uv(&self, x_m: f32, z_m: f32) -> Vec2 {
        (Vec2::new(x_m, z_m) - self.origin_xz_m) / self.size_xz_m.max(Vec2::splat(1e-3))
    }

    /// Computes `[origin_u, origin_v, extent_u, extent_v]` normalized to `DEFAULT_WORLD_REF_M`.
    /// Default `WorldBounds` with `halo_px == 0` yields `[0.0, 0.0, 1.0, 1.0]`.
    pub fn uniform_world(&self, width: u32, height: u32) -> [f32; 4] {
        if self.halo_px == 0 {
            return [
                self.origin_xz_m.x / DEFAULT_WORLD_REF_M,
                self.origin_xz_m.y / DEFAULT_WORLD_REF_M,
                self.size_xz_m.x / DEFAULT_WORLD_REF_M,
                self.size_xz_m.y / DEFAULT_WORLD_REF_M,
            ];
        }
        let inner_w = width.saturating_sub(2 * self.halo_px).max(2);
        let inner_h = height.saturating_sub(2 * self.halo_px).max(2);
        let step = self.cell_size_m(inner_w, inner_h);
        let pad = step * (self.halo_px as f32);
        let ext_origin = self.origin_xz_m - pad;
        let ext_size = self.size_xz_m + 2.0 * pad;
        [
            ext_origin.x / DEFAULT_WORLD_REF_M,
            ext_origin.y / DEFAULT_WORLD_REF_M,
            ext_size.x / DEFAULT_WORLD_REF_M,
            ext_size.y / DEFAULT_WORLD_REF_M,
        ]
    }

    pub fn hash_into<H: Hasher>(&self, state: &mut H) {
        self.origin_xz_m.x.to_bits().hash(state);
        self.origin_xz_m.y.to_bits().hash(state);
        self.size_xz_m.x.to_bits().hash(state);
        self.size_xz_m.y.to_bits().hash(state);
        self.min_y_m.to_bits().hash(state);
        self.max_y_m.to_bits().hash(state);
        self.halo_px.hash(state);
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeightField {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
    pub bounds: WorldBounds,
}

impl HeightField {
    pub fn new(width: u32, height: u32, data: Vec<f32>, bounds: WorldBounds) -> Self {
        assert_eq!(
            data.len(),
            (width as usize) * (height as usize),
            "HeightField data length mismatch"
        );
        Self {
            width,
            height,
            data,
            bounds,
        }
    }

    pub fn zeros(width: u32, height: u32, bounds: WorldBounds) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; (width as usize) * (height as usize)],
            bounds,
        }
    }

    pub fn cell_size_m(&self) -> Vec2 {
        self.bounds.cell_size_m(self.width, self.height)
    }

    #[inline]
    pub fn get(&self, x: u32, y: u32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let cx = x.min(self.width - 1) as usize;
        let cy = y.min(self.height - 1) as usize;
        self.data[cy * (self.width as usize) + cx]
    }

    #[inline]
    pub fn elevation_m(&self, x: u32, y: u32) -> f32 {
        self.bounds.min_y_m + self.get(x, y) * self.bounds.elevation_range_m()
    }

    pub fn sample_bilinear_uv(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let gx = u.clamp(0.0, 1.0) * (self.width.saturating_sub(1) as f32);
        let gy = v.clamp(0.0, 1.0) * (self.height.saturating_sub(1) as f32);
        let x0 = (gx.floor() as u32).min(self.width - 1);
        let y0 = (gy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = gx - (x0 as f32);
        let fy = gy - (y0 as f32);

        let a = self.get(x0, y0);
        let b = self.get(x1, y0);
        let c = self.get(x0, y1);
        let d = self.get(x1, y1);
        let top = a + (b - a) * fx;
        let bot = c + (d - c) * fx;
        top + (bot - top) * fy
    }

    pub fn sample_bicubic_uv(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let gx = u.clamp(0.0, 1.0) * (self.width.saturating_sub(1) as f32);
        let gy = v.clamp(0.0, 1.0) * (self.height.saturating_sub(1) as f32);
        let ix = gx.floor() as i32;
        let iy = gy.floor() as i32;
        let fx = gx - (ix as f32);
        let fy = gy - (iy as f32);

        let sample_clamped = |px: i32, py: i32| -> f32 {
            let cx = px.clamp(0, (self.width - 1) as i32) as u32;
            let cy = py.clamp(0, (self.height - 1) as i32) as u32;
            self.get(cx, cy)
        };

        let mut rows = [0.0f32; 4];
        for (j, dy) in (-1..=2).enumerate() {
            let p0 = sample_clamped(ix - 1, iy + dy);
            let p1 = sample_clamped(ix, iy + dy);
            let p2 = sample_clamped(ix + 1, iy + dy);
            let p3 = sample_clamped(ix + 2, iy + dy);
            rows[j] = catmull_rom(p0, p1, p2, p3, fx);
        }
        catmull_rom(rows[0], rows[1], rows[2], rows[3], fy)
    }

    pub fn sample_world_raw(&self, x_m: f32, z_m: f32) -> f32 {
        let uv = self.bounds.world_xz_to_uv(x_m, z_m);
        self.sample_bilinear_uv(uv.x, uv.y)
    }

    pub fn sample_world(&self, x_m: f32, z_m: f32) -> f32 {
        self.bounds.min_y_m + self.sample_world_raw(x_m, z_m) * self.bounds.elevation_range_m()
    }

    pub fn sample_world_bicubic(&self, x_m: f32, z_m: f32) -> f32 {
        let uv = self.bounds.world_xz_to_uv(x_m, z_m);
        self.bounds.min_y_m
            + self.sample_bicubic_uv(uv.x, uv.y) * self.bounds.elevation_range_m()
    }

    pub fn gradient_at(&self, x_m: f32, z_m: f32) -> Vec2 {
        let step = self.cell_size_m().max(Vec2::splat(1e-3));
        let h_l = self.sample_world(x_m - step.x, z_m);
        let h_r = self.sample_world(x_m + step.x, z_m);
        let h_d = self.sample_world(x_m, z_m - step.y);
        let h_u = self.sample_world(x_m, z_m + step.y);
        Vec2::new((h_r - h_l) / (2.0 * step.x), (h_u - h_d) / (2.0 * step.y))
    }

    pub fn normal_at(&self, x_m: f32, z_m: f32) -> Vec3 {
        let g = self.gradient_at(x_m, z_m);
        Vec3::new(-g.x, 1.0, -g.y).normalize()
    }

    pub fn sanitize(&mut self) -> usize {
        let mut count = 0usize;
        for v in &mut self.data {
            if !v.is_finite() {
                *v = 0.0;
                count += 1;
            }
        }
        count
    }

    pub fn is_all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }
}

#[inline]
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}
