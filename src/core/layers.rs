use glam::Vec2;

use crate::core::heightfield::{HeightField, WorldBounds};

#[derive(Clone, Debug, PartialEq)]
pub struct TerrainLayers {
    pub width: u32,
    pub height: u32,
    pub bounds: WorldBounds,
    pub bedrock: Vec<f32>,
    pub soil_regolith: Option<Vec<f32>>,
    pub sediment: Option<Vec<f32>>,
    pub water_depth: Option<Vec<f32>>,
    pub snow_depth: Option<Vec<f32>>,
    pub hardness_lithology: Option<Vec<f32>>,
    pub flow_velocity: Option<Vec<Vec2>>,
}

impl TerrainLayers {
    pub fn from_bedrock(hf: HeightField) -> Self {
        Self {
            width: hf.width,
            height: hf.height,
            bounds: hf.bounds,
            bedrock: hf.data,
            soil_regolith: None,
            sediment: None,
            water_depth: None,
            snow_depth: None,
            hardness_lithology: None,
            flow_velocity: None,
        }
    }

    pub fn cell_count(&self) -> usize {
        (self.width as usize) * (self.height as usize)
    }

    pub fn ensure_soil(&mut self) -> &mut Vec<f32> {
        let len = self.cell_count();
        self.soil_regolith.get_or_insert_with(|| vec![0.0; len])
    }

    pub fn ensure_sediment(&mut self) -> &mut Vec<f32> {
        let len = self.cell_count();
        self.sediment.get_or_insert_with(|| vec![0.0; len])
    }

    pub fn ensure_water(&mut self) -> &mut Vec<f32> {
        let len = self.cell_count();
        self.water_depth.get_or_insert_with(|| vec![0.0; len])
    }

    pub fn ensure_snow(&mut self) -> &mut Vec<f32> {
        let len = self.cell_count();
        self.snow_depth.get_or_insert_with(|| vec![0.0; len])
    }

    pub fn ensure_hardness(&mut self, default_val: f32) -> &mut Vec<f32> {
        let len = self.cell_count();
        self.hardness_lithology
            .get_or_insert_with(|| vec![default_val.clamp(0.05, 1.0); len])
    }

    pub fn ensure_flow_velocity(&mut self) -> &mut Vec<Vec2> {
        let len = self.cell_count();
        self.flow_velocity
            .get_or_insert_with(|| vec![Vec2::ZERO; len])
    }

    pub fn total_surface_height(&self, include_snow: bool) -> HeightField {
        let len = self.cell_count();
        let mut data = vec![0.0f32; len];
        for i in 0..len {
            let mut sum = self.bedrock.get(i).copied().unwrap_or(0.0);
            if let Some(soil) = &self.soil_regolith {
                sum += soil.get(i).copied().unwrap_or(0.0);
            }
            if let Some(sed) = &self.sediment {
                sum += sed.get(i).copied().unwrap_or(0.0);
            }
            if include_snow {
                if let Some(snow) = &self.snow_depth {
                    sum += snow.get(i).copied().unwrap_or(0.0);
                }
            }
            data[i] = if sum.is_finite() { sum } else { 0.0 };
        }
        HeightField {
            width: self.width,
            height: self.height,
            data,
            bounds: self.bounds,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let mut total = self.bedrock.len() * std::mem::size_of::<f32>();
        if let Some(v) = &self.soil_regolith {
            total += v.len() * std::mem::size_of::<f32>();
        }
        if let Some(v) = &self.sediment {
            total += v.len() * std::mem::size_of::<f32>();
        }
        if let Some(v) = &self.water_depth {
            total += v.len() * std::mem::size_of::<f32>();
        }
        if let Some(v) = &self.snow_depth {
            total += v.len() * std::mem::size_of::<f32>();
        }
        if let Some(v) = &self.hardness_lithology {
            total += v.len() * std::mem::size_of::<f32>();
        }
        if let Some(v) = &self.flow_velocity {
            total += v.len() * std::mem::size_of::<Vec2>();
        }
        total
    }
}
