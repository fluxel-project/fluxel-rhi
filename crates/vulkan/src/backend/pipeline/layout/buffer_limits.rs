//! Pipeline-wide Vulkan buffer descriptor budgets for ordinary descriptor sets.

use super::VulkanBindGroupLayout;
use ash::vk;
use fluxel_rhi_core::api::{BindingCount, BindingType, Error, Result, ShaderStage};

pub(super) fn validate(
    groups: &[VulkanBindGroupLayout],
    limits: &vk::PhysicalDeviceLimits,
) -> Result<()> {
    const STAGES: [ShaderStage; 11] = [
        ShaderStage::Vertex,
        ShaderStage::Fragment,
        ShaderStage::Compute,
        ShaderStage::Task,
        ShaderStage::Mesh,
        ShaderStage::RayGeneration,
        ShaderStage::AnyHit,
        ShaderStage::ClosestHit,
        ShaderStage::Miss,
        ShaderStage::Intersection,
        ShaderStage::Callable,
    ];
    let mut uniforms = Budget::default();
    let mut storage = Budget::default();
    for entry in groups.iter().flat_map(|group| group.0.entries.iter()) {
        let (budget, dynamic) = match entry.ty {
            BindingType::UniformBuffer { dynamic_offset, .. } => (&mut uniforms, dynamic_offset),
            BindingType::StorageBuffer { dynamic_offset, .. } => (&mut storage, dynamic_offset),
            _ => continue,
        };
        let count = u64::from(match entry.count {
            BindingCount::One => 1,
            BindingCount::Fixed(count) | BindingCount::RuntimeSized { max_count: count } => count,
        });
        let total = if dynamic {
            &mut budget.dynamic
        } else {
            &mut budget.ordinary
        };
        *total += count;
        for (stage, stage_count) in STAGES.iter().zip(&mut budget.per_stage) {
            if entry.visibility.contains(stage) {
                *stage_count += count;
            }
        }
    }
    uniforms.check(
        limits.max_descriptor_set_uniform_buffers,
        limits.max_descriptor_set_uniform_buffers_dynamic,
        limits.max_per_stage_descriptor_uniform_buffers,
    )?;
    storage.check(
        limits.max_descriptor_set_storage_buffers,
        limits.max_descriptor_set_storage_buffers_dynamic,
        limits.max_per_stage_descriptor_storage_buffers,
    )
}

#[derive(Default)]
struct Budget {
    ordinary: u64,
    dynamic: u64,
    per_stage: [u64; 11],
}

impl Budget {
    fn check(self, ordinary_limit: u32, dynamic_limit: u32, stage_limit: u32) -> Result<()> {
        if self.ordinary > u64::from(ordinary_limit)
            || self.dynamic > u64::from(dynamic_limit)
            || self
                .per_stage
                .into_iter()
                .any(|count| count > u64::from(stage_limit))
        {
            return Err(Error::InvalidRange);
        }
        Ok(())
    }
}
