//! Native mesh/task capability mapping and dispatch-range admission.

use ash::vk;
use fluxel_rhi_core::api::{self, Error, Result};

pub(crate) fn workgroup_limits(
    properties: &vk::PhysicalDeviceMeshShaderPropertiesEXT<'_>,
    task_available: bool,
) -> api::MeshWorkgroupLimits {
    let stage = |dispatch_count, dispatch_total, local_size| api::MeshWorkgroupLimitsPerStage {
        dispatch_count,
        dispatch_total,
        local_size,
    };
    api::MeshWorkgroupLimits {
        mesh: stage(
            properties.max_mesh_work_group_count,
            properties.max_mesh_work_group_total_count,
            properties.max_mesh_work_group_size,
        ),
        task: task_available.then(|| {
            stage(
                properties.max_task_work_group_count,
                properties.max_task_work_group_total_count,
                properties.max_task_work_group_size,
            )
        }),
    }
}

pub(crate) fn shader_limits(
    properties: &vk::PhysicalDeviceMeshShaderPropertiesEXT<'_>,
    task_available: bool,
) -> api::MeshShaderLimits {
    api::MeshShaderLimits {
        max_mesh_workgroup_invocations: properties.max_mesh_work_group_invocations,
        max_task_workgroup_invocations: task_available
            .then_some(properties.max_task_work_group_invocations)
            .unwrap_or(0),
        max_mesh_output_vertices: properties.max_mesh_output_vertices,
        max_mesh_output_primitives: properties.max_mesh_output_primitives,
        max_mesh_output_layers: properties.max_mesh_output_layers,
        max_task_payload_bytes: task_available
            .then_some(properties.max_task_payload_size)
            .unwrap_or(0),
        max_mesh_output_bytes: properties.max_mesh_output_memory_size,
        max_task_payload_and_mesh_output_bytes: task_available
            .then_some(properties.max_mesh_payload_and_output_memory_size),
    }
}

/// Preserves Vulkan's zero-extent behavior; checks axes before the product so
/// a zero extent cannot be rejected by overflow from an earlier axis.
pub(super) fn dispatch_is_valid(groups: [u32; 3], limit: [u32; 3], total: u32) -> bool {
    groups
        .iter()
        .zip(limit)
        .all(|(&value, limit)| value <= limit)
        && groups
            .into_iter()
            .try_fold(1u64, |count, value| count.checked_mul(u64::from(value)))
            .is_some_and(|count| count <= u64::from(total))
}

pub(super) fn validate_literal_local_size(
    size: [u32; 3],
    limit: [u32; 3],
    invocation_limit: u32,
) -> Result<()> {
    let invocations = size
        .iter()
        .try_fold(1u64, |n, &value| n.checked_mul(u64::from(value)))
        .ok_or(Error::InvalidRange)?;
    if size.contains(&0)
        || size.iter().zip(limit).any(|(&value, limit)| value > limit)
        || invocations > u64::from(invocation_limit)
    {
        return Err(Error::InvalidRange);
    }
    Ok(())
}

pub(super) fn validate_shader(
    words: &[u32],
    entry: &str,
    stage: api::ShaderStage,
    size_limit: [u32; 3],
    invocation_limit: u32,
    output_limit: Option<(u32, u32)>,
) -> Result<()> {
    let modes = super::super::shader_mesh_execution::mesh_execution_modes(words, entry, stage)
        .ok_or_else(|| Error::Shader("invalid mesh or task entry point".into()))?;
    if let Some(size) = modes.local_size {
        validate_literal_local_size(size, size_limit, invocation_limit)?;
    }
    if let Some((vertices, primitives)) = output_limit {
        if modes.output_vertices.is_some_and(|count| count > vertices)
            || modes
                .output_primitives
                .is_some_and(|count| count > primitives)
        {
            return Err(Error::InvalidRange);
        }
    }
    Ok(())
}
