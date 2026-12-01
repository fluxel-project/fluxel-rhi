//! Shared trace admission and native dispatch for Vulkan ray pipelines.

use std::sync::Arc;

use ash::vk;
use fluxel_rhi_core::api::{self, Error, Result};

use super::{
    Vulkan, VulkanBuffer, VulkanEncoder, VulkanRayPipeline, acceleration::check_build_lane,
};
use crate::backend::DeviceState;

pub(super) fn support(table: &api::ShaderTable<Vulkan>, dims: [u32; 3]) -> Result<()> {
    // SAFETY: Core validated every table buffer against the queried device.
    let raygen = unsafe { table.raygen.buffer.native_ref() };
    prepare(&raygen.0.device, table, dims).map(|_| ())
}

pub(super) fn record(
    encoder: &mut VulkanEncoder,
    pipeline: &VulkanRayPipeline,
    table: &api::ShaderTable<Vulkan>,
    dims: [u32; 3],
) -> Result<()> {
    check_build_lane(encoder)?;
    if encoder.ray_layout_state.is_none()
        || !encoder
            .ray_pipelines
            .last()
            .is_some_and(|bound| Arc::ptr_eq(&bound.0, &pipeline.0))
    {
        return Err(Error::InvalidState);
    }
    let [(raygen, a), (miss, b), (hit, c), (callable, d)] = prepare(&encoder.device, table, dims)?;
    let loader = encoder
        .device
        .ray_loaders
        .as_ref()
        .and_then(|loaders| loaders.pipeline.as_ref())
        .ok_or(Error::Unsupported("Vulkan ray pipeline"))?;
    // SAFETY: the bound pipeline and native regions were validated, and the
    // encoder keeps every table buffer alive through completion.
    unsafe {
        loader.cmd_trace_rays(
            encoder.command,
            &raygen,
            &miss,
            &hit,
            &callable,
            dims[0],
            dims[1],
            dims[2],
        );
    }
    encoder
        .buffers
        .extend([a, b, c, d].into_iter().flatten().cloned());
    Ok(())
}

type PreparedRegion<'a> = (vk::StridedDeviceAddressRegionKHR, Option<&'a VulkanBuffer>);

fn prepare<'a>(
    device: &DeviceState,
    table: &'a api::ShaderTable<Vulkan>,
    dims: [u32; 3],
) -> Result<[PreparedRegion<'a>; 4]> {
    let properties = device.ray_support;
    if !properties.pipeline || (!device.graphics_compute && device.compute_queue.is_none()) {
        return Err(Error::Unsupported("Vulkan ray pipeline"));
    }
    if !valid_dimensions(
        dims,
        device.max_compute_workgroups,
        device.max_compute_workgroup_size,
        properties.max_dispatch_invocations,
    ) {
        return Err(Error::InvalidRange);
    }
    if properties.shader_group_handle_size == 0
        || properties.shader_group_handle_alignment == 0
        || properties.shader_group_base_alignment == 0
    {
        return Err(Error::InvalidState);
    }
    if table.raygen.size != table.raygen.stride {
        return Err(Error::InvalidRange);
    }
    Ok([
        prepare_region(Some(&table.raygen), properties)?,
        prepare_region(table.miss.as_ref(), properties)?,
        prepare_region(table.hit.as_ref(), properties)?,
        prepare_region(table.callable.as_ref(), properties)?,
    ])
}

fn valid_dimensions(
    dims: [u32; 3],
    max_workgroups: [u32; 3],
    max_workgroup_size: [u32; 3],
    max_invocations: u32,
) -> bool {
    dims.iter()
        .zip(max_workgroups.into_iter().zip(max_workgroup_size))
        .all(|(&extent, (count, size))| u64::from(extent) <= u64::from(count) * u64::from(size))
        && (dims.contains(&0)
            || dims
                .into_iter()
                .try_fold(1u64, |total, extent| total.checked_mul(u64::from(extent)))
                .is_some_and(|total| total <= u64::from(max_invocations)))
}

fn prepare_region(
    region: Option<&api::ShaderTableRegion<Vulkan>>,
    properties: super::probe::RaySupport,
) -> Result<PreparedRegion<'_>> {
    let Some(region) = region else {
        return Ok((vk::StridedDeviceAddressRegionKHR::default(), None));
    };
    // SAFETY: Core validated same-device provenance for all supplied regions.
    let buffer = unsafe { region.buffer.native_ref() };
    // An optional zero-stride section addresses the same record for every
    // shader index. The raygen size/stride equality above rules it out there.
    let indexed = region.stride != 0;
    if !buffer.0.usage.contains(api::BufferUsage::SHADER_TABLE)
        || region
            .offset
            .checked_add(region.size)
            .is_none_or(|end| end > buffer.0.size)
        || region.size < u64::from(properties.shader_group_handle_size)
        || (indexed
            && (region.stride < u64::from(properties.shader_group_handle_size)
                || region.stride > u64::from(properties.max_shader_group_stride)
                || region.stride % u64::from(properties.shader_group_handle_alignment) != 0
                || region.size % region.stride != 0))
    {
        return Err(Error::InvalidRange);
    }
    let address = buffer
        .device_address()?
        .checked_add(region.offset)
        .ok_or(Error::InvalidRange)?;
    if address % u64::from(properties.shader_group_base_alignment) != 0 {
        return Err(Error::InvalidRange);
    }
    Ok((
        vk::StridedDeviceAddressRegionKHR {
            device_address: address,
            size: region.size,
            stride: region.stride,
        },
        Some(buffer),
    ))
}

#[cfg(test)]
#[path = "../../tests/backend/ray/trace.rs"]
mod tests;
