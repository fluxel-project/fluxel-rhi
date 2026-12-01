//! Private Vulkan index snapshots and their one-time transfer initialization.
//!
//! The snapshot storage is concurrent only across this device's graphics and
//! compute families.  It avoids a hidden queue-ownership policy, while Core
//! remains responsible for the source transition and all cross-queue ordering.

use std::ops::Range;

use ash::vk;
use fluxel_rhi_core::{
    api::{self, Error, Result},
    backend::CommandBackend,
};

use super::super::{Vulkan, VulkanBuffer, VulkanEncoder, resource};
use super::prepared_input::PreparedInputId;

#[derive(Clone)]
pub struct VulkanIndexSnapshot {
    pub(super) storage: VulkanBuffer,
    pub(super) id: PreparedInputId,
}

pub(super) fn record(
    encoder: &mut VulkanEncoder,
    source: &VulkanBuffer,
    range: Range<u64>,
) -> Result<VulkanIndexSnapshot> {
    if encoder.raster || encoder.compute {
        return Err(Error::InvalidState);
    }
    if range.start >= range.end || range.end > source.0.size {
        return Err(Error::InvalidRange);
    }
    if !source.0.usage.contains(api::BufferUsage::COPY_SRC) {
        return Err(Error::Unsupported(
            "Vulkan index snapshot requires COPY_SRC",
        ));
    }
    let size = range.end - range.start;
    let storage = resource::create_graphics_compute_shared_buffer(
        &encoder.owner,
        &api::BufferDesc {
            label: None,
            size,
            usage: api::BufferUsage::COPY_DST | api::BufferUsage::ACCEL_BUILD_INPUT,
            memory: api::MemoryClass::Device,
        },
    )?;
    Vulkan::copy_buffer(encoder, source, range.start, &storage, 0, size)?;

    // A graphics-only queue cannot build acceleration structures here.  Its
    // consumer must be a separately ordered submit, whose explicit semaphore
    // visibility scope is the caller's responsibility.  On a compute-capable
    // queue, make this exact transfer available to a following local build.
    if encoder.device.graphics_compute
        || encoder.lane.ordinal == 1 && encoder.device.compute_queue.is_some()
    {
        let barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(storage.0.buffer)
            .offset(0)
            .size(size);
        // SAFETY: the copy and barrier are recorded in order on this primary
        // command buffer.  The destination was created for acceleration input.
        unsafe {
            encoder.device.device.cmd_pipeline_barrier(
                encoder.command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier],
                &[],
            )
        };
    }

    Ok(VulkanIndexSnapshot {
        storage,
        id: PreparedInputId::new(),
    })
}
