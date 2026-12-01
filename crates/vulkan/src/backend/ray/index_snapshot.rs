//! Private Vulkan index snapshots and their one-time transfer initialization.
//!
//! The snapshot storage is concurrent only across this device's graphics and
//! compute families.  It avoids a hidden queue-ownership policy, while Core
//! remains responsible for the source transition and all cross-queue ordering.

use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
};

use ash::vk;
use fluxel_rhi_core::{
    api::{self, Error, Result},
    backend::CommandBackend,
};

use super::super::{Vulkan, VulkanBuffer, VulkanEncoder, resource};

const PENDING: u8 = 0;
const ACCEPTED: u8 = 1;
const INVALID: u8 = 2;

/// Identity and publication state for one immutable native copy.
///
/// The token retains its allocation identity through build preflight and the
/// accepted build signature. Snapshot storage has separate ownership.
#[derive(Clone)]
pub(crate) struct SnapshotId(Arc<AtomicU8>);

impl SnapshotId {
    fn new() -> Self {
        Self(Arc::new(AtomicU8::new(PENDING)))
    }

    pub(super) fn key(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub(super) fn is_pending(&self) -> bool {
        self.0.load(Ordering::Acquire) == PENDING
    }

    pub(super) fn is_accepted(&self) -> bool {
        self.0.load(Ordering::Acquire) == ACCEPTED
    }

    pub(super) fn accept(&self) {
        let previous =
            self.0
                .compare_exchange(PENDING, ACCEPTED, Ordering::AcqRel, Ordering::Acquire);
        debug_assert!(previous.is_ok(), "snapshot initialization was preflighted");
    }

    pub(super) fn invalidate(&self) {
        self.0.store(INVALID, Ordering::Release);
    }
}

impl PartialEq for SnapshotId {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for SnapshotId {}

#[derive(Clone)]
pub struct VulkanIndexSnapshot {
    pub(super) storage: VulkanBuffer,
    pub(super) id: SnapshotId,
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
        id: SnapshotId::new(),
    })
}
