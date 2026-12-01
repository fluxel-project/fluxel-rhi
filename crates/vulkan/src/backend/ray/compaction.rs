//! Compacted-size tickets bind a private native query to a build revision and
//! a covering completion. Copy admission rechecks the revision at submission.

use std::sync::{Arc, Mutex, OnceLock};

use fluxel_rhi_core::{
    api::{self, CompletionState, Error, Result},
    backend::{AccelerationCompactionBackend, CompletionBackend},
};

use super::{
    Vulkan, VulkanAcceleration, VulkanBuffer, VulkanEncoder,
    acceleration::{allocate, check_build_lane, record_build},
    copy,
    measurement::Measurement,
    retention::{CopySource, RecordedRayOp, accepted},
};
use crate::backend::{VulkanDevice, submit::Completion};

pub(super) struct CompactionReceipt {
    pub(super) revision: Arc<()>,
    measurement: Measurement,
    completion: OnceLock<Completion>,
}

impl CompactionReceipt {
    pub(super) fn seal(&self, point: &Completion) {
        self.completion.get_or_init(|| point.clone());
    }
}

pub struct VulkanCompactionTicket {
    device: VulkanDevice,
    source: VulkanAcceleration,
    receipt: Arc<CompactionReceipt>,
    size: Mutex<Option<u64>>,
}

impl AccelerationCompactionBackend for Vulkan {
    type NativeCompactionTicket = VulkanCompactionTicket;

    fn record_compactable_build(
        encoder: &mut VulkanEncoder,
        source: &VulkanAcceleration,
        scratch: &VulkanBuffer,
        desc: &api::AccelerationDesc<Vulkan>,
        refit: bool,
    ) -> Result<VulkanCompactionTicket> {
        check_build_lane(encoder)?;
        if !source.0.compactable {
            return Err(Error::InvalidState);
        }
        let receipt = Arc::new(CompactionReceipt {
            revision: Arc::new(()),
            measurement: Measurement::new(&encoder.owner)?,
            completion: OnceLock::new(),
        });
        record_build(encoder, source, scratch, desc, refit)?;
        receipt.measurement.record(encoder, source);
        let Some(RecordedRayOp::Build(build)) = encoder.ray_ops.last_mut() else {
            unreachable!("successful Vulkan build records its metadata");
        };
        build.measurement = Some(receipt.clone());
        Ok(VulkanCompactionTicket {
            device: encoder.owner.clone(),
            source: source.clone(),
            receipt,
            size: Mutex::new(None),
        })
    }

    fn compacted_size(ticket: &VulkanCompactionTicket) -> Result<Option<u64>> {
        let Some(point) = ticket.receipt.completion.get() else {
            return Ok(None);
        };
        let mut cached = ticket.size.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(size) = *cached {
            return Ok(Some(size));
        }
        match Self::completion_status(&ticket.device, point) {
            CompletionState::Pending => return Ok(None),
            CompletionState::Failed(error) => return Err(error),
            CompletionState::Complete => {}
        }
        let size = ticket.receipt.measurement.read_size()?;
        if size == 0 || size > ticket.source.0.size {
            return Err(Error::InvalidRange);
        }
        *cached = Some(size);
        Ok(Some(size))
    }

    fn compact_acceleration(
        encoder: &mut VulkanEncoder,
        ticket: &VulkanCompactionTicket,
    ) -> Result<VulkanAcceleration> {
        check_build_lane(encoder)?;
        let source = &ticket.source;
        if !source.0.top {
            return Err(Error::Unsupported(
                "Vulkan bottom-level acceleration compaction",
            ));
        }
        let size = Self::compacted_size(ticket)?.ok_or(Error::InvalidState)?;
        let (blas, signature) = {
            let prior = accepted(source);
            if !prior.matches_revision(&ticket.receipt.revision) {
                return Err(Error::InvalidState);
            }
            (prior.blas.clone(), prior.signature.clone())
        };
        let target = allocate(&encoder.owner, size, source.0.top, source.0.compactable)?;
        copy::record(
            encoder,
            &target,
            CopySource::Compaction {
                acceleration: source.clone(),
                revision: ticket.receipt.revision.clone(),
            },
            blas,
            signature,
        )?;
        Ok(target)
    }
}
