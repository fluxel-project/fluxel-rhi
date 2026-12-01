//! Accepted Vulkan acceleration build metadata and in-flight BLAS ownership.
//!
//! A Vulkan TLAS stores BLAS device addresses in native memory.  `committed`
//! therefore changes only after the exact command-buffer segment that writes
//! those addresses was accepted by `vkQueueSubmit`.  The per-submit pin is
//! conservative: any acceleration descriptor retained by a primary or
//! secondary command can be consumed by an inline ray query.

use super::{Vulkan, VulkanAcceleration, refit::RefitSignature};
use crate::backend::submit::RecordedWork;
use fluxel_rhi_core::api::{BoundStep, Error, Result, StepPayload};
use std::{collections::HashMap, sync::Arc};

/// Metadata for one native build or in-place update.
pub(crate) struct RecordedAccelerationBuild {
    pub(crate) target: VulkanAcceleration,
    pub(crate) blas: Vec<VulkanAcceleration>,
    pub(crate) segment: usize,
    pub(super) signature: Option<Arc<RefitSignature>>,
    pub(super) update: bool,
}

#[derive(Default)]
pub(super) struct AcceptedBuild {
    blas: Vec<VulkanAcceleration>,
    signature: Option<Arc<RefitSignature>>,
}

pub(crate) fn extend_unique(
    retained: &mut Vec<VulkanAcceleration>,
    incoming: impl IntoIterator<Item = VulkanAcceleration>,
) {
    for value in incoming {
        if !retained
            .iter()
            .any(|existing| Arc::ptr_eq(&existing.0, &value.0))
        {
            retained.push(value);
        }
    }
}

pub(crate) fn committed(acceleration: &VulkanAcceleration) -> Vec<VulkanAcceleration> {
    acceleration
        .0
        .committed_build
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .blas
        .clone()
}

/// Validates build compatibility in accepted plan order under the submit gate.
/// The caller still supplies the GPU ordering and visibility dependencies.
pub(crate) fn validate_steps(steps: &[BoundStep<Vulkan>]) -> Result<()> {
    let builds = steps
        .iter()
        .flat_map(|step| match &step.payload {
            StepPayload::Commands(work) => work.as_slice(),
            _ => &[],
        })
        .flat_map(|record| {
            // SAFETY: Core verified the packet's backend and device identity.
            &unsafe { record.native_ref() }.encoder.ray_builds
        });
    if !builds.clone().any(|build| build.update) {
        return Ok(());
    }
    let mut pending = HashMap::<_, Option<&RefitSignature>>::new();
    for build in builds {
        let id = Arc::as_ptr(&build.target.0);
        if build.update {
            let requested = build.signature.as_deref().ok_or(Error::InvalidState)?;
            let compatible = match pending.get(&id) {
                Some(previous) => *previous == Some(requested),
                None => {
                    build
                        .target
                        .0
                        .committed_build
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .signature
                        .as_deref()
                        == Some(requested)
                }
            };
            if !compatible {
                return Err(Error::InvalidState);
            }
        }
        pending.insert(id, build.signature.as_deref());
    }
    Ok(())
}

/// A failed native handoff removes refit eligibility until a new build is
/// accepted. Keep the last known BLAS owners for uncertain traversal.
pub(crate) fn invalidate_refit(work: &RecordedWork, segment: usize) {
    for build in work
        .encoder
        .ray_builds
        .iter()
        .filter(|build| build.segment == segment)
    {
        build
            .target
            .0
            .committed_build
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .signature = None;
    }
}

/// Publishes only builds in a native command-buffer segment accepted by Vulkan.
///
/// The caller invokes this strictly after the corresponding `queue_submit`
/// returned success. A failed handoff retains the last known BLAS owners and
/// separately removes refit eligibility.
pub(crate) fn publish_segment(work: &RecordedWork, segment: usize) {
    for build in work
        .encoder
        .ray_builds
        .iter()
        .filter(|build| build.segment == segment)
    {
        let mut committed = build
            .target
            .0
            .committed_build
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        committed.blas.clone_from(&build.blas);
        committed.signature.clone_from(&build.signature);
    }
}

/// Pins a batch-sized union in one fence-retired recorded work item.
///
/// `groups` and secondary-group accessors are intentionally used rather than
/// trying to inspect shader instructions: any bound acceleration descriptor
/// may be read by raster, compute, ray-pipeline, or secondary inline queries.
pub(crate) fn pin_batch(work: &mut [super::super::submit::RecordedWork]) {
    if work.is_empty() {
        return;
    }
    let mut dependencies = Vec::new();
    for record in work.iter() {
        for group in &record.encoder.groups {
            for acceleration in group.accelerations() {
                if acceleration.0.top {
                    extend_unique(&mut dependencies, committed(acceleration));
                }
            }
        }
        for secondary in &record.encoder.secondary {
            for group in secondary.groups() {
                for acceleration in group.accelerations() {
                    if acceleration.0.top {
                        extend_unique(&mut dependencies, committed(acceleration));
                    }
                }
            }
        }
        for build in &record.encoder.ray_builds {
            extend_unique(&mut dependencies, build.blas.clone());
        }
    }
    // This encoder is retained by the terminal fence (or leaked for an
    // indeterminate handoff), bounding the union to this native batch rather
    // than accumulating it in TLAS state forever.
    extend_unique(&mut work[0].encoder.accelerations, dependencies);
}
