//! Accepted Vulkan acceleration build metadata and in-flight BLAS ownership.
//!
//! A Vulkan TLAS stores BLAS device addresses in native memory.  `committed`
//! therefore changes only after the exact command-buffer segment that writes
//! those addresses was accepted by `vkQueueSubmit`.  The per-submit pin is
//! conservative: any acceleration descriptor retained by a primary or
//! secondary command can be consumed by an inline ray query.

use super::{
    Vulkan, VulkanAcceleration, compaction::CompactionReceipt, prepared_input::PreparedInputId,
    refit::RefitSignature,
};
use crate::backend::submit::{Completion, RecordedWork};
use fluxel_rhi_core::api::{BoundStep, Error, Result, StepPayload};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// Ordered acceleration operations in one recorded encoder.
pub(crate) enum RecordedRayOp {
    Initialize {
        input: PreparedInputId,
        segment: usize,
    },
    Build(RecordedAccelerationBuild),
}

impl RecordedRayOp {
    fn segment(&self) -> usize {
        match self {
            Self::Initialize { segment, .. } => *segment,
            Self::Build(build) => build.segment,
        }
    }
}

/// Metadata for one native build, update or copy.
pub(crate) struct RecordedAccelerationBuild {
    pub(crate) target: VulkanAcceleration,
    pub(crate) blas: Vec<VulkanAcceleration>,
    pub(crate) segment: usize,
    pub(super) signature: Option<Arc<RefitSignature>>,
    pub(super) update: bool,
    pub(super) prepared: Vec<PreparedInputId>,
    pub(super) validate_blas: bool,
    pub(super) measurement: Option<Arc<CompactionReceipt>>,
    pub(super) copy_source: Option<CopySource>,
}

pub(super) enum CopySource {
    Clone(VulkanAcceleration),
    Compaction {
        acceleration: VulkanAcceleration,
        revision: Arc<()>,
    },
}

#[derive(Default)]
pub(super) struct AcceptedBuild {
    pub(super) blas: Vec<VulkanAcceleration>,
    pub(super) signature: Option<Arc<RefitSignature>>,
    revision: Option<Arc<()>>,
    built: bool,
}

impl AcceptedBuild {
    pub(super) fn matches_revision(&self, revision: &Arc<()>) -> bool {
        self.revision
            .as_ref()
            .is_some_and(|accepted| Arc::ptr_eq(accepted, revision))
    }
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

pub(super) fn accepted(
    acceleration: &VulkanAcceleration,
) -> std::sync::MutexGuard<'_, AcceptedBuild> {
    acceleration
        .0
        .committed_build
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn committed(acceleration: &VulkanAcceleration) -> Vec<VulkanAcceleration> {
    accepted(acceleration).blas.clone()
}

/// Validates initialization and build compatibility in plan order under the submit gate.
/// The caller still supplies the GPU ordering and visibility dependencies.
pub(crate) fn validate_steps(steps: &[BoundStep<Vulkan>]) -> Result<()> {
    let operations = steps
        .iter()
        .flat_map(|step| match &step.payload {
            StepPayload::Commands(work) => work.as_slice(),
            _ => &[],
        })
        .flat_map(|record| {
            // SAFETY: Core verified the packet's backend and device identity.
            &unsafe { record.native_ref() }.encoder.ray_ops
        });
    if !operations.clone().any(|op| match op {
        RecordedRayOp::Initialize { .. } => true,
        RecordedRayOp::Build(build) => {
            build.update || !build.prepared.is_empty() || build.copy_source.is_some()
        }
    }) {
        return Ok(());
    }
    let mut initialized = HashSet::new();
    let mut pending = HashMap::<_, Option<Arc<RefitSignature>>>::new();
    for operation in operations {
        let build = match operation {
            RecordedRayOp::Initialize { input, .. } => {
                if !input.is_pending() || !initialized.insert(input.key()) {
                    return Err(Error::InvalidState);
                }
                continue;
            }
            RecordedRayOp::Build(build) => build,
        };
        if build
            .prepared
            .iter()
            .any(|input| !input.is_accepted() && !initialized.contains(&input.key()))
        {
            return Err(Error::InvalidState);
        }
        if build.validate_blas
            && build
                .blas
                .iter()
                .any(|blas| !pending.contains_key(&Arc::as_ptr(&blas.0)) && !accepted(blas).built)
        {
            return Err(Error::InvalidState);
        }
        let id = Arc::as_ptr(&build.target.0);
        let signature = match &build.copy_source {
            Some(CopySource::Clone(source)) => match pending.get(&Arc::as_ptr(&source.0)) {
                Some(signature) => signature.clone(),
                None => {
                    let prior = accepted(source);
                    if !prior.built {
                        return Err(Error::InvalidState);
                    }
                    prior.signature.clone()
                }
            },
            Some(CopySource::Compaction {
                acceleration,
                revision,
            }) => {
                // Any write preceding a measured copy supersedes the ticket.
                if pending.contains_key(&Arc::as_ptr(&acceleration.0))
                    || !accepted(acceleration).matches_revision(revision)
                {
                    return Err(Error::InvalidState);
                }
                build.signature.clone()
            }
            None => build.signature.clone(),
        };
        if build.update {
            let requested = build.signature.as_deref().ok_or(Error::InvalidState)?;
            let compatible = match pending.get(&id) {
                Some(previous) => previous.as_deref() == Some(requested),
                None => accepted(&build.target).signature.as_deref() == Some(requested),
            };
            if !compatible {
                return Err(Error::InvalidState);
            }
        }
        pending.insert(id, signature);
    }
    Ok(())
}

/// An uncertain native handoff cannot establish a usable snapshot or copy source.
/// Keep the last known BLAS owners for uncertain traversal.
pub(crate) fn invalidate_segment(work: &RecordedWork, segment: usize) {
    for operation in work
        .encoder
        .ray_ops
        .iter()
        .filter(|operation| operation.segment() == segment)
    {
        match operation {
            RecordedRayOp::Initialize { input, .. } => input.invalidate(),
            RecordedRayOp::Build(build) => {
                let mut committed = accepted(&build.target);
                committed.built = false;
                committed.signature = None;
                committed.revision = None;
            }
        }
    }
}

/// Publishes only operations in a native command-buffer segment accepted by Vulkan.
///
/// The caller invokes this strictly after the corresponding `queue_submit`
/// returned success. A failed handoff retains the last known BLAS owners and
/// separately removes clone and refit eligibility.
pub(crate) fn publish_segment(work: &RecordedWork, segment: usize) {
    for operation in work
        .encoder
        .ray_ops
        .iter()
        .filter(|operation| operation.segment() == segment)
    {
        let build = match operation {
            RecordedRayOp::Initialize { input, .. } => {
                input.accept();
                continue;
            }
            RecordedRayOp::Build(build) => build,
        };
        let mut committed = if let Some(CopySource::Clone(source)) = &build.copy_source {
            let prior = accepted(source);
            let owners = prior.blas.clone();
            let signature = prior.signature.clone();
            drop(prior);
            let mut target = accepted(&build.target);
            target.blas = owners;
            target.signature = signature;
            target
        } else {
            let mut target = accepted(&build.target);
            target.blas.clone_from(&build.blas);
            target.signature.clone_from(&build.signature);
            target
        };
        committed.built = true;
        committed.revision = build
            .measurement
            .as_ref()
            .map(|receipt| receipt.revision.clone());
    }
}

/// Seals measurements only with a successful marker covering these records.
/// A later marker may cover a ticket already sealed at a step checkpoint.
pub(crate) fn seal_measurements<'a>(
    work: impl IntoIterator<Item = &'a RecordedWork>,
    point: &Completion,
) {
    for record in work {
        for operation in &record.encoder.ray_ops {
            if let RecordedRayOp::Build(build) = operation {
                if let Some(receipt) = &build.measurement {
                    receipt.seal(point);
                }
            }
        }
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
    let mut seen: HashSet<_> = work[0]
        .encoder
        .accelerations
        .iter()
        .map(|owner| Arc::as_ptr(&owner.0))
        .collect();
    let mut pin = |owner: VulkanAcceleration| {
        if seen.insert(Arc::as_ptr(&owner.0)) {
            dependencies.push(owner);
        }
    };
    for record in work.iter() {
        for group in &record.encoder.groups {
            for acceleration in group.accelerations() {
                if acceleration.0.top {
                    committed(acceleration).into_iter().for_each(&mut pin);
                }
            }
        }
        for secondary in &record.encoder.secondary {
            for group in secondary.groups() {
                for acceleration in group.accelerations() {
                    if acceleration.0.top {
                        committed(acceleration).into_iter().for_each(&mut pin);
                    }
                }
            }
        }
        for operation in &record.encoder.ray_ops {
            if let RecordedRayOp::Build(build) = operation {
                build.blas.iter().cloned().for_each(&mut pin);
                if let Some(CopySource::Clone(source)) = &build.copy_source {
                    if source.0.top {
                        // A later submission may replace this TLAS's accepted
                        // children while this native copy is still in flight.
                        committed(source).into_iter().for_each(&mut pin);
                    }
                }
            }
        }
    }
    // This encoder is retained by the terminal fence (or leaked for an
    // indeterminate handoff), bounding the union to this native batch rather
    // than accumulating it in TLAS state forever.
    work[0].encoder.accelerations.extend(dependencies);
}
