//! Native clone and compact copies. The caller chooses dependencies and the
//! submission gate validates the ordered source before native handoff.

use ash::vk;
use fluxel_rhi_core::api::{Error, Result};
use std::sync::Arc;

use super::{
    VulkanAcceleration, VulkanEncoder,
    acceleration::check_build_lane,
    refit::RefitSignature,
    retention::{CopySource, RecordedAccelerationBuild, RecordedRayOp},
};

pub(super) fn record_clone(
    encoder: &mut VulkanEncoder,
    dst: &VulkanAcceleration,
    src: &VulkanAcceleration,
) -> Result<()> {
    check_build_lane(encoder)?;
    if src.0.top != dst.0.top {
        return Err(Error::InvalidState);
    }
    // Each Vulkan acceleration owns a dedicated allocation.
    if dst.0.size < src.0.size || Arc::ptr_eq(&src.0, &dst.0) {
        return Err(Error::InvalidRange);
    }
    record(
        encoder,
        dst,
        CopySource::Clone(src.clone()),
        Vec::new(),
        None,
    )
}

pub(super) fn record(
    encoder: &mut VulkanEncoder,
    dst: &VulkanAcceleration,
    source: CopySource,
    blas: Vec<VulkanAcceleration>,
    signature: Option<Arc<RefitSignature>>,
) -> Result<()> {
    let (src, mode) = match &source {
        CopySource::Clone(src) => (src, vk::CopyAccelerationStructureModeKHR::CLONE),
        CopySource::Compaction { acceleration, .. } => {
            (acceleration, vk::CopyAccelerationStructureModeKHR::COMPACT)
        }
    };
    let loader = &encoder
        .device
        .ray_loaders
        .as_ref()
        .ok_or(Error::Unsupported("Vulkan acceleration structures"))?
        .acceleration;
    let info = vk::CopyAccelerationStructureInfoKHR::default()
        .src(src.0.native)
        .dst(dst.0.native)
        .mode(mode);
    // SAFETY: the command buffer supports compute and is outside a pass.
    // Both structures are distinct and retained through execution. The
    // destination covers the required capacity, submission validates the
    // source, and the caller supplies ordering and visibility.
    unsafe { loader.cmd_copy_acceleration_structure(encoder.command, &info) };
    encoder.accelerations.extend([src.clone(), dst.clone()]);
    encoder
        .ray_ops
        .push(RecordedRayOp::Build(RecordedAccelerationBuild {
            target: dst.clone(),
            blas,
            segment: encoder.external_segments.len(),
            signature,
            update: false,
            prepared: Vec::new(),
            validate_blas: false,
            measurement: None,
            copy_source: Some(source),
        }));
    Ok(())
}
