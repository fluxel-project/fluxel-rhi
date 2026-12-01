//! Private compacted-size measurements for one Vulkan acceleration build.
//!
//! A measurement owns an unshared query slot with a host-readable result.
//! The caller keeps it alive through the exact submitted build; this module
//! records only native query commands and never invents a submission policy.

use ash::vk;
use fluxel_rhi_core::api::Result;

use super::super::{VulkanDevice, VulkanEncoder, vk_error};
use super::VulkanAcceleration;

pub(super) struct Measurement {
    device: VulkanDevice,
    pool: vk::QueryPool,
}

impl Measurement {
    pub(super) fn new(device: &VulkanDevice) -> Result<Self> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
            .query_count(1);
        // SAFETY: the live device owns the query pool until Measurement drops.
        let pool = unsafe { device.0.device.create_query_pool(&info, None) }.map_err(vk_error)?;
        Ok(Self {
            device: device.clone(),
            pool,
        })
    }

    /// Records the private post-build size observation for `source`.
    ///
    /// The owning build records before this call, keeps the source alive, and
    /// exposes completion separately. The loader exists because construction
    /// of any Vulkan acceleration structure already required ray support.
    pub(super) fn record(&self, encoder: &VulkanEncoder, source: &VulkanAcceleration) {
        let loader = &encoder
            .device
            .ray_loaders
            .as_ref()
            .expect("Vulkan acceleration measurement requires ray loader")
            .acceleration;
        // SAFETY: this one-slot private pool is reset before its only write;
        // source was just built in this command buffer and remains retained by
        // the build metadata.
        unsafe {
            encoder
                .device
                .device
                .cmd_reset_query_pool(encoder.command, self.pool, 0, 1);
            let available = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
            encoder.device.device.cmd_pipeline_barrier(
                encoder.command,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::DependencyFlags::empty(),
                &[available],
                &[],
                &[],
            );
            loader.cmd_write_acceleration_structures_properties(
                encoder.command,
                &[source.0.native],
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                self.pool,
                0,
            );
        }
    }

    /// Reads the private slot after the caller observes covering completion.
    pub(super) fn read_size(&self) -> Result<u64> {
        let mut result = [0_u64];
        // SAFETY: the covering completion orders the slot's only GPU write.
        // The ticket's size-cache lock serializes host reads; ownership
        // excludes destruction during this call.
        unsafe {
            self.device.0.device.get_query_pool_results(
                self.pool,
                0,
                &mut result,
                vk::QueryResultFlags::TYPE_64,
            )
        }
        .map_err(vk_error)?;
        Ok(result[0])
    }
}

impl Drop for Measurement {
    fn drop(&mut self) {
        // SAFETY: the final receipt owner drops only after submitted work has
        // retired; the retained device outlives the native query pool.
        unsafe { self.device.0.device.destroy_query_pool(self.pool, None) };
    }
}
