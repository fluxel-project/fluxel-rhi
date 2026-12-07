//! Optional Vulkan acceleration structures, ray pipelines, and ray query support.
mod acceleration;
mod compaction;
mod copy;
mod geometry;
pub(crate) mod gpu_tlas;
mod index_snapshot;
mod measurement;
mod prepared_input;
mod refit;
pub(crate) mod retention;
mod trace;
pub(crate) use retention::RecordedRayOp;

#[cfg(test)]
#[path = "../../tests/backend/ray/limits.rs"]
mod limits;

mod pipeline;
#[cfg(all(test, windows, feature = "hardware-tests"))]
#[path = "../../tests/backend/ray/retention_gpu.rs"]
mod retention_gpu;
pub(super) use pipeline::restore_after_external_boundary;
pub(crate) mod probe;
use super::{Vulkan, VulkanBindGroup, VulkanBuffer, VulkanDevice, VulkanEncoder};
pub use acceleration::VulkanAcceleration;
use fluxel_rhi_core::api::{self, Error, Result};
pub use pipeline::VulkanRayPipeline;

pub struct VulkanRay;
impl fluxel_rhi_core::backend::RayOps<Vulkan> for VulkanRay {
    type NativeIndexSnapshot = index_snapshot::VulkanIndexSnapshot;
    type NativePackedTlas = gpu_tlas::VulkanPackedTlas;
    const AVAILABLE: bool = true;
    const EMPTY_DISPATCH: bool = true;
    const ZERO_STRIDE_SHADER_TABLES: bool = true;
    const ACCELERATION_CLONE_AVAILABLE: bool = true;
    const INDEX_SNAPSHOTS_AVAILABLE: bool = true;
    const GPU_TLAS_AVAILABLE: bool = true;
    type PipelineFuture<'a> = super::cold_worker::ColdFuture<VulkanRayPipeline>;
    fn pipeline_support(device: &VulkanDevice, desc: &api::RayPipelineDesc<Vulkan>) -> Result<()> {
        pipeline::pipeline_support(device, desc)
    }
    fn create_pipeline<'a>(
        device: &'a VulkanDevice,
        desc: &'a api::RayPipelineDesc<Vulkan>,
    ) -> Self::PipelineFuture<'a> {
        let device = device.clone();
        let desc = desc.clone();
        super::cold_worker::submit(move || pipeline::create(&device, &desc))
    }
    fn set_pipeline(encoder: &mut VulkanEncoder, pipeline: &VulkanRayPipeline) -> Result<()> {
        pipeline::bind(encoder, pipeline)
    }
    fn set_bind_group(
        encoder: &mut VulkanEncoder,
        slot: u32,
        group: &VulkanBindGroup,
        offsets: &[u32],
    ) -> Result<()> {
        pipeline::bind_group(encoder, slot, group, offsets)
    }
    fn shader_table_properties(device: &VulkanDevice) -> Result<api::ShaderTableProperties> {
        let p = device.0.ray_support;
        if !p.pipeline || (!device.0.graphics_compute && device.0.compute_queue.is_none()) {
            return Err(Error::Unsupported("Vulkan ray pipeline"));
        }
        Ok(api::ShaderTableProperties {
            identifier_size: p.shader_group_handle_size,
            record_alignment: p.shader_group_handle_alignment,
            table_alignment: p.shader_group_base_alignment,
            max_record_stride: p.max_shader_group_stride,
        })
    }
    fn shader_group_identifier(
        _: &VulkanDevice,
        p: &VulkanRayPipeline,
        index: u32,
    ) -> Result<Vec<u8>> {
        pipeline::identifier(p, index)
    }
    fn acceleration_sizes(
        device: &VulkanDevice,
        desc: &api::AccelerationDesc<Vulkan>,
    ) -> Result<api::AccelerationSizes> {
        acceleration::sizes(device, desc, false)
    }
    fn create_acceleration(
        device: &VulkanDevice,
        desc: &api::AccelerationDesc<Vulkan>,
    ) -> Result<VulkanAcceleration> {
        acceleration::create(device, desc, false)
    }
    fn compactable_sizes(
        device: &VulkanDevice,
        desc: &api::AccelerationDesc<Vulkan>,
    ) -> Result<api::AccelerationSizes> {
        acceleration::sizes(device, desc, true)
    }
    fn create_compactable_acceleration(
        device: &VulkanDevice,
        desc: &api::AccelerationDesc<Vulkan>,
    ) -> Result<VulkanAcceleration> {
        acceleration::create(device, desc, true)
    }
    fn build_acceleration(
        encoder: &mut VulkanEncoder,
        dst: &VulkanAcceleration,
        scratch: &VulkanBuffer,
        desc: &api::AccelerationDesc<Vulkan>,
    ) -> Result<()> {
        acceleration::record_build(encoder, dst, scratch, desc, false)
    }
    fn clone_acceleration(
        encoder: &mut VulkanEncoder,
        dst: &VulkanAcceleration,
        src: &VulkanAcceleration,
    ) -> Result<()> {
        copy::record_clone(encoder, dst, src)
    }
    fn update_acceleration(
        encoder: &mut VulkanEncoder,
        dst: &VulkanAcceleration,
        scratch: &VulkanBuffer,
        desc: &api::AccelerationDesc<Vulkan>,
    ) -> Result<()> {
        acceleration::record_build(encoder, dst, scratch, desc, true)
    }
    fn snapshot_indices(
        encoder: &mut VulkanEncoder,
        source: &VulkanBuffer,
        range: std::ops::Range<u64>,
    ) -> Result<Self::NativeIndexSnapshot> {
        let snapshot = index_snapshot::record(encoder, source, range)?;
        encoder.ray_ops.push(RecordedRayOp::Initialize {
            input: snapshot.id.clone(),
            segment: encoder.external_segments.len(),
        });
        Ok(snapshot)
    }
    fn gpu_tlas_pack_cost(
        device: &VulkanDevice,
        count: u32,
        blas_count: u32,
    ) -> Result<api::GpuTlasPackCost> {
        gpu_tlas::pack_cost(device, count, blas_count)
    }
    fn gpu_tlas_sizes(
        device: &VulkanDevice,
        layout: api::GpuTlasLayout,
    ) -> Result<api::AccelerationSizes> {
        acceleration::gpu_tlas_sizes(device, layout)
    }
    fn create_gpu_tlas(
        device: &VulkanDevice,
        layout: api::GpuTlasLayout,
    ) -> Result<VulkanAcceleration> {
        let size = acceleration::gpu_tlas_sizes(device, layout)?.storage_bytes;
        acceleration::allocate(device, size, true, false)
    }
    fn pack_tlas_instances(
        encoder: &mut VulkanEncoder,
        desc: &api::GpuTlasPackDesc<'_, Vulkan>,
    ) -> Result<Self::NativePackedTlas> {
        let packed = gpu_tlas::record(encoder, desc)?;
        encoder.ray_ops.push(RecordedRayOp::Initialize {
            input: packed.id.clone(),
            segment: encoder.external_segments.len(),
        });
        Ok(packed)
    }
    fn trace_support(table: &api::ShaderTable<Vulkan>, dims: [u32; 3]) -> Result<()> {
        trace::support(table, dims)
    }
    fn trace(
        encoder: &mut VulkanEncoder,
        pipeline: &VulkanRayPipeline,
        table: &api::ShaderTable<Vulkan>,
        dims: [u32; 3],
    ) -> Result<()> {
        trace::record(encoder, pipeline, table, dims)
    }
}
