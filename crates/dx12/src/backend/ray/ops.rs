//! Ray domain operations on a direct command list.
use super::super::{
    Dx12, Dx12Acceleration, Dx12BindGroup, Dx12Buffer, Dx12Device, Dx12RayPipeline,
    encoder::Dx12Encoder,
};
use fluxel_rhi_core::api::{self, Error, Result};
use std::sync::Arc;
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

pub struct Ray;
impl fluxel_rhi_core::backend::RayOps<Dx12> for Ray {
    const AVAILABLE: bool = true;
    const EMPTY_DISPATCH: bool = true;
    const ZERO_STRIDE_SHADER_TABLES: bool = true;
    const ACCELERATION_CLONE_AVAILABLE: bool = true;
    const INDEX_SNAPSHOTS_AVAILABLE: bool = true;
    type NativeIndexSnapshot = super::index_snapshot::Dx12IndexSnapshot;
    type NativePackedTlas = super::gpu_tlas::Dx12PackedTlas;
    const GPU_TLAS_AVAILABLE: bool = true;
    fn pipeline_support(device: &Dx12Device, desc: &api::RayPipelineDesc<Dx12>) -> Result<()> {
        super::pipeline::pipeline_support(device, desc)
    }
    type PipelineFuture<'a> = super::super::pipeline::worker::ColdFuture<Dx12RayPipeline>;
    fn create_pipeline<'a>(
        device: &'a Dx12Device,
        desc: &'a api::RayPipelineDesc<Dx12>,
    ) -> Self::PipelineFuture<'a> {
        let device = (*device).clone();
        let desc = (*desc).clone();
        super::super::pipeline::worker::submit(move || {
            super::pipeline::create_pipeline(&device, &desc)
        })
    }
    fn set_pipeline(encoder: &mut Dx12Encoder, pipeline: &Dx12RayPipeline) -> Result<()> {
        let list = encoder
            .list
            .cast::<ID3D12GraphicsCommandList4>()
            .map_err(super::super::native_error)?;
        // SAFETY: the pipeline owns the state object and root signature and
        // the encoder retains it until its submission has completed.
        unsafe {
            list.SetComputeRootSignature(&pipeline.0.layout.compute_root);
            list.SetPipelineState1(&pipeline.0.state);
        }
        if !encoder
            .ray_pipeline
            .as_ref()
            .is_some_and(|old| old.0.layout.compute_root == pipeline.0.layout.compute_root)
        {
            encoder.compute_snapshot = Default::default();
        }
        encoder.ray_pipeline = Some(pipeline.clone());
        encoder.ray_pipelines.push(pipeline.clone());
        encoder.compute_pipeline = None;
        encoder.pipeline = None;
        encoder.mesh_pipeline = None;
        Ok(())
    }
    fn set_bind_group(
        encoder: &mut Dx12Encoder,
        slot: u32,
        group: &Dx12BindGroup,
        offsets: &[u32],
    ) -> Result<()> {
        let layout = encoder
            .ray_pipeline
            .as_ref()
            .ok_or(Error::InvalidState)?
            .0
            .layout
            .clone();
        super::super::compute::bind_compute_group(encoder, &layout, slot, group, offsets)
    }

    fn shader_table_properties(device: &Dx12Device) -> Result<api::ShaderTableProperties> {
        super::ray_device(device)?;
        Ok(api::ShaderTableProperties {
            identifier_size: D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES,
            record_alignment: D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT,
            table_alignment: D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT,
            max_record_stride: D3D12_RAYTRACING_MAX_SHADER_RECORD_STRIDE,
        })
    }
    fn shader_group_identifier(
        device: &Dx12Device,
        pipeline: &Dx12RayPipeline,
        index: u32,
    ) -> Result<Vec<u8>> {
        super::ray_device(device)?;
        super::pipeline::identifier(pipeline, index)
    }
    fn acceleration_sizes(
        device: &Dx12Device,
        desc: &api::AccelerationDesc<Dx12>,
    ) -> Result<api::AccelerationSizes> {
        super::sizes(device, desc, false)
    }
    fn compactable_sizes(
        device: &Dx12Device,
        desc: &api::AccelerationDesc<Dx12>,
    ) -> Result<api::AccelerationSizes> {
        super::sizes(device, desc, true)
    }
    fn create_compactable_acceleration(
        device: &Dx12Device,
        desc: &api::AccelerationDesc<Dx12>,
    ) -> Result<Dx12Acceleration> {
        super::create_acceleration(device, desc, true)
    }
    fn triangle_vertex_layout(
        device: &Dx12Device,
        format: api::VertexFormat,
    ) -> Result<api::AccelerationVertexLayout> {
        super::ray_device(device)?;
        super::geometry::triangle_vertex_layout(format, device.0.dxr_1_1).map(|(_, layout)| layout)
    }
    fn create_acceleration(
        device: &Dx12Device,
        desc: &api::AccelerationDesc<Dx12>,
    ) -> Result<Dx12Acceleration> {
        super::create_acceleration(device, desc, false)
    }
    fn build_acceleration(
        encoder: &mut Dx12Encoder,
        dst: &Dx12Acceleration,
        scratch: &Dx12Buffer,
        desc: &api::AccelerationDesc<Dx12>,
    ) -> Result<()> {
        super::build(encoder, dst, scratch, desc, false, None)
    }
    fn clone_acceleration(
        encoder: &mut Dx12Encoder,
        dst: &Dx12Acceleration,
        src: &Dx12Acceleration,
    ) -> Result<()> {
        super::copy::record_clone(encoder, dst, src)
    }
    fn snapshot_indices(
        encoder: &mut Dx12Encoder,
        source: &Dx12Buffer,
        range: std::ops::Range<u64>,
    ) -> Result<Self::NativeIndexSnapshot> {
        if encoder.predication_active {
            return Err(Error::InvalidState);
        }
        super::index_snapshot::record(encoder, source, range)
    }
    fn gpu_tlas_pack_cost(
        device: &Dx12Device,
        count: u32,
        blas_count: u32,
    ) -> Result<api::GpuTlasPackCost> {
        super::gpu_tlas::pack_cost(device, count, blas_count)
    }
    fn gpu_tlas_sizes(
        device: &Dx12Device,
        layout: api::GpuTlasLayout,
    ) -> Result<api::AccelerationSizes> {
        super::gpu_tlas::sizes(device, layout)
    }
    fn create_gpu_tlas(
        device: &Dx12Device,
        layout: api::GpuTlasLayout,
    ) -> Result<Dx12Acceleration> {
        let size = super::gpu_tlas::sizes(device, layout)?.storage_bytes;
        super::allocate_acceleration(device, size, true)
    }
    fn pack_tlas_instances(
        encoder: &mut Dx12Encoder,
        desc: &api::GpuTlasPackDesc<'_, Dx12>,
    ) -> Result<Self::NativePackedTlas> {
        if encoder.predication_active {
            return Err(Error::InvalidState);
        }
        super::gpu_tlas::pack(encoder, desc)
    }
    fn update_acceleration(
        encoder: &mut Dx12Encoder,
        dst: &Dx12Acceleration,
        scratch: &Dx12Buffer,
        desc: &api::AccelerationDesc<Dx12>,
    ) -> Result<()> {
        super::build(encoder, dst, scratch, desc, true, None)
    }
    fn build_with_size_output(
        encoder: &mut Dx12Encoder,
        dst: &Dx12Acceleration,
        scratch: &Dx12Buffer,
        desc: &api::AccelerationDesc<Dx12>,
        output: (&Dx12Buffer, u64, api::AccelerationSizeKind),
        refit: bool,
    ) -> Result<()> {
        super::build(encoder, dst, scratch, desc, refit, Some(output))
    }
    fn trace_support(table: &api::ShaderTable<Dx12>, dims: [u32; 3]) -> Result<()> {
        super::trace::prepare(table, dims).map(drop)
    }
    fn trace(
        encoder: &mut Dx12Encoder,
        pipeline: &Dx12RayPipeline,
        table: &api::ShaderTable<Dx12>,
        dims: [u32; 3],
    ) -> Result<()> {
        if !encoder
            .ray_pipeline
            .as_ref()
            .is_some_and(|bound| Arc::ptr_eq(&bound.0, &pipeline.0))
        {
            return Err(Error::InvalidState);
        }
        super::trace::dispatch(encoder, table, dims)
    }
}
