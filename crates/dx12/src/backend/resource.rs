//! Resource capability checks and native resource creation entry points.
//!
//! Creation delegates views, descriptors and textures to their native owners.
//! This module validates buffer memory classes and sizes without inferring
//! resource uses, scheduling commands, or maintaining resource states.

use super::memory::AllocationRoute;
use super::*;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
};

#[cfg(all(test, feature = "hardware-tests"))]
#[path = "../tests/backend/cpu_visible_placement.rs"]
mod cpu_visible_placement;

impl fluxel_rhi_core::backend::ResourceBackend for Dx12 {
    fn check_resource_device(device: &Dx12Device) -> Result<()> {
        device.require_active()
    }

    fn index_buffer_view_support(
        buffer: &Dx12Buffer,
        range: std::ops::Range<u64>,
        format: api::IndexFormat,
    ) -> Result<()> {
        let size = range
            .end
            .checked_sub(range.start)
            .ok_or(Error::InvalidRange)?;
        super::encoder::index_view::validate(buffer, range.start, size, format).map(drop)
    }

    fn storage_buffer_view_support(
        buffer: &super::Dx12Buffer,
        range: std::ops::Range<u64>,
        view: api::StorageBufferView,
        access: api::StorageAccess,
    ) -> Result<()> {
        super::descriptor::storage_view_range(
            buffer,
            range,
            view,
            access != api::StorageAccess::Read,
        )
        .map(drop)
    }

    fn buffer_properties(buffer: &Dx12Buffer) -> Option<api::BufferProperties> {
        Some(api::BufferProperties {
            size: buffer.size,
            usage: buffer.usage,
            memory: buffer.memory,
        })
    }

    fn buffer_support(
        device: &Dx12Device,
        desc: &api::BufferDesc,
    ) -> api::Support<api::BufferSupport> {
        if desc.size == 0 {
            api::Support::Unsupported("zero-sized buffers")
        } else if desc.size > device.0.max_buffer_bytes {
            api::Support::Unsupported("DX12 buffer size limit")
        } else if desc.usage.contains(api::BufferUsage::UNIFORM)
            && desc
                .size
                .checked_add(255)
                .map(|size| size & !255)
                .is_none_or(|size| size > device.0.max_buffer_bytes)
        {
            api::Support::Unsupported("DX12 padded uniform buffer size limit")
        } else if matches!(desc.memory, api::MemoryClass::Readback) {
            let readback_writes = api::BufferUsage::COPY_DST.0 | api::BufferUsage::QUERY_RESOLVE.0;
            if desc.usage.contains(api::BufferUsage::MAP_READ)
                && desc.usage.0 & readback_writes != 0
                && desc.usage.0 & !(readback_writes | api::BufferUsage::MAP_READ.0) == 0
            {
                api::Support::Supported(api::BufferSupport {
                    alignment: 1,
                    max_size: device.0.max_buffer_bytes,
                })
            } else {
                api::Support::Unsupported("DX12 readback buffer usage")
            }
        } else if matches!(desc.memory, api::MemoryClass::Upload) {
            let allowed = api::BufferUsage::MAP_WRITE.0
                | api::BufferUsage::COPY_SRC.0
                | api::BufferUsage::VERTEX.0
                | api::BufferUsage::INDEX.0
                | api::BufferUsage::UNIFORM.0
                | api::BufferUsage::INDIRECT.0
                | api::BufferUsage::STORAGE.0
                | api::BufferUsage::ACCEL_BUILD_INPUT.0
                | api::BufferUsage::SHADER_TABLE.0;
            if desc.usage.0
                & (api::BufferUsage::ACCEL_BUILD_INPUT.0 | api::BufferUsage::SHADER_TABLE.0)
                != 0
                && device.0.ray_device.is_none()
            {
                api::Support::Unsupported("DX12 ray tracing tier 1.0")
            } else if desc.usage.contains(api::BufferUsage::MAP_WRITE)
                && desc.usage.0 & !allowed == 0
            {
                api::Support::Supported(api::BufferSupport {
                    alignment: 1,
                    max_size: device.0.max_buffer_bytes,
                })
            } else {
                api::Support::Unsupported("DX12 upload buffer usage")
            }
        } else if desc.usage.0
            & (api::BufferUsage::ACCEL_BUILD_INPUT.0
                | api::BufferUsage::ACCEL_SCRATCH.0
                | api::BufferUsage::SHADER_TABLE.0)
            != 0
            && device.0.ray_device.is_none()
        {
            api::Support::Unsupported("DX12 ray tracing tier 1.0")
        } else if desc.usage.0
            & !(api::BufferUsage::VERTEX.0
                | api::BufferUsage::INDEX.0
                | api::BufferUsage::UNIFORM.0
                | api::BufferUsage::STORAGE.0
                | api::BufferUsage::COPY_DST.0
                | api::BufferUsage::COPY_SRC.0
                | api::BufferUsage::INDIRECT.0
                | api::BufferUsage::QUERY_RESOLVE.0
                | api::BufferUsage::ACCEL_BUILD_INPUT.0
                | api::BufferUsage::ACCEL_SCRATCH.0
                | api::BufferUsage::SHADER_TABLE.0)
            != 0
        {
            api::Support::Unsupported("DX12 buffer usage")
        } else {
            api::Support::Supported(api::BufferSupport {
                alignment: 1,
                max_size: device.0.max_buffer_bytes,
            })
        }
    }
    fn texture_support(
        device: &Dx12Device,
        desc: &api::TextureDesc,
    ) -> api::Support<api::TextureSupport> {
        texture::support(device, desc)
    }
    fn create_buffer(device: &Dx12Device, desc: &api::BufferDesc) -> Result<Dx12Buffer> {
        if let api::Support::Unsupported(reason) =
            <Self as fluxel_rhi_core::backend::ResourceBackend>::buffer_support(device, desc)
        {
            return Err(Error::Unsupported(reason));
        }
        let heap_type = match desc.memory {
            api::MemoryClass::Device => D3D12_HEAP_TYPE_DEFAULT,
            api::MemoryClass::Upload => D3D12_HEAP_TYPE_UPLOAD,
            api::MemoryClass::Readback => D3D12_HEAP_TYPE_READBACK,
        };
        allocate_buffer(
            device,
            desc,
            standard_heap_properties(heap_type),
            AllocationRoute::Automatic,
        )
    }

    fn create_gpu_upload_buffer(device: &Dx12Device, desc: &api::BufferDesc) -> Result<Dx12Buffer> {
        if !device.0.gpu_upload_buffers {
            return Err(Error::Unsupported("DX12 GPU upload heaps"));
        }
        if desc.memory != api::MemoryClass::Upload {
            return Err(Error::Unsupported(
                "DX12 GPU upload buffers require write mapping",
            ));
        }
        if let api::Support::Unsupported(reason) = Self::buffer_support(device, desc) {
            return Err(Error::Unsupported(reason));
        }
        allocate_buffer(
            device,
            desc,
            standard_heap_properties(D3D12_HEAP_TYPE_GPU_UPLOAD),
            AllocationRoute::Committed,
        )
    }

    fn custom_cpu_visible_buffer_support(
        device: &Dx12Device,
        memory: api::MemoryClass,
        cache: api::CpuVisibleBufferCache,
        pool: api::CpuVisibleBufferPool,
    ) -> api::Support<()> {
        match device.0.cpu_visible_heaps.select(memory, cache, pool) {
            Ok(_) => api::Support::Supported(()),
            Err(reason) => api::Support::Unsupported(reason),
        }
    }

    fn create_custom_cpu_visible_buffer(
        device: &Dx12Device,
        desc: &api::BufferDesc,
        cache: api::CpuVisibleBufferCache,
        pool: api::CpuVisibleBufferPool,
    ) -> Result<Dx12Buffer> {
        let heap = device
            .0
            .cpu_visible_heaps
            .select(desc.memory, cache, pool)
            .map_err(Error::Unsupported)?;
        if let api::Support::Unsupported(reason) = Self::buffer_support(device, desc) {
            return Err(Error::Unsupported(reason));
        }
        allocate_buffer(device, desc, heap, AllocationRoute::Committed)
    }

    fn create_texture(device: &Dx12Device, desc: &api::TextureDesc) -> Result<Dx12Texture> {
        texture::create(device, desc)
    }
    fn create_view(
        device: &Dx12Device,
        texture: &Dx12Texture,
        desc: &api::TextureViewDesc,
    ) -> Result<Dx12TextureView> {
        texture::create_view(device, texture, desc)
    }
    fn texture_view_support(
        device: &Dx12Device,
        texture: &Dx12Texture,
        desc: &api::TextureViewDesc,
    ) -> Result<()> {
        texture::view_support(device, texture, desc)
    }
    fn texture_view_usage_support(
        device: &Dx12Device,
        texture: &Dx12Texture,
        desc: &api::TextureViewDesc,
        usage: api::TextureUsage,
    ) -> Result<()> {
        texture::view_usage_support(device, texture, desc, usage)
    }
    fn texture_3d_attachment_slice_support(
        device: &Dx12Device,
        texture: &Dx12Texture,
        desc: &api::TextureViewDesc,
        depth_slice: u32,
    ) -> Result<()> {
        texture::volume_attachment_slice_support(device, texture, desc, depth_slice)
    }
    fn create_texture_3d_attachment_slice(
        device: &Dx12Device,
        texture: &Dx12Texture,
        desc: &api::TextureViewDesc,
        depth_slice: u32,
    ) -> Result<Dx12TextureView> {
        texture::create_volume_attachment_slice(device, texture, desc, depth_slice)
    }
    fn create_texture_view_with_usage(
        device: &Dx12Device,
        texture: &Dx12Texture,
        desc: &api::TextureViewDesc,
        usage: api::TextureUsage,
    ) -> Result<Dx12TextureView> {
        texture::create_view_with_usage(device, texture, desc, usage)
    }
    fn sampled_texture_view_support(
        device: &Dx12Device,
        texture: &Dx12Texture,
        desc: &api::TextureViewDesc,
        _mapping: api::TextureComponentMapping,
    ) -> Result<()> {
        texture::sampled_view_support(device, texture, desc)
    }
    fn create_sampled_texture_view(
        device: &Dx12Device,
        texture: &Dx12Texture,
        desc: &api::TextureViewDesc,
        mapping: api::TextureComponentMapping,
    ) -> Result<Dx12TextureView> {
        texture::create_sampled_view(device, texture, desc, mapping)
    }
    fn sampler_support(device: &Dx12Device, desc: &api::SamplerDesc) -> Result<()> {
        sampler::sampler_support(device, desc)
    }
    fn create_sampler(device: &Dx12Device, desc: &api::SamplerDesc) -> Result<Dx12Sampler> {
        sampler::create_sampler(device, desc)
    }
    fn create_bind_group_layout(
        device: &Dx12Device,
        desc: &api::BindGroupLayoutDesc,
    ) -> Result<Dx12BindGroupLayout> {
        descriptor::create_bind_group_layout(device, desc)
    }
    fn bind_group_layout_support(
        device: &Dx12Device,
        desc: &api::BindGroupLayoutDesc,
    ) -> Result<()> {
        descriptor::bind_group_layout_support(device, desc)
    }
    fn create_bind_group(
        device: &Dx12Device,
        desc: &api::BindGroupDesc<'_, Self>,
    ) -> Result<Dx12BindGroup> {
        descriptor::create_bind_group(device, desc)
    }
    fn create_pipeline_layout(
        device: &Dx12Device,
        desc: &api::PipelineLayoutDesc<'_, Self>,
    ) -> Result<Dx12PipelineLayout> {
        pipeline::create_pipeline_layout(device, desc, None)
    }
    fn pipeline_layout_support(
        device: &Dx12Device,
        desc: &api::PipelineLayoutDesc<'_, Self>,
    ) -> Result<()> {
        pipeline::pipeline_layout_support(device, desc, None)
    }
    fn pipeline_layout_native_register_support(
        device: &Dx12Device,
        desc: &api::PipelineLayoutDesc<'_, Self>,
        registers: &[api::NativeBindingRegister],
    ) -> Result<()> {
        pipeline::pipeline_layout_support(device, desc, Some(registers))
    }
    fn create_pipeline_layout_with_native_registers(
        device: &Dx12Device,
        desc: &api::PipelineLayoutDesc<'_, Self>,
        registers: &[api::NativeBindingRegister],
    ) -> Result<Dx12PipelineLayout> {
        pipeline::create_pipeline_layout(device, desc, Some(registers))
    }
}

fn standard_heap_properties(heap_type: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

pub(super) fn create_committed_buffer(
    device: &Dx12Device,
    desc: &api::BufferDesc,
) -> Result<Dx12Buffer> {
    use fluxel_rhi_core::backend::ResourceBackend;
    device.require_active()?;
    if desc.memory != api::MemoryClass::Device {
        return Err(Error::Unsupported(
            "DX12 committed default buffer memory class",
        ));
    }
    if let api::Support::Unsupported(reason) = Dx12::buffer_support(device, desc) {
        return Err(Error::Unsupported(reason));
    }
    allocate_buffer(
        device,
        desc,
        standard_heap_properties(D3D12_HEAP_TYPE_DEFAULT),
        AllocationRoute::Committed,
    )
}

pub(super) fn create_shared_buffer(
    device: &Dx12Device,
    desc: &api::BufferDesc,
) -> Result<Dx12Buffer> {
    allocate_buffer(
        device,
        desc,
        standard_heap_properties(D3D12_HEAP_TYPE_DEFAULT),
        AllocationRoute::Shared,
    )
}

fn allocate_buffer(
    device: &Dx12Device,
    desc: &api::BufferDesc,
    heap: D3D12_HEAP_PROPERTIES,
    route: AllocationRoute,
) -> Result<Dx12Buffer> {
    let (native, allocation_size, initial_state) = memory::buffer_desc(desc)?;
    if allocation_size > device.0.max_buffer_bytes {
        return Err(Error::InvalidRange);
    }
    let pooled = if route != AllocationRoute::Automatic {
        None
    } else {
        let class_bits = memory::buffer_class_bits(device, desc.memory);
        let class = (0..64)
            .find(|bit| class_bits & (1u64 << bit) != 0)
            .ok_or(Error::Unsupported("DX12 buffer heap class"))?;
        let requirements = memory::requirements(device, &native, class_bits)?;
        device
            .0
            .default_resources
            .allocate(class, requirements.size, requirements.alignment)?
    };
    let (resource, default_allocation, backing_heap): (ID3D12Resource, _, _) =
        if let Some(pool) = pooled {
            let mut resource = None;
            // SAFETY: the pool allocation satisfies the native allocation
            // size/alignment and heap class requirements for this buffer.
            let placed = unsafe {
                device.0.native.CreatePlacedResource(
                    &pool.heap,
                    pool.offset,
                    &native,
                    initial_state,
                    None,
                    &mut resource,
                )
            };
            match placed {
                Ok(()) => (
                    resource.ok_or(Error::OutOfMemory)?,
                    Some(pool.lease),
                    Some(pool.heap),
                ),
                Err(error) if memory::is_out_of_memory(&error) => {
                    drop(pool);
                    let mut resource = None;
                    // SAFETY: the original resource descriptor remains valid;
                    // a committed allocation is the OOM fallback for paging.
                    unsafe {
                        device.0.native.CreateCommittedResource(
                            &heap,
                            D3D12_HEAP_FLAG_NONE,
                            &native,
                            initial_state,
                            None,
                            &mut resource,
                        )
                    }
                    .map_err(native_error)?;
                    (resource.ok_or(Error::OutOfMemory)?, None, None)
                }
                Err(error) => return Err(native_error(error)),
            }
        } else {
            let mut resource = None;
            // SAFETY: heap and buffer descriptors are initialized local values;
            // D3D12 writes the owned resource COM interface into `resource` only.
            unsafe {
                device.0.native.CreateCommittedResource(
                    &heap,
                    route.committed_flags(),
                    &native,
                    initial_state,
                    None,
                    &mut resource,
                )
            }
            .map_err(native_error)?;
            (resource.ok_or(Error::OutOfMemory)?, None, None)
        };
    set_debug_name(&resource, desc.label.as_deref());
    Ok(Dx12Buffer {
        resource,
        size: desc.size,
        allocation_size,
        mapped: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        usage: desc.usage,
        memory: desc.memory,
        owns_residency: route != AllocationRoute::Shared
            && backing_heap.is_none()
            && heap.Type == D3D12_HEAP_TYPE_DEFAULT,
        cpu_heap_access: None,
        indirect_signatures: device.0.indirect_signatures.clone(),
        backing_heap,
        default_allocation,
    })
}
