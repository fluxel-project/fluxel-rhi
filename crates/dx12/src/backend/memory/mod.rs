//! Explicit DX12 heap placement without allocation-policy ownership.
//!
//! A `Dx12Heap` owns one D3D12 heap and records its creating device and heap
//! class. Placed resources clone the COM heap into their native state, so a
//! caller may drop `MemoryHeap` after placement without invalidating queued
//! command work. Aliasing order remains an explicit Core barrier obligation.

pub(super) mod cpu_residency;
pub(super) mod cpu_visible;
mod default_pool;
pub(super) mod residency;
pub(super) use default_pool::{DefaultAllocationLease, DefaultResourcePool};

#[cfg(all(test, feature = "hardware-tests"))]
#[path = "../../tests/backend/memory/committed_residency_gpu.rs"]
mod committed_residency_tests;

#[cfg(all(test, feature = "hardware-tests"))]
#[path = "../../tests/backend/memory/cpu_heap_residency_pending_gpu.rs"]
mod cpu_heap_residency_pending_tests;

use super::{Dx12, Dx12Buffer, Dx12Device, Dx12DeviceState, Dx12Texture, texture};
use fluxel_rhi_core::api::{self, Error, MemorySnapshot, Result, Support};
use fluxel_rhi_core::backend::{
    MemoryBackend, MemoryObservationOps, NativeResidencyResource, ResourceBackend,
};
use std::sync::{Arc, atomic::AtomicBool};
use windows::Win32::Graphics::{
    Direct3D12::*,
    Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
};

const DEVICE_CLASS: u32 = 0;
const UPLOAD_CLASS: u32 = 1;
const READBACK_CLASS: u32 = 2;
const DEFAULT_BUFFER_CLASS: u32 = 3;
const DEFAULT_NON_RT_DS_TEXTURE_CLASS: u32 = 4;
const DEFAULT_RT_DS_TEXTURE_CLASS: u32 = 5;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AllocationRoute {
    Automatic,
    Committed,
    Shared,
}

impl AllocationRoute {
    pub(super) fn committed_flags(self) -> D3D12_HEAP_FLAGS {
        if self == Self::Shared {
            D3D12_HEAP_FLAG_SHARED
        } else {
            D3D12_HEAP_FLAG_NONE
        }
    }
}

/// Cold-path pool and DXGI process-segment observation.
pub struct MemoryObservation;

impl MemoryObservationOps<Dx12> for MemoryObservation {
    const AVAILABLE: bool = true;

    fn snapshot(device: &Dx12Device) -> Result<MemorySnapshot> {
        device.0.default_resources.snapshot()
    }

    fn allocator_free_ranges(device: &Dx12Device) -> Result<Option<api::AllocatorFreeRanges>> {
        device.0.default_resources.allocator_free_ranges().map(Some)
    }
}

/// Native heap retained by explicitly placed DX12 resources.
#[derive(Clone)]
pub struct Dx12Heap {
    heap: ID3D12Heap,
    device: Arc<Dx12DeviceState>,
    size: u64,
    class: u32,
    cpu_access: Option<Arc<cpu_residency::CpuHeapAccess>>,
}

fn properties(class: u32) -> Result<D3D12_HEAP_PROPERTIES> {
    let ty = match class {
        DEVICE_CLASS
        | DEFAULT_BUFFER_CLASS
        | DEFAULT_NON_RT_DS_TEXTURE_CLASS
        | DEFAULT_RT_DS_TEXTURE_CLASS => D3D12_HEAP_TYPE_DEFAULT,
        UPLOAD_CLASS => D3D12_HEAP_TYPE_UPLOAD,
        READBACK_CLASS => D3D12_HEAP_TYPE_READBACK,
        _ => return Err(Error::InvalidRange),
    };
    Ok(D3D12_HEAP_PROPERTIES {
        Type: ty,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    })
}

fn heap_flags(class: u32) -> Result<D3D12_HEAP_FLAGS> {
    match class {
        DEVICE_CLASS => Ok(D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES),
        UPLOAD_CLASS | READBACK_CLASS => Ok(D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS),
        DEFAULT_BUFFER_CLASS => Ok(D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS),
        DEFAULT_NON_RT_DS_TEXTURE_CLASS => Ok(D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES),
        DEFAULT_RT_DS_TEXTURE_CLASS => Ok(D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES),
        _ => Err(Error::InvalidRange),
    }
}

fn heap_alignment(class: u32) -> Result<u64> {
    match class {
        // These heap classes may contain MSAA resources, which require the
        // 4 MiB native heap alignment. Size need not be a multiple of it.
        DEVICE_CLASS | DEFAULT_RT_DS_TEXTURE_CLASS => {
            Ok(u64::from(D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT))
        }
        UPLOAD_CLASS | READBACK_CLASS | DEFAULT_BUFFER_CLASS | DEFAULT_NON_RT_DS_TEXTURE_CLASS => {
            Ok(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT))
        }
        _ => Err(Error::InvalidRange),
    }
}

fn heap_desc(device: &Dx12Device, desc: &api::HeapDesc) -> Result<D3D12_HEAP_DESC> {
    device.require_active()?;
    let class = desc.native_memory_class;
    let alignment = heap_alignment(class)?;
    // DX12 may round a non-aligned size up. Keep the caller's logical extent
    // while rejecting a request whose aligned native size cannot fit in u64.
    if desc.size == 0 || desc.size.checked_add(alignment - 1).is_none() {
        return Err(Error::InvalidRange);
    }
    if class == DEVICE_CLASS && !device.0.resource_heap_tier2 {
        return Err(Error::Unsupported(
            "DX12 mixed resource heap requires Resource Heap Tier 2",
        ));
    }
    Ok(D3D12_HEAP_DESC {
        SizeInBytes: desc.size,
        Properties: properties(class)?,
        Alignment: alignment,
        Flags: heap_flags(class)?,
    })
}

fn texture_placement(
    device: &Dx12Device,
    desc: &api::TextureDesc,
) -> Result<(texture::AllocationDesc, api::MemoryRequirements)> {
    device.require_active()?;
    if desc.usage.contains(api::TextureUsage::TRANSIENT_ATTACHMENT) {
        return Err(Error::InvalidState);
    }
    let allocation = texture::allocation_desc(device, desc)?;
    let requirements = requirements(
        device,
        &allocation.resource,
        texture_class_bits(device, &allocation.resource),
    )?;
    Ok((allocation, requirements))
}

fn default_class_bits(device: &Dx12Device, specific: u32) -> u64 {
    let specific = 1u64 << specific;
    if device.0.resource_heap_tier2 {
        specific | (1u64 << DEVICE_CLASS)
    } else {
        specific
    }
}

pub(super) fn buffer_class_bits(device: &Dx12Device, memory: api::MemoryClass) -> u64 {
    match memory {
        api::MemoryClass::Device => default_class_bits(device, DEFAULT_BUFFER_CLASS),
        api::MemoryClass::Upload => 1u64 << UPLOAD_CLASS,
        api::MemoryClass::Readback => 1u64 << READBACK_CLASS,
    }
}

pub(super) fn texture_class_bits(device: &Dx12Device, resource: &D3D12_RESOURCE_DESC) -> u64 {
    let specific = if resource
        .Flags
        .contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
        || resource
            .Flags
            .contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
    {
        DEFAULT_RT_DS_TEXTURE_CLASS
    } else {
        DEFAULT_NON_RT_DS_TEXTURE_CLASS
    };
    default_class_bits(device, specific)
}

pub(super) fn buffer_desc(
    desc: &api::BufferDesc,
) -> Result<(D3D12_RESOURCE_DESC, u64, D3D12_RESOURCE_STATES)> {
    let allocation_size = if desc.usage.contains(api::BufferUsage::UNIFORM) {
        desc.size.checked_add(255).ok_or(Error::InvalidRange)? & !255
    } else {
        desc.size
    };
    let upload = desc.memory == api::MemoryClass::Upload;
    let readback = desc.memory == api::MemoryClass::Readback;
    let flags = if !upload
        && (desc.usage.contains(api::BufferUsage::ACCEL_SCRATCH)
            || desc.usage.contains(api::BufferUsage::STORAGE))
    {
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    } else {
        D3D12_RESOURCE_FLAG_NONE
    };
    Ok((
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: allocation_size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
        },
        allocation_size,
        if readback {
            D3D12_RESOURCE_STATE_COPY_DEST
        } else if upload {
            D3D12_RESOURCE_STATE_GENERIC_READ
        } else {
            D3D12_RESOURCE_STATE_COMMON
        },
    ))
}

pub(super) fn requirements(
    device: &Dx12Device,
    desc: &D3D12_RESOURCE_DESC,
    native_type_bits: u64,
) -> Result<api::MemoryRequirements> {
    // SAFETY: descriptor is initialized and D3D12 copies it synchronously.
    let info = unsafe {
        device
            .0
            .native
            .GetResourceAllocationInfo(0, std::slice::from_ref(desc))
    };
    if info.SizeInBytes == 0 || info.SizeInBytes == u64::MAX || info.Alignment == 0 {
        return Err(Error::Unsupported("DX12 resource allocation requirements"));
    }
    Ok(api::MemoryRequirements {
        size: info.SizeInBytes,
        alignment: info.Alignment,
        native_type_bits,
        dedicated_only: false,
    })
}

pub(super) fn is_out_of_memory(error: &windows::core::Error) -> bool {
    error.code() == windows::Win32::Foundation::E_OUTOFMEMORY
}

fn validate(
    device: &Dx12Device,
    heap: &Dx12Heap,
    offset: u64,
    requirements: api::MemoryRequirements,
) -> Result<()> {
    if !Arc::ptr_eq(&device.0, &heap.device) {
        return Err(Error::WrongDevice);
    }
    if requirements.native_type_bits & (1u64 << heap.class) == 0 {
        return Err(Error::InvalidState);
    }
    if offset % requirements.alignment != 0
        || offset
            .checked_add(requirements.size)
            .is_none_or(|end| end > heap.size)
    {
        return Err(Error::InvalidRange);
    }
    Ok(())
}

fn committed_owner<'a>(
    device: &Dx12Device,
    resource: NativeResidencyResource<'a, Dx12>,
) -> Result<&'a ID3D12Resource> {
    let native = match resource {
        NativeResidencyResource::Buffer(buffer) if buffer.owns_residency => &buffer.resource,
        NativeResidencyResource::Texture(texture) if texture.0.owns_residency => {
            &texture.0.resource
        }
        _ => {
            return Err(Error::Unsupported(
                "DX12 resource does not own a committed default allocation",
            ));
        }
    };
    device.require_active()?;
    let mut owner: Option<ID3D12Device> = None;
    // SAFETY: the resource is live and the out parameter requests its base device interface.
    unsafe { native.GetDevice(&mut owner) }.map_err(super::native_error)?;
    if owner.as_ref() != Some(&device.0.native) {
        return Err(Error::WrongDevice);
    }
    Ok(native)
}

impl MemoryBackend for Dx12 {
    type NativeHeap = Dx12Heap;

    fn create_committed_buffer(device: &Dx12Device, desc: &api::BufferDesc) -> Result<Dx12Buffer> {
        super::resource::create_committed_buffer(device, desc)
    }

    fn create_committed_texture(
        device: &Dx12Device,
        desc: &api::TextureDesc,
    ) -> Result<Dx12Texture> {
        device.require_active()?;
        if desc.usage.contains(api::TextureUsage::TRANSIENT_ATTACHMENT) {
            return Err(Error::InvalidState);
        }
        texture::create_with_route(device, desc, AllocationRoute::Committed)
    }

    fn committed_residency_support(
        device: &Dx12Device,
        resource: NativeResidencyResource<'_, Self>,
    ) -> Result<()> {
        committed_owner(device, resource).map(drop)
    }

    fn make_committed_resident(
        device: &Dx12Device,
        resource: NativeResidencyResource<'_, Self>,
    ) -> Result<()> {
        residency::make_resident(device, committed_owner(device, resource)?)
    }

    fn enqueue_committed_residency(
        device: &Dx12Device,
        resource: NativeResidencyResource<'_, Self>,
        budget: api::ResidencyBudget,
    ) -> Result<super::encoder::Dx12Completion> {
        residency::enqueue(device, committed_owner(device, resource)?, budget)
    }

    unsafe fn evict_committed(
        device: &Dx12Device,
        resource: NativeResidencyResource<'_, Self>,
    ) -> Result<()> {
        let owner = committed_owner(device, resource)?;
        // SAFETY: this resource owns the checked same-device allocation. The
        // caller guarantees the reference and orders every use around eviction.
        unsafe { residency::evict(device, owner) }
    }

    fn heap_support(device: &Dx12Device, desc: &api::HeapDesc) -> Result<()> {
        heap_desc(device, desc).map(drop)
    }

    fn buffer_requirements(
        device: &Dx12Device,
        desc: &api::BufferDesc,
    ) -> Result<api::MemoryRequirements> {
        device.require_active()?;
        if !matches!(Self::buffer_support(device, desc), Support::Supported(_)) {
            return Err(Error::Unsupported("DX12 buffer descriptor"));
        }
        let (native, allocation_size, _) = buffer_desc(desc)?;
        if allocation_size > device.0.max_buffer_bytes {
            return Err(Error::InvalidRange);
        }
        requirements(device, &native, buffer_class_bits(device, desc.memory))
    }

    fn texture_requirements(
        device: &Dx12Device,
        desc: &api::TextureDesc,
    ) -> Result<api::MemoryRequirements> {
        texture_placement(device, desc).map(|(_, requirements)| requirements)
    }

    fn create_heap(device: &Dx12Device, desc: &api::HeapDesc) -> Result<Dx12Heap> {
        let native = heap_desc(device, desc)?;
        let mut heap = None;
        // SAFETY: descriptor is initialized and D3D12 writes a new owned COM
        // reference to `heap` on success.
        unsafe { device.0.native.CreateHeap(&native, &mut heap) }.map_err(super::native_error)?;
        Ok(Dx12Heap {
            heap: heap.ok_or(Error::OutOfMemory)?,
            device: device.0.clone(),
            size: desc.size,
            class: desc.native_memory_class,
            cpu_access: matches!(desc.native_memory_class, UPLOAD_CLASS | READBACK_CLASS)
                .then(|| Arc::new(cpu_residency::CpuHeapAccess::new())),
        })
    }

    fn heap_residency_support(device: &Dx12Device, heap: &Dx12Heap) -> Result<()> {
        device.require_active()?;
        if !Arc::ptr_eq(&device.0, &heap.device) {
            return Err(Error::WrongDevice);
        }
        Ok(())
    }

    fn make_heap_resident(device: &Dx12Device, heap: &Dx12Heap) -> Result<()> {
        Self::heap_residency_support(device, heap)?;
        let native = || residency::make_resident(device, &heap.heap);
        match &heap.cpu_access {
            Some(access) => access.make_resident(native),
            None => native(),
        }
    }

    unsafe fn evict_heap(device: &Dx12Device, heap: &Dx12Heap) -> Result<()> {
        Self::heap_residency_support(device, heap)?;
        let native = || {
            // SAFETY: the support check verified provenance, the access state
            // excludes Maps, and the caller guarantees GPU ordering.
            unsafe { residency::evict(device, &heap.heap) }
        };
        match &heap.cpu_access {
            Some(access) => access.evict(native),
            None => native(),
        }
    }

    fn enqueue_heap_residency(
        device: &Dx12Device,
        heap: &Dx12Heap,
        budget: api::ResidencyBudget,
    ) -> Result<super::encoder::Dx12Completion> {
        Self::heap_residency_support(device, heap)?;
        let native = || residency::enqueue(device, &heap.heap, budget);
        match &heap.cpu_access {
            Some(access) => access.enqueue(native),
            None => native(),
        }
    }

    fn place_buffer(
        device: &Dx12Device,
        heap: &Dx12Heap,
        offset: u64,
        desc: &api::BufferDesc,
    ) -> Result<Dx12Buffer> {
        let requirements = Self::buffer_requirements(device, desc)?;
        validate(device, heap, offset, requirements)?;
        let (native, allocation_size, initial_state) = buffer_desc(desc)?;
        let mut resource = None;
        // SAFETY: heap device identity, resource requirements, offset and
        // range were checked above; D3D12 writes only the owned COM output.
        unsafe {
            device.0.native.CreatePlacedResource(
                &heap.heap,
                offset,
                &native,
                initial_state,
                None,
                &mut resource,
            )
        }
        .map_err(super::native_error)?;
        let resource: ID3D12Resource = resource.ok_or(Error::OutOfMemory)?;
        super::set_debug_name(&resource, desc.label.as_deref());
        Ok(Dx12Buffer {
            resource,
            size: desc.size,
            allocation_size,
            mapped: Arc::new(AtomicBool::new(false)),
            usage: desc.usage,
            memory: desc.memory,
            owns_residency: false,
            cpu_heap_access: heap
                .cpu_access
                .as_ref()
                .map(|access| (access.clone(), offset)),
            indirect_signatures: device.0.indirect_signatures.clone(),
            backing_heap: Some(heap.heap.clone()),
            default_allocation: None,
        })
    }

    fn place_texture(
        device: &Dx12Device,
        heap: &Dx12Heap,
        offset: u64,
        desc: &api::TextureDesc,
    ) -> Result<Dx12Texture> {
        let (allocation, requirements) = texture_placement(device, desc)?;
        validate(device, heap, offset, requirements)?;
        let mut resource = None;
        // SAFETY: heap device identity, allocation metadata and range have
        // been validated; the clear metadata is owned for this call.
        unsafe {
            device.0.native.CreatePlacedResource(
                &heap.heap,
                offset,
                &allocation.resource,
                allocation.initial_state,
                allocation.clear.as_ref().map(|clear| clear as *const _),
                &mut resource,
            )
        }
        .map_err(super::native_error)?;
        let resource: ID3D12Resource = resource.ok_or(Error::OutOfMemory)?;
        super::set_debug_name(&resource, desc.label.as_deref());
        Ok(Dx12Texture(Arc::new(texture::TextureState {
            resource,
            default_allocation: None,
            backing_heap: Some(heap.heap.clone()),
            owns_residency: false,
            desc: desc.clone(),
            sparse: None,
        })))
    }
}
