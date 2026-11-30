//! Native allocation provenance at the public committed residency boundary.

use super::Dx12;
use crate::Dx12Instance;
use fluxel_rhi_core::api::*;

#[path = "../support.rs"]
mod support;
use support::block;

const NOT_COMMITTED: Error =
    Error::Unsupported("DX12 resource does not own a committed default allocation");

fn open() -> Device<Dx12> {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().committed_resource_residency);
    device
}

fn buffer_desc() -> BufferDesc {
    BufferDesc {
        label: None,
        size: 4096,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    }
}

fn texture_desc() -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [256, 256, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        view_formats: vec![],
    }
}

#[test]
fn explicit_committed_creation_bypasses_pool_and_placed_ownership() {
    let device = open();
    let buffer_desc = buffer_desc();
    let texture_desc = texture_desc();
    let memory = device.memory().unwrap();
    let observation = device.memory_observation().unwrap();
    let pool = || observation.snapshot().unwrap().allocator.unwrap();

    let automatic_buffer = device.create_buffer(&buffer_desc).unwrap();
    let automatic_texture = device.create_texture(&texture_desc).unwrap();
    // SAFETY: the native state is inspected without altering either allocation.
    let automatic_buffer_native = unsafe { automatic_buffer.native_ref() };
    // SAFETY: the texture handle remains live throughout the inspection.
    let automatic_texture_native = unsafe { automatic_texture.native_ref() };
    assert!(automatic_buffer_native.default_allocation.is_some());
    assert!(automatic_buffer_native.backing_heap.is_some());
    assert!(automatic_texture_native.0.default_allocation.is_some());
    assert!(automatic_texture_native.0.backing_heap.is_some());
    for resource in [
        ResidencyResource::Buffer(&automatic_buffer),
        ResidencyResource::Texture(&automatic_texture),
    ] {
        assert_eq!(
            memory.committed_residency_support(resource),
            Err(NOT_COMMITTED)
        );
    }
    let before_explicit = pool();

    let buffer = memory.committed_buffer(&buffer_desc).unwrap();
    let texture = memory.committed_texture(&texture_desc).unwrap();
    // SAFETY: inspect the allocation route of the still-owned native resource.
    let buffer_native = unsafe { buffer.native_ref() };
    // SAFETY: inspect the allocation route of the still-owned native resource.
    let texture_native = unsafe { texture.native_ref() };
    assert!(buffer_native.owns_residency);
    assert!(buffer_native.default_allocation.is_none());
    assert!(buffer_native.backing_heap.is_none());
    assert!(texture_native.0.owns_residency);
    assert!(texture_native.0.default_allocation.is_none());
    assert!(texture_native.0.backing_heap.is_none());
    assert_eq!(before_explicit, pool());
    memory
        .committed_residency_support(ResidencyResource::Buffer(&buffer))
        .unwrap();
    memory
        .committed_residency_support(ResidencyResource::Texture(&texture))
        .unwrap();

    let buffer_layout = memory.buffer_requirements(&buffer_desc).unwrap();
    let texture_layout = memory.texture_requirements(&texture_desc).unwrap();
    let buffer_heap = memory
        .heap(&HeapDesc {
            size: buffer_layout.size,
            native_memory_class: buffer_layout.native_type_bits.ilog2(),
        })
        .unwrap();
    let texture_heap = memory
        .heap(&HeapDesc {
            size: texture_layout.size,
            native_memory_class: texture_layout.native_type_bits.ilog2(),
        })
        .unwrap();
    let placed_buffer = memory.place_buffer(&buffer_heap, 0, &buffer_desc).unwrap();
    let placed_texture = memory
        .place_texture(&texture_heap, 0, &texture_desc)
        .unwrap();
    for resource in [
        ResidencyResource::Buffer(&placed_buffer),
        ResidencyResource::Texture(&placed_texture),
    ] {
        assert_eq!(
            memory.committed_residency_support(resource),
            Err(NOT_COMMITTED)
        );
    }
    println!("explicit buffer and texture used owned committed allocations without a pool lease");
}

#[test]
fn only_owned_default_allocations_are_admitted() {
    let device = open();
    let importer = open();
    let memory = device.memory().unwrap();
    let importer_memory = importer.memory().unwrap();
    for (class, usage) in [
        (
            MemoryClass::Upload,
            BufferUsage::MAP_WRITE | BufferUsage::COPY_SRC,
        ),
        (
            MemoryClass::Readback,
            BufferUsage::MAP_READ | BufferUsage::COPY_DST,
        ),
    ] {
        let desc = BufferDesc {
            memory: class,
            usage,
            ..buffer_desc()
        };
        let buffer = device.create_buffer(&desc).unwrap();
        assert_eq!(
            memory.committed_residency_support(ResidencyResource::Buffer(&buffer)),
            Err(NOT_COMMITTED)
        );
        assert!(matches!(
            memory.committed_buffer(&desc),
            Err(Error::Unsupported("committed default buffers"))
        ));
    }
    let transient = TextureDesc {
        usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::TRANSIENT_ATTACHMENT,
        ..texture_desc()
    };
    assert!(matches!(
        memory.committed_texture(&transient),
        Err(Error::InvalidState)
    ));

    if let Some(sparse) = device.sparse() {
        let reserved = sparse.texture(&texture_desc()).unwrap();
        assert_eq!(
            memory.committed_residency_support(ResidencyResource::Texture(&reserved)),
            Err(NOT_COMMITTED)
        );
    } else {
        eprintln!("SKIP: reserved texture requires tiled resources");
    }

    let external = device.external().unwrap();
    let receiving = importer.external().unwrap();
    let buffer_desc = buffer_desc();
    let (export_buffer, handle) = external.create_shared_buffer(&buffer_desc).unwrap();
    // SAFETY: the handle and exact descriptor came from this producer on the
    // same adapter. Neither side submits work or accesses the allocation.
    let import_buffer = unsafe {
        receiving.import_memory(
            handle,
            &ExternalResourceDesc {
                size: buffer_desc.size,
                offset: 0,
                usage: buffer_desc.usage,
            },
        )
    }
    .unwrap();
    let exported = external.buffer(&export_buffer).unwrap();
    let imported = receiving.buffer(&import_buffer).unwrap();
    assert_eq!(
        memory.committed_residency_support(ResidencyResource::Buffer(&exported)),
        Err(NOT_COMMITTED)
    );
    assert_eq!(
        importer_memory.committed_residency_support(ResidencyResource::Buffer(&imported)),
        Err(NOT_COMMITTED)
    );

    let texture_desc = texture_desc();
    let (export_texture, handle) = external.create_shared_texture(&texture_desc).unwrap();
    // SAFETY: exact producer handle/descriptor on the same adapter, with no
    // queue access or ownership transfer needed for this admission check.
    let import_texture = unsafe { receiving.import_texture(handle, &texture_desc) }.unwrap();
    let exported = external.texture(&export_texture).unwrap();
    let imported = receiving.texture(&import_texture).unwrap();
    assert_eq!(
        memory.committed_residency_support(ResidencyResource::Texture(&exported)),
        Err(NOT_COMMITTED)
    );
    assert_eq!(
        importer_memory.committed_residency_support(ResidencyResource::Texture(&imported)),
        Err(NOT_COMMITTED)
    );

    let foreign = memory.committed_buffer(&buffer_desc).unwrap();
    let target = || ResidencyResource::Buffer(&foreign);
    assert_eq!(
        importer_memory.committed_residency_support(target()),
        Err(Error::WrongDevice)
    );
    assert_eq!(
        importer_memory.make_committed_resident(target()),
        Err(Error::WrongDevice)
    );
    assert!(matches!(
        importer_memory.enqueue_committed_residency(target(), ResidencyBudget::AllowOverBudget),
        Err(Error::WrongDevice)
    ));
    assert!(matches!(
        importer_memory
            .enqueue_committed_residency_for_queue(target(), ResidencyBudget::DenyOverBudget),
        Err(Error::WrongDevice)
    ));
    // SAFETY: this valid resource still has its initial reference and has never
    // been used. The chosen domain must refuse its foreign device identity.
    assert_eq!(
        unsafe { importer_memory.evict_committed(target()) },
        Err(Error::WrongDevice)
    );
    println!(
        "committed admission rejected CPU-visible, transient, reserved, external and foreign resources"
    );
}
