//! Shared planar ownership transfer across explicit producer and consumer queues.

use super::*;
use fluxel_rhi_dx12::Dx12ExternalHandle;
use std::{
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    time::Duration,
};
use windows::{
    Win32::Foundation::{GENERIC_ALL, HANDLE},
    core::PCWSTR,
};

#[path = "../support/native_queue_gate.rs"]
mod native_queue_gate;

const WIDTH: u32 = 4;
const HEIGHT: u32 = 4;
const LUMA_BYTES: u64 = 4 * 256;
const CHROMA_OFFSET: u64 = LUMA_BYTES;
const READBACK_BYTES: u64 = CHROMA_OFFSET + 2 * 256;

fn graphics_lane(device: &Device<Dx12>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id
}

fn planar_desc(format: TextureFormat) -> TextureDesc {
    TextureDesc {
        label: Some(format!("shared {format:?} external texture")),
        dimension: TextureDimension::D2,
        extent: [WIDTH, HEIGHT, 1],
        array_layers: 1,
        format,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
        view_formats: vec![],
    }
}

fn owned(handle: HANDLE) -> OwnedHandle {
    // SAFETY: each call receives a newly-created NT handle.
    unsafe { OwnedHandle::from_raw_handle(handle.0) }
}

fn resource_handle(native: &ID3D12Device, resource: &ID3D12Resource) -> Dx12ExternalHandle {
    // SAFETY: the resource is created with D3D12_HEAP_FLAG_SHARED and the
    // returned handle becomes uniquely owned by this fixture.
    let handle =
        unsafe { native.CreateSharedHandle(resource, None, GENERIC_ALL.0, PCWSTR::null()) }
            .unwrap();
    Dx12ExternalHandle::Resource(owned(handle))
}

fn initial_fence_handle(native: &ID3D12Device) -> Dx12ExternalHandle {
    // SAFETY: a non-zero satisfied shared fence avoids an ambiguous no-op
    // queue wait, and its handle is consumed exactly once by the producer
    // import below.
    let fence = unsafe { native.CreateFence::<ID3D12Fence>(1, D3D12_FENCE_FLAG_SHARED) }.unwrap();
    let handle =
        unsafe { native.CreateSharedHandle(&fence, None, GENERIC_ALL.0, PCWSTR::null()) }.unwrap();
    Dx12ExternalHandle::Fence {
        handle: owned(handle),
        value: 1,
    }
}

fn native_shared_texture(
    native: &ID3D12Device,
    format: DXGI_FORMAT,
) -> windows::core::Result<ID3D12Resource> {
    let properties = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(WIDTH),
        Height: HEIGHT,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let mut resource = None;
    // SAFETY: all fields describe a committed, shareable default-heap texture
    // and the output storage is valid for this synchronous call.
    unsafe {
        native.CreateCommittedResource(
            &properties,
            D3D12_HEAP_FLAG_SHARED,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut resource,
        )
    }?;
    Ok(resource.expect("successful CreateCommittedResource returns a resource"))
}

fn transition(
    layout: (ImageLayout, ImageLayout),
    usage: StateTransition<TextureUses>,
) -> ExternalTextureTransition {
    ExternalTextureTransition {
        aspects: TextureAspects::PLANE_0 | TextureAspects::PLANE_1,
        mips: 0..1,
        layers: 0..1,
        usage,
        layout,
    }
}

fn texture_uses(stages: StageMask, accesses: AccessMask) -> TextureUses {
    TextureUses { stages, accesses }
}

fn plane_region<'a>(
    texture: &'a Texture<Dx12>,
    aspect: TextureAspects,
    extent: [u32; 3],
) -> TextureRegion<'a, Dx12> {
    TextureRegion {
        texture,
        mip: 0,
        origin: [0; 3],
        extent,
        aspect,
    }
}

fn planar_supported(device: &Device<Dx12>, format: TextureFormat) -> bool {
    match format {
        TextureFormat::Nv12 => device.capabilities().planar_nv12,
        TextureFormat::P010 => device.capabilities().planar_p010,
        _ => unreachable!("fixture only covers two-plane formats"),
    }
}

fn shared_planar_roundtrip(format: TextureFormat, native_format: DXGI_FORMAT) {
    let producer = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let consumer = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !planar_supported(&producer, format) {
        println!("producer does not expose {format:?} planar support");
        return;
    }
    if !planar_supported(&consumer, format) {
        println!("consumer does not expose {format:?} planar support");
        return;
    }

    let desc = planar_desc(format);
    let native = native_device(&producer);
    let resource =
        native_shared_texture(&native, native_format).expect("native shared planar allocation");
    let producer_handle = resource_handle(&native, &resource);
    let consumer_handle = resource_handle(&native, &resource);
    let producer_external = producer.external().expect("producer external domain");
    let producer_texture = unsafe {
        producer_external
            .import_texture(producer_handle, &desc)
            .expect("producer imports native shared planar texture")
    };
    let producer_view = producer_external.texture(&producer_texture).unwrap();
    let acquire_write = transition(
        (ImageLayout::Common, ImageLayout::CopyDst),
        StateTransition {
            from: texture_uses(StageMask::EMPTY, AccessMask::EMPTY),
            to: texture_uses(StageMask::COPY, AccessMask::COPY_WRITE),
        },
    );
    let release_write = transition(
        (ImageLayout::CopyDst, ImageLayout::Common),
        StateTransition {
            from: texture_uses(StageMask::COPY, AccessMask::COPY_WRITE),
            to: texture_uses(StageMask::EMPTY, AccessMask::EMPTY),
        },
    );
    let producer_lane = graphics_lane(&producer);
    let mut producer_encoder = producer.encoder(producer_lane).unwrap();
    let mut gate = native_queue_gate::Gate::new(&producer);
    gate.record_wait(&producer, &mut producer_encoder);
    let initial = unsafe {
        producer_external
            .import_sync(initial_fence_handle(&native))
            .expect("producer imports satisfied native fence")
    };
    producer_external
        .acquire_texture(
            &mut producer_encoder,
            &producer_texture,
            initial,
            &acquire_write,
        )
        .unwrap();
    let (luma_value, chroma_value): (&[u8], &[u8]) = match format {
        TextureFormat::Nv12 => (&[0x17], &[0x29, 0x3a]),
        TextureFormat::P010 => (&[0x11, 0x22], &[0x33, 0x44, 0x55, 0x66]),
        _ => unreachable!("fixture only covers two-plane formats"),
    };
    let luma_row = WIDTH as usize * luma_value.len();
    let chroma_row = WIDTH as usize / 2 * chroma_value.len();
    let mut luma = vec![0; LUMA_BYTES as usize];
    let mut chroma = vec![0; (2 * 256) as usize];
    for row in 0..HEIGHT as usize {
        for pixel in luma[row * 256..row * 256 + luma_row].chunks_exact_mut(luma_value.len()) {
            pixel.copy_from_slice(luma_value);
        }
    }
    for row in 0..(HEIGHT / 2) as usize {
        for pixel in chroma[row * 256..row * 256 + chroma_row].chunks_exact_mut(chroma_value.len())
        {
            pixel.copy_from_slice(chroma_value);
        }
    }
    let upload = producer
        .create_buffer(&BufferDesc {
            label: Some(format!("shared {format:?} plane upload")),
            size: READBACK_BYTES,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    producer_encoder.write_buffer(&upload, 0, &luma).unwrap();
    producer_encoder
        .write_buffer(&upload, CHROMA_OFFSET, &chroma)
        .unwrap();
    producer_encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &upload,
                range: 0..READBACK_BYTES,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
                to: BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    producer_encoder
        .buffer_to_texture(
            &upload,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: HEIGHT,
            },
            plane_region(&producer_view, TextureAspects::PLANE_0, [WIDTH, HEIGHT, 1]),
        )
        .unwrap();
    producer_encoder
        .buffer_to_texture(
            &upload,
            TexelCopyBufferLayout {
                offset: CHROMA_OFFSET,
                bytes_per_row: 256,
                rows_per_image: HEIGHT / 2,
            },
            plane_region(
                &producer_view,
                TextureAspects::PLANE_1,
                [WIDTH / 2, HEIGHT / 2, 1],
            ),
        )
        .unwrap();
    let released = producer_external
        .release_texture(&mut producer_encoder, &producer_texture, &release_write)
        .unwrap();
    let released = released
        .into_native()
        .into_handle()
        .expect("producer release exports a fence handle");
    let released = match released {
        Dx12ExternalHandle::Fence { handle, value } => {
            assert_eq!(value, 1, "external release uses its first fence value");
            Dx12ExternalHandle::Fence { handle, value }
        }
        Dx12ExternalHandle::Resource(_) => panic!("texture release must export a fence"),
    };
    let producer_work = producer_encoder.finish().unwrap();
    drop(producer_view);
    drop(producer_texture);
    drop(resource);
    let producer_point = submit(&producer, producer_lane, producer_work);

    let consumer_external = consumer.external().expect("consumer external domain");
    let consumer_texture = unsafe {
        consumer_external
            .import_texture(consumer_handle, &desc)
            .expect("consumer imports producer planar resource")
    };
    let consumer_view = consumer_external.texture(&consumer_texture).unwrap();
    let sync = unsafe {
        consumer_external
            .import_sync(released)
            .expect("consumer imports producer release fence")
    };
    let readback = consumer
        .create_buffer(&BufferDesc {
            label: Some(format!("shared {format:?} plane readback")),
            size: READBACK_BYTES,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let acquire_read = transition(
        (ImageLayout::Common, ImageLayout::CopySrc),
        StateTransition {
            from: texture_uses(StageMask::EMPTY, AccessMask::EMPTY),
            to: texture_uses(StageMask::COPY, AccessMask::COPY_READ),
        },
    );
    let release_read = transition(
        (ImageLayout::CopySrc, ImageLayout::Common),
        StateTransition {
            from: texture_uses(StageMask::COPY, AccessMask::COPY_READ),
            to: texture_uses(StageMask::EMPTY, AccessMask::EMPTY),
        },
    );
    let consumer_lane = graphics_lane(&consumer);
    let mut consumer_encoder = consumer.encoder(consumer_lane).unwrap();
    consumer_external
        .acquire_texture(
            &mut consumer_encoder,
            &consumer_texture,
            sync,
            &acquire_read,
        )
        .unwrap();
    consumer_encoder
        .texture_to_buffer(
            plane_region(&consumer_view, TextureAspects::PLANE_0, [WIDTH, HEIGHT, 1]),
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: HEIGHT,
            },
        )
        .unwrap();
    consumer_encoder
        .texture_to_buffer(
            plane_region(
                &consumer_view,
                TextureAspects::PLANE_1,
                [WIDTH / 2, HEIGHT / 2, 1],
            ),
            &readback,
            TexelCopyBufferLayout {
                offset: CHROMA_OFFSET,
                bytes_per_row: 256,
                rows_per_image: HEIGHT / 2,
            },
        )
        .unwrap();
    let ticket = consumer_encoder
        .readback_buffer(&readback, 0..READBACK_BYTES)
        .unwrap();
    let returned = consumer_external
        .release_texture(&mut consumer_encoder, &consumer_texture, &release_read)
        .unwrap();
    let returned = returned
        .into_native()
        .into_handle()
        .expect("consumer release exports a fence handle");
    let (returned_handle, returned_value) = match returned {
        Dx12ExternalHandle::Fence { handle, value } => {
            assert_eq!(value, 1, "consumer release uses its first fence value");
            (handle, value)
        }
        Dx12ExternalHandle::Resource(_) => panic!("texture release must export a fence"),
    };
    let mut returned_fence = None;
    // SAFETY: the returned owned handle names the consumer's shared release
    // fence and stays live through this synchronous open operation.
    unsafe {
        native.OpenSharedHandle::<ID3D12Fence>(
            HANDLE(returned_handle.as_raw_handle().cast()),
            &mut returned_fence,
        )
    }
    .unwrap();
    let returned_fence = returned_fence.expect("opened consumer release fence");
    let consumer_work = consumer_encoder.finish().unwrap();
    drop(consumer_view);
    drop(consumer_texture);
    let consumer_point = submit(&consumer, consumer_lane, consumer_work);
    assert!(matches!(
        consumer.completion_status(&consumer_point).unwrap(),
        CompletionState::Pending
    ));
    assert!(matches!(
        block(consumer.wait_completion_timeout(&consumer_point, Duration::from_millis(50))),
        Err(Error::Timeout)
    ));
    // SAFETY: the opened fence is private to this fixture and the gated
    // consumer release has not executed yet.
    assert_eq!(unsafe { returned_fence.GetCompletedValue() }, 0);
    gate.release();
    block(producer.wait_completion_timeout(&producer_point, Duration::from_secs(3))).unwrap();
    block(consumer.wait_completion_timeout(&consumer_point, Duration::from_secs(3))).unwrap();
    // SAFETY: consumer completion covers its recorded external release signal.
    assert_eq!(
        unsafe { returned_fence.GetCompletedValue() },
        returned_value
    );
    let bytes = unsafe {
        block(consumer.read_after(ticket, &consumer_point))
            .unwrap()
            .bytes
    };
    for row in 0..HEIGHT as usize {
        assert_eq!(
            &bytes[row * 256..row * 256 + luma_row],
            luma_value.repeat(WIDTH as usize)
        );
    }
    for row in 0..(HEIGHT / 2) as usize {
        let offset = CHROMA_OFFSET as usize + row * 256;
        assert_eq!(
            &bytes[offset..offset + chroma_row],
            chroma_value.repeat((WIDTH / 2) as usize)
        );
    }
}

#[test]
fn shared_planar_import_transfers_both_planes_and_retains_dropped_owners() {
    shared_planar_roundtrip(TextureFormat::Nv12, DXGI_FORMAT_NV12);
    shared_planar_roundtrip(TextureFormat::P010, DXGI_FORMAT_P010);
}

#[test]
fn shared_planar_import_refuses_native_metadata_and_external_layout_mismatches() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    check_import_rejections(&device, TextureFormat::Nv12, DXGI_FORMAT_NV12);
    check_import_rejections(&device, TextureFormat::P010, DXGI_FORMAT_P010);
}

fn check_import_rejections(
    device: &Device<Dx12>,
    format: TextureFormat,
    native_format: DXGI_FORMAT,
) {
    if !planar_supported(device, format) {
        println!("device does not expose {format:?} planar support");
        return;
    }
    let native = native_device(device);
    let external = device.external().expect("DX12 external domain");
    let desc = planar_desc(format);
    let rgba = native_shared_texture(&native, DXGI_FORMAT_R8G8B8A8_UNORM)
        .expect("native shared RGBA allocation");
    assert!(matches!(
        unsafe { external.import_texture(resource_handle(&native, &rgba), &desc) },
        Err(Error::InvalidState)
    ));

    let planar =
        native_shared_texture(&native, native_format).expect("native shared planar allocation");
    let mut wrong_shape = desc.clone();
    wrong_shape.extent[0] += 2;
    assert!(matches!(
        unsafe { external.import_texture(resource_handle(&native, &planar), &wrong_shape) },
        Err(Error::InvalidState)
    ));

    let texture = unsafe {
        external
            .import_texture(resource_handle(&native, &planar), &desc)
            .expect("valid planar import for transition validation")
    };
    let lane = graphics_lane(device);
    let mut encoder = device.encoder(lane).unwrap();
    let invalid_layout = transition(
        (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        StateTransition {
            from: texture_uses(StageMask::EMPTY, AccessMask::EMPTY),
            to: texture_uses(StageMask::COPY, AccessMask::COPY_READ),
        },
    );
    let sync = unsafe {
        external
            .import_sync(initial_fence_handle(&native))
            .expect("satisfied native fence")
    };
    assert!(matches!(
        external.acquire_texture(&mut encoder, &texture, sync, &invalid_layout),
        Err(Error::Unsupported(
            "DX12 external texture layout/format mismatch"
        ))
    ));

    let single_plane = ExternalTextureTransition {
        aspects: TextureAspects::PLANE_0,
        ..invalid_layout
    };
    // SAFETY: the owned handle names a live, already-completed test fence.
    let sync = unsafe { external.import_sync(initial_fence_handle(&native)) }.unwrap();
    assert!(matches!(
        external.acquire_texture(
            &mut device.encoder(lane).unwrap(),
            &texture,
            sync,
            &single_plane,
        ),
        Err(Error::Unsupported(
            "DX12 planar external ownership requires both planes"
        ))
    ));
    assert!(matches!(
        external.release_texture(&mut device.encoder(lane).unwrap(), &texture, &single_plane),
        Err(Error::Unsupported(
            "DX12 planar external ownership requires both planes"
        ))
    ));
}
