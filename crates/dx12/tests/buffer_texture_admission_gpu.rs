//! Buffer/texture footprint admission is identical for query and recording.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn buffer_texture_support_matches_recording_and_failed_query_does_not_poison() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let texture = create_texture(&device, 1, TextureUsage::COPY_SRC | TextureUsage::COPY_DST);
    let upload = buffer(
        &device,
        1024,
        BufferUsage::COPY_SRC | BufferUsage::MAP_WRITE,
        MemoryClass::Upload,
    );
    let device_src = buffer(&device, 1024, BufferUsage::COPY_SRC, MemoryClass::Device);
    let readback = buffer(
        &device,
        1024,
        BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        MemoryClass::Readback,
    );
    let device_dst = buffer(&device, 1024, BufferUsage::COPY_DST, MemoryClass::Device);
    let good = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: 256,
        rows_per_image: 4,
    };
    check_upload(
        &device,
        lane,
        "upload-offset",
        &upload,
        TexelCopyBufferLayout { offset: 1, ..good },
        region(&texture),
        Err(Error::InvalidRange),
    );
    check_upload(
        &device,
        lane,
        "upload-pitch",
        &upload,
        TexelCopyBufferLayout {
            bytes_per_row: 4,
            ..good
        },
        region(&texture),
        Err(Error::InvalidRange),
    );
    check_upload(
        &device,
        lane,
        "upload-readback-memory",
        &readback,
        good,
        region(&texture),
        Err(Error::Unsupported(
            "DX12 COPY_SRC buffer to COPY_DST texture",
        )),
    );
    let no_dst = create_texture(&device, 1, TextureUsage::COPY_SRC);
    check_upload(
        &device,
        lane,
        "upload-missing-dst-use",
        &upload,
        good,
        region(&no_dst),
        Err(Error::Unsupported(
            "DX12 COPY_SRC buffer to COPY_DST texture",
        )),
    );
    let bad_aspect = TextureRegion {
        aspect: TextureAspects::DEPTH,
        ..region(&texture)
    };
    check_upload(
        &device,
        lane,
        "upload-aspect",
        &upload,
        good,
        bad_aspect,
        Err(Error::InvalidRange),
    );
    let out_of_bounds = TextureRegion {
        extent: [5, 4, 1],
        ..region(&texture)
    };
    check_upload(
        &device,
        lane,
        "upload-region-bounds",
        &upload,
        good,
        out_of_bounds,
        Err(Error::InvalidRange),
    );
    check_upload(
        &device,
        lane,
        "upload-buffer-bounds",
        &upload,
        TexelCopyBufferLayout {
            offset: 1024,
            ..good
        },
        region(&texture),
        Err(Error::InvalidRange),
    );
    let msaa = create_texture(&device, 4, TextureUsage::COPY_DST | TextureUsage::COPY_SRC);
    check_upload(
        &device,
        lane,
        "upload-msaa",
        &upload,
        good,
        region(&msaa),
        Err(Error::Unsupported(
            "DX12 buffer to multisample texture copy",
        )),
    );
    check_readback(
        &device,
        lane,
        "readback-upload-memory",
        region(&texture),
        &upload,
        good,
        Err(Error::Unsupported("DX12 texture copy destination buffer")),
    );
    let no_src = create_texture(&device, 1, TextureUsage::COPY_DST);
    check_readback(
        &device,
        lane,
        "readback-missing-src-use",
        region(&no_src),
        &readback,
        good,
        Err(Error::Unsupported("DX12 COPY_SRC texture readback")),
    );
    for (label, layout) in [
        (
            "readback-offset",
            TexelCopyBufferLayout { offset: 1, ..good },
        ),
        (
            "readback-pitch",
            TexelCopyBufferLayout {
                bytes_per_row: 4,
                ..good
            },
        ),
        (
            "readback-image-rows",
            TexelCopyBufferLayout {
                rows_per_image: 3,
                ..good
            },
        ),
    ] {
        check_readback(
            &device,
            lane,
            label,
            region(&texture),
            &readback,
            layout,
            Err(Error::InvalidRange),
        );
    }
    check_readback(
        &device,
        lane,
        "readback-aspect",
        TextureRegion {
            aspect: TextureAspects::STENCIL,
            ..region(&texture)
        },
        &readback,
        good,
        Err(Error::InvalidRange),
    );
    check_readback(
        &device,
        lane,
        "readback-bounds",
        region(&texture),
        &device_dst,
        TexelCopyBufferLayout {
            offset: 1024,
            ..good
        },
        Err(Error::InvalidRange),
    );
    check_readback(
        &device,
        lane,
        "readback-msaa",
        region(&msaa),
        &readback,
        good,
        Err(Error::Unsupported(
            "DX12 multisample texture to buffer copy",
        )),
    );
    let mut encoder = device.encoder(lane).unwrap();
    assert_eq!(
        encoder.buffer_to_texture_support(
            &upload,
            TexelCopyBufferLayout { offset: 1, ..good },
            &region(&texture)
        ),
        Err(Error::InvalidRange)
    );
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
            },
            layout: Some((ImageLayout::Undefined, ImageLayout::CopyDst)),
            ownership: None,
        })])
        .unwrap();
    assert_eq!(
        encoder.buffer_to_texture_support(&upload, good, &region(&texture)),
        Ok(())
    );
    assert_eq!(
        encoder.buffer_to_texture(&upload, good, region(&texture)),
        Ok(())
    );
    encoder.finish().unwrap();
}

fn region(texture: &Texture<Dx12>) -> TextureRegion<'_, Dx12> {
    TextureRegion {
        texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [4, 4, 1],
        aspect: TextureAspects::COLOR,
    }
}

fn check_upload(
    device: &Device<Dx12>,
    lane: LaneId,
    label: &str,
    src: &Buffer<Dx12>,
    layout: TexelCopyBufferLayout,
    dst: TextureRegion<'_, Dx12>,
    expected: Result<()>,
) {
    let mut e = device.encoder(lane).unwrap();
    let query = e.buffer_to_texture_support(src, layout, &dst);
    let record = e.buffer_to_texture(src, layout, dst);
    println!("{label}: query={query:?} record={record:?}");
    assert_eq!(query, expected);
    assert_eq!(record, expected);
}
fn check_readback(
    device: &Device<Dx12>,
    lane: LaneId,
    label: &str,
    src: TextureRegion<'_, Dx12>,
    dst: &Buffer<Dx12>,
    layout: TexelCopyBufferLayout,
    expected: Result<()>,
) {
    let mut e = device.encoder(lane).unwrap();
    let query = e.texture_to_buffer_support(&src, dst, layout);
    let record = e.texture_to_buffer(src, dst, layout);
    println!("{label}: query={query:?} record={record:?}");
    assert_eq!(query, expected);
    assert_eq!(record, expected);
}
fn create_texture(device: &Device<Dx12>, samples: u32, usage: TextureUsage) -> Texture<Dx12> {
    device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples,
            usage,
            view_formats: vec![],
        })
        .unwrap()
}
fn buffer(
    device: &Device<Dx12>,
    size: u64,
    usage: BufferUsage,
    memory: MemoryClass,
) -> Buffer<Dx12> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage,
            memory,
        })
        .unwrap()
}
