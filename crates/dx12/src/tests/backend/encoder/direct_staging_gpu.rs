//! Native arena and lane admission evidence for direct staging writes.

use crate::{Dx12, Dx12Instance};
use fluxel_rhi_core::api::*;
use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;

#[path = "../../../../tests/support/single_submission.rs"]
mod single_submission;
#[path = "../support.rs"]
mod support;

use single_submission::submit;
use support::block;

#[test]
fn mixed_direct_writes_use_a_nonzero_aligned_offset_on_one_page() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().direct_buffer_upload);
    assert!(device.capabilities().direct_texture_upload);
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let buffer = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 32,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 2, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    let texture_region = || TextureRegion {
        texture: &texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [4, 2, 1],
        aspect: TextureAspects::COLOR,
    };
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let mut buffer_address = 0;
    encoder
        .write_buffer_with(&buffer, 0, 32, |bytes| {
            buffer_address = bytes.as_mut_ptr() as usize;
            bytes.fill(0x6b);
            Ok(())
        })
        .unwrap();
    let mut texture_address = 0;
    encoder
        .write_texture_with(texture_region(), |bytes, layout| {
            texture_address = bytes.as_mut_ptr() as usize;
            assert_eq!(layout.row_bytes, 16);
            assert_eq!(layout.rows_per_image, 2);
            assert_eq!(layout.image_count, 1);
            bytes[..16].fill(0x27);
            bytes[layout.row_stride..layout.row_stride + 16].fill(0xc4);
            Ok(())
        })
        .unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &buffer,
                    range: 0..32,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: BufferUses {
                        stages: StageMask::COPY,
                        accesses: AccessMask::COPY_READ,
                    },
                },
                ownership: None,
            }),
            ResourceTransition::Texture(TextureBarrier {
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
                        accesses: AccessMask::COPY_READ,
                    },
                },
                layout: Some((ImageLayout::Common, ImageLayout::CopySrc)),
                ownership: None,
            }),
        ])
        .unwrap();
    encoder.copy_buffer(&buffer, 0, &readback, 0, 32).unwrap();
    encoder
        .texture_to_buffer(
            texture_region(),
            &readback,
            TexelCopyBufferLayout {
                offset: 512,
                bytes_per_row: 256,
                rows_per_image: 2,
            },
        )
        .unwrap();
    let buffer_ticket = encoder.readback_buffer(&readback, 0..32).unwrap();
    let first_row = encoder.readback_buffer(&readback, 512..528).unwrap();
    let second_row = encoder.readback_buffer(&readback, 768..784).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: inspect the completed encoder without mutating its owned page.
    let native = unsafe { work.native_ref() };
    let [page] = native.encoder.upload_arena.pages.as_slice() else {
        panic!("both uploads must share one native page in this fixture");
    };
    assert_eq!(buffer_address, page.mapped);
    let offset = texture_address - page.mapped;
    assert_eq!(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize);

    let point = submit(&device, lane, work);
    block(device.wait_completion(&point)).unwrap();
    for (ticket, expected) in [
        (buffer_ticket, &[0x6b; 32][..]),
        (first_row, &[0x27; 16][..]),
        (second_row, &[0xc4; 16][..]),
    ] {
        // SAFETY: the checkpoint covers all copies and the ticket selects initialized bytes.
        let actual = unsafe { block(device.read_after(ticket, &point)) }.unwrap();
        assert_eq!(actual.bytes, expected);
    }
    println!("exact buffer and texture bytes from one upload page, texture offset {offset}");
}

#[test]
fn direct_depth_staging_rejects_compute_before_invoking_writer() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().direct_texture_upload);
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
        .unwrap()
        .id;
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 2, 1],
            array_layers: 1,
            format: TextureFormat::Depth32Float,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST | TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let result = encoder.write_texture_with(
        TextureRegion {
            texture: &texture,
            mip: 0,
            origin: [0, 0, 0],
            extent: [4, 2, 1],
            aspect: TextureAspects::DEPTH,
        },
        |_, _| panic!("Compute depth admission must precede staging"),
    );
    assert_eq!(result, Err(Error::WrongLane));
    assert!(matches!(encoder.finish(), Err(Error::InvalidState)));
    println!("compute depth upload was rejected before the direct writer ran");
}
