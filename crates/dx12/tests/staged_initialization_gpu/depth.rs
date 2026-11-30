//! Mip-major initialization of separate depth and stencil planes.

use super::*;

const ROW_PITCH: u32 = 512;

#[test]
fn combined_depth_stencil_initialization_distinguishes_each_mip_and_aspect() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [2, 2, 1],
        array_layers: 1,
        format: TextureFormat::Depth32FloatStencil8,
        mip_levels: 2,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST | TextureUsage::RENDER_ATTACHMENT,
        view_formats: vec![],
    };
    let depth0 = 0.25_f32.to_le_bytes().repeat(4);
    let depth1 = 0.75_f32.to_le_bytes();
    let stencil0 = [0x15, 0x29, 0x3d, 0x41];
    let stencil1 = [0x93];
    let planes = [
        (0, TextureAspects::DEPTH, 2, 4, depth0.as_slice()),
        (0, TextureAspects::STENCIL, 2, 1, stencil0.as_slice()),
        (1, TextureAspects::DEPTH, 1, 4, depth1.as_slice()),
        (1, TextureAspects::STENCIL, 1, 1, stencil1.as_slice()),
    ];
    let data = planes.map(|(_, _, size, bytes_per_texel, bytes)| TextureInitData {
        layout: TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: size * bytes_per_texel,
            rows_per_image: size,
        },
        bytes,
    });

    let mut encoder = device.encoder(lane).unwrap();
    let texture = device
        .create_texture_initialized(&mut encoder, &desc, &data)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::DEPTH | TextureAspects::STENCIL,
                mips: 0..2,
                layers: 0..1,
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::FRAGMENT,
                    accesses: AccessMask::DEPTH_WRITE | AccessMask::STENCIL_WRITE,
                },
                to: TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            layout: Some((ImageLayout::DepthStencilAttachment, ImageLayout::CopySrc)),
            ownership: None,
        })])
        .unwrap();

    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4096,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut tickets = Vec::new();
    for (index, (mip, aspect, size, bytes_per_texel, expected)) in planes.into_iter().enumerate() {
        let offset = index as u64 * 1024;
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture: &texture,
                    mip,
                    origin: [0; 3],
                    extent: [size, size, 1],
                    aspect,
                },
                &readback,
                TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: ROW_PITCH,
                    rows_per_image: size,
                },
            )
            .unwrap();
        let row_bytes = size * bytes_per_texel;
        for (row, expected) in expected.chunks_exact(row_bytes as usize).enumerate() {
            let start = offset + row as u64 * u64::from(ROW_PITCH);
            let ticket = encoder
                .readback_buffer(&readback, start..start + u64::from(row_bytes))
                .unwrap();
            tickets.push((ticket, expected, mip, aspect, row));
        }
    }
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    for (ticket, expected, mip, aspect, row) in tickets {
        // SAFETY: this point covers the copy into the exact initialized row.
        let actual = unsafe { block(device.read_after(ticket, &point)) }.unwrap();
        assert_eq!(actual.bytes, expected, "mip {mip}, {aspect:?}, row {row}");
    }
    println!("mip-major depth and stencil initialization preserved all plane bytes");
}
