//! Full-mip staged texture initialization with exact GPU readback.

use super::*;

const MIPS: u32 = 3;
const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;
const ARRAY_LAYERS: u32 = 3;
const VOLUME_DEPTH: u32 = 4;
const READBACK_ROW_STRIDE: u64 = 512;

#[test]
fn initialized_d2_array_covers_every_mip_layer_and_row() {
    run(TextureDimension::D2);
}

#[test]
fn initialized_d3_volume_covers_every_mip_slice_and_row() {
    run(TextureDimension::D3);
}

fn run(dimension: TextureDimension) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    let desc = TextureDesc {
        label: None,
        dimension,
        extent: [
            WIDTH,
            HEIGHT,
            if dimension == TextureDimension::D3 {
                VOLUME_DEPTH
            } else {
                1
            },
        ],
        array_layers: if dimension == TextureDimension::D3 {
            1
        } else {
            ARRAY_LAYERS
        },
        format: TextureFormat::Rgba8Unorm,
        mip_levels: MIPS,
        samples: 1,
        usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        view_formats: vec![],
    };
    let mut uploads = Vec::new();
    for mip in 0..MIPS {
        let width = mip_extent(WIDTH, mip);
        let height = mip_extent(HEIGHT, mip);
        let images = if dimension == TextureDimension::D3 {
            mip_extent(VOLUME_DEPTH, mip)
        } else {
            ARRAY_LAYERS
        };
        uploads.push(upload(mip, width, height, images));
    }
    let initial_data: Vec<_> = uploads
        .iter()
        .map(|upload| TextureInitData {
            layout: upload.layout,
            bytes: &upload.bytes,
        })
        .collect();
    let mut encoder = device.encoder(lane).unwrap();
    let texture = device
        .create_texture_initialized(&mut encoder, &desc, &initial_data)
        .unwrap();
    let layers = if dimension == TextureDimension::D3 {
        1
    } else {
        ARRAY_LAYERS
    };
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..MIPS,
                layers: 0..layers,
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
        })])
        .unwrap();

    let row_count: u64 = uploads
        .iter()
        .map(|upload| u64::from(upload.height) * u64::from(upload.images))
        .sum();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: row_count * READBACK_ROW_STRIDE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut tickets = Vec::new();
    let mut output_row = 0u64;
    for upload in &uploads {
        for image in 0..upload.images {
            for row in 0..upload.height {
                let offset = output_row * READBACK_ROW_STRIDE;
                encoder
                    .texture_to_buffer(
                        TextureRegion {
                            texture: &texture,
                            mip: upload.mip,
                            origin: [0, row, image],
                            extent: [upload.width, 1, 1],
                            aspect: TextureAspects::COLOR,
                        },
                        &output,
                        TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: 256,
                            rows_per_image: 1,
                        },
                    )
                    .unwrap();
                tickets.push(
                    encoder
                        .readback_buffer(&output, offset..offset + u64::from(upload.width) * 4)
                        .unwrap(),
                );
                output_row += 1;
            }
        }
    }
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();

    let mut tickets = tickets.into_iter();
    for upload in &uploads {
        for image in 0..upload.images {
            for row in 0..upload.height {
                let ticket = tickets.next().expect("one ticket per copied row");
                // SAFETY: this submission completion covers the exact ticket range.
                let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
                assert_eq!(bytes.len(), upload.width as usize * 4);
                for column in 0..upload.width {
                    assert_eq!(
                        &bytes[column as usize * 4..column as usize * 4 + 4],
                        color(upload.mip, image, column, row),
                        "{dimension:?} mip {}, image {image}, ({column}, {row})",
                        upload.mip
                    );
                }
            }
        }
    }
    assert!(tickets.next().is_none());
    println!("{dimension:?} initialized all {MIPS} mips with every image row read back");
}

struct Upload {
    mip: u32,
    width: u32,
    height: u32,
    images: u32,
    layout: TexelCopyBufferLayout,
    bytes: Vec<u8>,
}

fn upload(mip: u32, width: u32, height: u32, images: u32) -> Upload {
    let row_bytes = width as usize * 4;
    let layout = TexelCopyBufferLayout {
        offset: 7,
        bytes_per_row: row_bytes as u32 + 5,
        rows_per_image: height + 1,
    };
    let final_row = (images as usize - 1) * layout.rows_per_image as usize + height as usize - 1;
    let mut bytes =
        vec![0xa5; layout.offset as usize + final_row * layout.bytes_per_row as usize + row_bytes];
    for image in 0..images {
        for row in 0..height {
            let start = layout.offset as usize
                + (image as usize * layout.rows_per_image as usize + row as usize)
                    * layout.bytes_per_row as usize;
            for column in 0..width {
                bytes[start + column as usize * 4..start + column as usize * 4 + 4]
                    .copy_from_slice(&color(mip, image, column, row));
            }
        }
    }
    Upload {
        mip,
        width,
        height,
        images,
        layout,
        bytes,
    }
}

fn mip_extent(base: u32, mip: u32) -> u32 {
    (base >> mip).max(1)
}

fn color(mip: u32, image: u32, column: u32, row: u32) -> [u8; 4] {
    [
        19 + mip as u8 * 47,
        31 + image as u8 * 29,
        43 + column as u8 * 17,
        255 - row as u8 * 23,
    ]
}
