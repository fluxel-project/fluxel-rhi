//! Direct texture staging layout, cancellation, and continued recording.

use super::*;

const WIDTH: u32 = 4;
const HEIGHT: u32 = 3;
const IMAGES: u32 = 2;
const ROW_PITCH: u32 = 256;
const READBACK_IMAGE_STRIDE: u64 = 1024;
const COPY_SETS: u64 = 2;
const PATCH: [u8; 4] = [0xde, 0xad, 0xbe, 0xef];

#[test]
fn direct_staging_array_writer_reports_layout_and_cancellation_preserves_contents() {
    run(TextureDimension::D2);
}

#[test]
fn direct_staging_volume_writer_reports_layout_and_cancellation_preserves_contents() {
    run(TextureDimension::D3);
}

fn run(dimension: TextureDimension) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().direct_texture_upload {
        eprintln!("SKIP: direct texture staging unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension,
            extent: [
                WIDTH,
                HEIGHT,
                if dimension == TextureDimension::D3 {
                    IMAGES
                } else {
                    1
                },
            ],
            array_layers: if dimension == TextureDimension::D3 {
                1
            } else {
                IMAGES
            },
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let whole = TextureRegion {
        texture: &texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [WIDTH, HEIGHT, IMAGES],
        aspect: TextureAspects::COLOR,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_texture_with(whole, |bytes, layout| {
            assert_layout(layout, WIDTH, HEIGHT, IMAGES);
            for image in 0..IMAGES as usize {
                for row in 0..HEIGHT as usize {
                    let start = image * layout.image_stride + row * layout.row_stride;
                    for column in 0..WIDTH as usize {
                        bytes[start + column * 4..start + column * 4 + 4].copy_from_slice(&color(
                            image as u32,
                            column as u32,
                            row as u32,
                        ));
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    let cancelled = encoder.write_texture_with(
        TextureRegion {
            texture: &texture,
            mip: 0,
            origin: [0, 0, 0],
            extent: [WIDTH, HEIGHT, IMAGES],
            aspect: TextureAspects::COLOR,
        },
        |bytes, layout| {
            assert_layout(layout, WIDTH, HEIGHT, IMAGES);
            bytes.fill(0xff);
            Err(Error::Backend(
                "deliberate direct texture staging cancellation".into(),
            ))
        },
    );
    assert!(matches!(cancelled, Err(Error::Backend(_))));
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: READBACK_IMAGE_STRIDE * IMAGES as u64 * COPY_SETS,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let layers = if dimension == TextureDimension::D3 {
        1
    } else {
        IMAGES
    };
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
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
    for image in 0..IMAGES {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture: &texture,
                    mip: 0,
                    origin: [0, 0, image],
                    extent: [WIDTH, HEIGHT, 1],
                    aspect: TextureAspects::COLOR,
                },
                &output,
                TexelCopyBufferLayout {
                    offset: READBACK_IMAGE_STRIDE * image as u64,
                    bytes_per_row: ROW_PITCH,
                    rows_per_image: HEIGHT,
                },
            )
            .unwrap();
    }
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..layers,
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
                to: TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
            },
            layout: Some((ImageLayout::CopySrc, ImageLayout::Common)),
            ownership: None,
        })])
        .unwrap();
    encoder
        .write_texture_with(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 1],
                extent: [1, 1, 1],
                aspect: TextureAspects::COLOR,
            },
            |bytes, layout| {
                assert_layout(layout, 1, 1, 1);
                bytes[..4].copy_from_slice(&PATCH);
                Ok(())
            },
        )
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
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
    for image in 0..IMAGES {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture: &texture,
                    mip: 0,
                    origin: [0, 0, image],
                    extent: [WIDTH, HEIGHT, 1],
                    aspect: TextureAspects::COLOR,
                },
                &output,
                TexelCopyBufferLayout {
                    offset: READBACK_IMAGE_STRIDE * (IMAGES as u64 + image as u64),
                    bytes_per_row: ROW_PITCH,
                    rows_per_image: HEIGHT,
                },
            )
            .unwrap();
    }
    let mut tickets = Vec::new();
    for copy_set in 0..COPY_SETS {
        for image in 0..IMAGES {
            for row in 0..HEIGHT {
                let offset = (copy_set * IMAGES as u64 + image as u64) * READBACK_IMAGE_STRIDE
                    + row as u64 * ROW_PITCH as u64;
                tickets.push(
                    encoder
                        .readback_buffer(&output, offset..offset + WIDTH as u64 * 4)
                        .unwrap(),
                );
            }
        }
    }
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let mut tickets = tickets.into_iter();
    for copy_set in 0..COPY_SETS as usize {
        for image in 0..IMAGES as usize {
            for row in 0..HEIGHT as usize {
                let ticket = tickets.next().expect("one ticket per written row");
                // SAFETY: the accepted submission completion covers this exact row ticket.
                let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
                assert_eq!(bytes.len(), WIDTH as usize * 4);
                for column in 0..WIDTH as usize {
                    let expected = if copy_set == 1 && image == 1 && row == 0 && column == 0 {
                        PATCH
                    } else {
                        color(image as u32, column as u32, row as u32)
                    };
                    assert_eq!(
                        &bytes[column * 4..column * 4 + 4],
                        expected,
                        "{dimension:?} copy set {copy_set}, image {image}, ({column}, {row})"
                    );
                }
            }
        }
    }
    assert!(tickets.next().is_none());
    println!("{dimension:?} direct staging preserved canceled contents and later patch");
}

fn assert_layout(layout: TextureUploadLayout, width: u32, height: u32, images: u32) {
    assert_eq!(layout.row_bytes, (width * 4) as usize);
    assert!(layout.row_stride >= layout.row_bytes);
    assert_eq!(layout.rows_per_image, height as usize);
    assert_eq!(layout.image_count, images as usize);
    assert!(layout.image_stride >= layout.row_stride * layout.rows_per_image);
}

fn color(image: u32, column: u32, row: u32) -> [u8; 4] {
    [
        17 + image as u8 * 71,
        31 + column as u8 * 23,
        47 + row as u8 * 29,
        255,
    ]
}
