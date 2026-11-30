//! Bidirectional color copies with independent compact volume footprints.

use super::*;

#[path = "../support/single_submission.rs"]
mod single_submission;

use single_submission::submit;

const EXTENT: [u32; 3] = [3, 3, 2];
const ORIGIN: [u32; 3] = [1, 1, 1];
const ROW_BYTES: u64 = 12;
const INPUT: TexelCopyBufferLayout = TexelCopyBufferLayout {
    offset: 4,
    bytes_per_row: 20,
    rows_per_image: 4,
};
const OUTPUT: TexelCopyBufferLayout = TexelCopyBufferLayout {
    offset: 12,
    bytes_per_row: 28,
    rows_per_image: 5,
};
const COPY_READ: BufferUses = BufferUses {
    stages: StageMask::COPY,
    accesses: AccessMask::COPY_READ,
};
const COPY_WRITE: BufferUses = BufferUses {
    stages: StageMask::COPY,
    accesses: AccessMask::COPY_WRITE,
};
const COMMON: BufferUses = BufferUses {
    stages: StageMask::EMPTY,
    accesses: AccessMask::EMPTY,
};

fn row_start(layout: TexelCopyBufferLayout, z: u32, y: u32) -> u64 {
    layout.offset + u64::from(z * layout.rows_per_image + y) * u64::from(layout.bytes_per_row)
}

fn last_byte_end(layout: TexelCopyBufferLayout) -> u64 {
    row_start(layout, EXTENT[2] - 1, EXTENT[1] - 1) + ROW_BYTES
}

fn fill_rows(layout: TexelCopyBufferLayout, sentinel: u8) -> Vec<u8> {
    let mut bytes = vec![sentinel; last_byte_end(layout) as usize];
    for z in 0..EXTENT[2] {
        for y in 0..EXTENT[1] {
            let start = row_start(layout, z, y) as usize;
            for x in 0..EXTENT[0] as usize {
                let rgba = [0x10 + z as u8, 0x30 + y as u8, 0x50 + x as u8, 0xa7];
                bytes[start + x * 4..start + x * 4 + 4].copy_from_slice(&rgba);
            }
        }
    }
    bytes
}

#[test]
fn texel_aligned_volume_copy_keeps_distinct_input_and_output_strides() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let volume = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D3,
            extent: [5, 5, 4],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let region = || TextureRegion {
        texture: &volume,
        mip: 0,
        origin: ORIGIN,
        extent: EXTENT,
        aspect: TextureAspects::COLOR,
    };
    let buffer = |size| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let compact = device.capabilities().texel_aligned_color_copies;
    let (input, output) = if compact {
        (INPUT, OUTPUT)
    } else {
        (
            TexelCopyBufferLayout {
                offset: 512,
                bytes_per_row: 256,
                rows_per_image: 5,
            },
            TexelCopyBufferLayout {
                offset: 1024,
                bytes_per_row: 768,
                rows_per_image: 7,
            },
        )
    };
    let source = buffer(last_byte_end(input));
    let target = buffer(last_byte_end(output));
    let mut encoder = device.encoder(lane).unwrap();
    if !compact {
        assert_eq!(
            encoder.buffer_to_texture_support(&source, INPUT, &region()),
            Err(Error::InvalidRange)
        );
        assert_eq!(
            encoder.texture_to_buffer_support(&region(), &target, OUTPUT),
            Err(Error::InvalidRange)
        );
        assert_eq!(
            encoder.buffer_to_texture(&source, INPUT, region()),
            Err(Error::InvalidRange)
        );
        let mut reply = device.encoder(lane).unwrap();
        assert_eq!(
            reply.texture_to_buffer(region(), &target, OUTPUT),
            Err(Error::InvalidRange)
        );
        println!("restricted device rejects compact D3 copies in both directions");
        encoder = device.encoder(lane).unwrap();
    }

    let short_source = buffer(last_byte_end(input) - 1);
    let short_target = buffer(last_byte_end(output) - 1);
    assert_eq!(
        encoder.buffer_to_texture_support(&short_source, input, &region()),
        Err(Error::InvalidRange)
    );
    assert_eq!(
        encoder.texture_to_buffer_support(&region(), &short_target, output),
        Err(Error::InvalidRange)
    );
    encoder
        .buffer_to_texture_support(&source, input, &region())
        .unwrap();
    encoder
        .texture_to_buffer_support(&region(), &target, output)
        .unwrap();

    encoder
        .write_buffer(&source, 0, &fill_rows(input, 0x6c))
        .unwrap();
    encoder
        .write_buffer(&target, 0, &vec![0xd3; last_byte_end(output) as usize])
        .unwrap();
    encoder
        .write_texture(
            TextureRegion {
                texture: &volume,
                mip: 0,
                origin: [0; 3],
                extent: [5, 5, 4],
                aspect: TextureAspects::COLOR,
            },
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 20,
                rows_per_image: 5,
            },
            &[0x5c; 500],
        )
        .unwrap();
    encoder
        .transition_resources(&[
            buffer_barrier(&source, last_byte_end(input), COMMON, COPY_READ),
            buffer_barrier(&target, last_byte_end(output), COMMON, COPY_WRITE),
            volume_barrier(
                &volume,
                COMMON,
                COPY_WRITE,
                ImageLayout::Common,
                ImageLayout::CopyDst,
            ),
        ])
        .unwrap();
    encoder.buffer_to_texture(&source, input, region()).unwrap();
    encoder
        .transition_resources(&[volume_barrier(
            &volume,
            COPY_WRITE,
            COPY_READ,
            ImageLayout::CopyDst,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    encoder
        .texture_to_buffer(region(), &target, output)
        .unwrap();
    encoder
        .transition_resources(&[buffer_barrier(
            &target,
            last_byte_end(output),
            COPY_WRITE,
            COPY_READ,
        )])
        .unwrap();
    let ticket = encoder
        .readback_buffer(&target, 0..last_byte_end(output))
        .unwrap();
    let untouched = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &volume,
                mip: 0,
                origin: [ORIGIN[0], ORIGIN[1], 0],
                extent: [1; 3],
                aspect: TextureAspects::COLOR,
            },
            &untouched,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 1,
            },
        )
        .unwrap();
    let outside = encoder.readback_buffer(&untouched, 0..4).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let expected = fill_rows(output, 0xd3);
    assert_eq!(block(device.read_private(ticket)).unwrap().bytes, expected);
    // SAFETY: the submission covers the guard readback and no later commands access it.
    assert_eq!(
        unsafe { block(device.read_after(outside, &point)) }
            .unwrap()
            .bytes,
        [0x5c; 4]
    );
    println!(
        "D3 volume used different row pitches and slice strides and preserved output padding up to the exact final byte"
    );
}

fn buffer_barrier<'a>(
    buffer: &'a Buffer<Dx12>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..size,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}

fn volume_barrier<'a>(
    volume: &'a Texture<Dx12>,
    from: BufferUses,
    to: BufferUses,
    old: ImageLayout,
    new: ImageLayout,
) -> ResourceTransition<'a, Dx12> {
    let usage = |uses: BufferUses| TextureUses {
        stages: uses.stages,
        accesses: uses.accesses,
    };
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: volume,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition {
            from: usage(from),
            to: usage(to),
        },
        layout: Some((old, new)),
        ownership: None,
    })
}
