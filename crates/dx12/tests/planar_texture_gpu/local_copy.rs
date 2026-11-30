//! Local NV12/P010 plane transfer with array layers and padded footprints.

use super::*;
use std::time::Duration;

const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;
const LAYERS: u32 = 2;
const PITCH: u32 = 512;
const OFFSET: u64 = 512;

#[test]
fn local_planar_planes_copy_with_padded_rows_and_distinct_layers() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    for format in [TextureFormat::Nv12, TextureFormat::P010] {
        run(&device, format);
    }
}

fn run(device: &Device<Dx12>, format: TextureFormat) {
    let desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [WIDTH, HEIGHT, 1],
        array_layers: LAYERS,
        format,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
        view_formats: vec![],
    };
    let enabled = matches!(format, TextureFormat::Nv12) && device.capabilities().planar_nv12
        || matches!(format, TextureFormat::P010) && device.capabilities().planar_p010;
    if !enabled {
        let reason = if format == TextureFormat::Nv12 {
            "NV12 planar textures"
        } else {
            "P010 planar textures"
        };
        assert!(
            matches!(device.texture_support(&desc), Support::Unsupported(actual) if actual == reason)
        );
        assert_eq!(
            device.create_texture(&desc).err(),
            Some(Error::Unsupported(reason))
        );
        eprintln!("SKIP: {format:?} capability disabled");
        return;
    }
    assert!(matches!(
        device.texture_support(&desc),
        Support::Supported(_)
    ));
    let lane = device
        .lanes()
        .iter()
        .find(|x| x.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let source = device.create_texture(&desc).unwrap();
    let target = device.create_texture(&desc).unwrap();
    let cases = planes(format);
    let mut encoder = device.encoder(lane).unwrap();
    let mut uploads = Vec::new();
    let mut outputs = Vec::new();
    let mut expected = Vec::new();
    for (index, case) in cases.iter().copied().enumerate() {
        assert_eq!(plane_dimensions(format, case.aspect), case.dimensions);
        assert_eq!(case.word_bytes, word_bytes(format));
        let bytes = pattern(format, index as u8, case);
        let upload = device
            .create_buffer(&BufferDesc {
                label: None,
                size: bytes.len() as u64,
                usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                memory: MemoryClass::Device,
            })
            .unwrap();
        encoder.write_buffer(&upload, 0, &bytes).unwrap();
        uploads.push(upload);
        expected.push(bytes);
        outputs.push(
            device
                .create_buffer(&BufferDesc {
                    label: None,
                    size: footprint_size(case) as u64,
                    usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
                    memory: MemoryClass::Readback,
                })
                .unwrap(),
        );
    }
    let upload_barriers = uploads
        .iter()
        .map(|buffer| {
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer,
                    range: 0..buffer.properties().unwrap().size,
                },
                usage: StateTransition {
                    from: empty_buffer(),
                    to: buffer_copy_read(),
                },
                ownership: None,
            })
        })
        .collect::<Vec<_>>();
    encoder.transition_resources(&upload_barriers).unwrap();
    transition(
        &mut encoder,
        &source,
        empty_texture(),
        copy_write(),
        ImageLayout::Undefined,
        ImageLayout::CopyDst,
    );
    transition(
        &mut encoder,
        &target,
        empty_texture(),
        copy_write(),
        ImageLayout::Undefined,
        ImageLayout::CopyDst,
    );
    for (index, case) in cases.iter().copied().enumerate() {
        let region = region(&source, case, case.origin);
        assert_eq!(
            encoder.buffer_to_texture_support(&uploads[index], layout(case), &region),
            Ok(())
        );
        assert_eq!(
            encoder.buffer_to_texture(&uploads[index], layout(case), region),
            Ok(())
        );
    }
    transition(
        &mut encoder,
        &source,
        copy_write(),
        copy_read(),
        ImageLayout::CopyDst,
        ImageLayout::CopySrc,
    );
    for case in cases {
        let src = region(&source, case, case.origin);
        let dst = region(&target, case, [0, 0]);
        assert_eq!(encoder.copy_texture_support(&src, &dst), Ok(()));
        assert_eq!(encoder.copy_texture(src, dst), Ok(()));
    }
    transition(
        &mut encoder,
        &target,
        copy_write(),
        copy_read(),
        ImageLayout::CopyDst,
        ImageLayout::CopySrc,
    );
    for (index, case) in cases.iter().copied().enumerate() {
        let region = region(&target, case, [0, 0]);
        assert_eq!(
            encoder.texture_to_buffer_support(&region, &outputs[index], layout(case)),
            Ok(())
        );
        assert_eq!(
            encoder.texture_to_buffer(region, &outputs[index], layout(case)),
            Ok(())
        );
    }
    let point = submit(device, lane, encoder.finish().unwrap());
    block(device.wait_completion_timeout(&point, Duration::from_secs(3))).unwrap();
    for (index, case) in cases.iter().copied().enumerate() {
        let size = footprint_size(case) as u64;
        // SAFETY: the completed point covers this output copy and no later work uses it.
        let lease = unsafe {
            block(device.map_buffer_after(&outputs[index], 0..size, MapMode::Read, &point))
        }
        .unwrap();
        verify(lease.bytes(), &expected[index], case, format, index);
    }
    println!(
        "{format:?}: planes {:?}/{:?}, {}-byte words, pitch {PITCH}, layers {LAYERS}",
        plane_dimensions(format, TextureAspects::PLANE_0),
        plane_dimensions(format, TextureAspects::PLANE_1),
        word_bytes(format)
    );
}

#[derive(Clone, Copy)]
struct Plane {
    aspect: TextureAspects,
    origin: [u32; 2],
    dimensions: [u32; 2],
    extent: [u32; 2],
    word_bytes: u32,
    texel_bytes: u32,
}

fn planes(format: TextureFormat) -> [Plane; 2] {
    let word = word_bytes(format);
    [
        Plane {
            aspect: TextureAspects::PLANE_0,
            origin: [2, 1],
            dimensions: [WIDTH, HEIGHT],
            extent: [4, 3],
            word_bytes: word,
            texel_bytes: word,
        },
        Plane {
            aspect: TextureAspects::PLANE_1,
            origin: [1, 1],
            dimensions: [WIDTH / 2, HEIGHT / 2],
            extent: [2, 1],
            word_bytes: word,
            texel_bytes: word * 2,
        },
    ]
}
fn word_bytes(format: TextureFormat) -> u32 {
    if format == TextureFormat::Nv12 { 1 } else { 2 }
}
fn plane_dimensions(format: TextureFormat, aspect: TextureAspects) -> [u32; 2] {
    match (format, aspect) {
        (TextureFormat::Nv12 | TextureFormat::P010, TextureAspects::PLANE_0) => [WIDTH, HEIGHT],
        (TextureFormat::Nv12 | TextureFormat::P010, TextureAspects::PLANE_1) => {
            [WIDTH / 2, HEIGHT / 2]
        }
        _ => unreachable!(),
    }
}
fn layout(plane: Plane) -> TexelCopyBufferLayout {
    TexelCopyBufferLayout {
        offset: OFFSET,
        bytes_per_row: PITCH,
        rows_per_image: plane.extent[1],
    }
}
fn footprint_size(plane: Plane) -> usize {
    OFFSET as usize + PITCH as usize * plane.extent[1] as usize * LAYERS as usize
}
fn empty_buffer() -> BufferUses {
    BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    }
}
fn empty_texture() -> TextureUses {
    TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    }
}
fn buffer_copy_read() -> BufferUses {
    BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    }
}
fn copy_read() -> TextureUses {
    TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    }
}
fn copy_write() -> TextureUses {
    TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    }
}
fn region<'a>(
    texture: &'a Texture<Dx12>,
    plane: Plane,
    origin: [u32; 2],
) -> TextureRegion<'a, Dx12> {
    TextureRegion {
        texture,
        mip: 0,
        origin: [origin[0], origin[1], 0],
        extent: [plane.extent[0], plane.extent[1], LAYERS],
        aspect: plane.aspect,
    }
}
fn transition(
    encoder: &mut CommandEncoder<Dx12>,
    texture: &Texture<Dx12>,
    from: TextureUses,
    to: TextureUses,
    old: ImageLayout,
    new: ImageLayout,
) {
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::PLANE_0 | TextureAspects::PLANE_1,
                mips: 0..1,
                layers: 0..LAYERS,
            },
            usage: StateTransition { from, to },
            layout: Some((old, new)),
            ownership: None,
        })])
        .unwrap();
}
fn pattern(format: TextureFormat, plane: u8, desc: Plane) -> Vec<u8> {
    let mut bytes = vec![0xd3; footprint_size(desc)];
    let row_bytes = (desc.extent[0] * desc.texel_bytes) as usize;
    let image = PITCH as usize * desc.extent[1] as usize;
    let tag = if format == TextureFormat::Nv12 {
        0x20
    } else {
        0x80
    };
    for layer in 0..LAYERS as usize {
        for row in 0..desc.extent[1] as usize {
            let start = OFFSET as usize + layer * image + row * PITCH as usize;
            for column in 0..row_bytes {
                bytes[start + column] =
                    tag + plane * 0x20 + layer as u8 * 7 + row as u8 * 3 + column as u8;
            }
        }
    }
    bytes
}
fn verify(actual: &[u8], expected: &[u8], desc: Plane, format: TextureFormat, plane: usize) {
    let row_bytes = (desc.extent[0] * desc.texel_bytes) as usize;
    let image = PITCH as usize * desc.extent[1] as usize;
    for layer in 0..LAYERS as usize {
        for row in 0..desc.extent[1] as usize {
            let start = OFFSET as usize + layer * image + row * PITCH as usize;
            assert_eq!(
                &actual[start..start + row_bytes],
                &expected[start..start + row_bytes],
                "{format:?} plane {plane} layer {layer} row {row}"
            );
        }
    }
}
