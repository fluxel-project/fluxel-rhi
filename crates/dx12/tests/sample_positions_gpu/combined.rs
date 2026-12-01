//! Programmed MSAA depth and stencil plane copies with independent GPU oracles.

use super::*;

const EXTENT: [u32; 3] = [4, 4, 1];
const ROW_BYTES: u32 = 256;
const IMAGE_BYTES: u64 = ROW_BYTES as u64 * 4;
const STENCIL_REFERENCE: u32 = 41;
const DEPTH: TextureAspects = TextureAspects::DEPTH;
const STENCIL: TextureAspects = TextureAspects::STENCIL;
const BOTH: TextureAspects = TextureAspects(DEPTH.0 | STENCIL.0);
const COLOR: TextureFormat = TextureFormat::Rgba8Unorm;

#[path = "combined/raster.rs"]
mod raster;
use raster::{DrawKind, SHADER, draw, pipeline};

#[test]
fn combined_depth_stencil_preserves_coverage_through_each_plane_copy() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(positions) = device.programmable_sample_positions() else {
        eprintln!("SKIP: programmable sample positions unsupported");
        return;
    };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let module = block(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Hlsl(60),
            bytes: Arc::from(SHADER),
            entries: [
                ("edge", ShaderStage::Vertex),
                ("full", ShaderStage::Vertex),
                ("red", ShaderStage::Fragment),
            ]
            .into_iter()
            .map(|(name, stage)| ShaderEntryPoint {
                name: name.into(),
                stage,
                workgroup_size: None,
            })
            .collect(),
            required_features: vec![],
        }),
    )
    .unwrap();

    let pixel_counts: &[u32] = if positions.tier() == SamplePositionTier::Tier2 {
        &[1, 4]
    } else {
        &[1]
    };
    for (index, (format, pixel_count)) in [
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ]
    .into_iter()
    .flat_map(|format| pixel_counts.iter().map(move |&count| (format, count)))
    .enumerate()
    {
        let desc = TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: EXTENT,
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 4,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::TEXTURE_BINDING
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
            view_formats: vec![],
        };
        if let Support::Unsupported(reason) = device.texture_support(&desc) {
            eprintln!("SKIP {format:?}: {reason}");
            continue;
        }
        let source = device.create_texture(&desc).unwrap();
        let copy = device.create_texture(&desc).unwrap();
        let single = TextureDesc { samples: 1, ..desc };
        let min = device.create_texture(&single).unwrap();
        let max = device.create_texture(&single).unwrap();
        let mut encoder = device.encoder(lane).unwrap();
        let tested_resolve = depth_resolve_admitted(&encoder, &copy, &min, &max, format);
        assert_eq!(
            tested_resolve,
            tier::native_depth_plane_resolve(&device, format)
        );
        if !tested_resolve && pixel_count == 1 {
            let mut refused = device.encoder(lane).unwrap();
            assert!(matches!(
                refused.resolve_depth(
                    region(&copy, DEPTH),
                    region(&min, DEPTH),
                    DepthResolveMode::Min
                ),
                Err(Error::Unsupported("DX12 depth resolve format"))
            ));
        }
        let buffer = device
            .create_buffer(&BufferDesc {
                label: None,
                size: IMAGE_BYTES * 4,
                memory: MemoryClass::Readback,
                usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            })
            .unwrap();
        let setup = |samples, kind| pipeline(&device, &module, format, samples, kind);
        let write = setup(4, DrawKind::Write);
        let read_depth = setup(4, DrawKind::Depth);
        let read_stencil = setup(4, DrawKind::Stencil);
        let read_resolved = tested_resolve.then(|| setup(1, DrawKind::ResolvedDepth));
        let pattern = [
            [-4, -4],
            [1, -4],
            [3, 2],
            [6, 5],
            [-4, -4],
            [1, -4],
            [3, 2],
            [6, 5],
            [-4, -4],
            [-1, -1],
            [3, 2],
            [6, 5],
            [-4, -4],
            [-1, -1],
            [3, 2],
            [6, 5],
        ]
        .map(|[x, y]| SamplePosition { x, y });
        positions
            .set(
                &mut encoder,
                Some(SamplePositionPattern {
                    samples_per_pixel: 4,
                    pixel_count,
                    positions: &pattern[..(4 * pixel_count) as usize],
                }),
            )
            .unwrap();

        transition(
            &mut encoder,
            &source,
            BOTH,
            ImageLayout::Undefined,
            ImageLayout::DepthStencilAttachment,
        );
        draw(&device, &mut encoder, &source, &write, DrawKind::Write);
        transition(
            &mut encoder,
            &source,
            BOTH,
            ImageLayout::DepthStencilAttachment,
            ImageLayout::CopySrc,
        );
        // Seed the destination's depth pattern before plane-by-plane copies.
        // The destination otherwise starts with default sample positions.
        transition(
            &mut encoder,
            &copy,
            BOTH,
            ImageLayout::Undefined,
            ImageLayout::DepthStencilAttachment,
        );
        draw(&device, &mut encoder, &copy, &write, DrawKind::Clear);
        transition(
            &mut encoder,
            &copy,
            BOTH,
            ImageLayout::DepthStencilAttachment,
            ImageLayout::CopyDst,
        );
        for aspect in [DEPTH, STENCIL] {
            let from = region(&source, aspect);
            let to = region(&copy, aspect);
            encoder.copy_texture_support(&from, &to).unwrap();
            encoder.copy_texture(from, to).unwrap();
        }
        transition(
            &mut encoder,
            &copy,
            BOTH,
            ImageLayout::CopyDst,
            ImageLayout::DepthStencilAttachment,
        );

        for (index, kind, pipeline) in [
            (0, DrawKind::Depth, &read_depth),
            (1, DrawKind::Stencil, &read_stencil),
        ] {
            let color = draw(&device, &mut encoder, &copy, pipeline, kind).unwrap();
            copy_color(&mut encoder, &color, &buffer, index);
        }
        if let Some(pipeline) = read_resolved {
            transition(
                &mut encoder,
                &copy,
                DEPTH,
                ImageLayout::DepthStencilAttachment,
                ImageLayout::ResolveSrc,
            );
            for (output, mode) in [(&min, DepthResolveMode::Min), (&max, DepthResolveMode::Max)] {
                transition(
                    &mut encoder,
                    output,
                    DEPTH,
                    ImageLayout::Undefined,
                    ImageLayout::ResolveDst,
                );
                encoder
                    .resolve_depth(region(&copy, DEPTH), region(output, DEPTH), mode)
                    .unwrap();
                transition(
                    &mut encoder,
                    output,
                    DEPTH,
                    ImageLayout::ResolveDst,
                    ImageLayout::DepthStencilAttachment,
                );
            }
            positions.set(&mut encoder, None).unwrap();
            for (index, output) in [(2, &min), (3, &max)] {
                transition(
                    &mut encoder,
                    output,
                    STENCIL,
                    ImageLayout::Undefined,
                    ImageLayout::DepthStencilAttachment,
                );

                let color = draw(
                    &device,
                    &mut encoder,
                    output,
                    &pipeline,
                    DrawKind::ResolvedDepth,
                )
                .unwrap();
                copy_color(&mut encoder, &color, &buffer, index);
            }
        }
        let size = IMAGE_BYTES * if tested_resolve { 4 } else { 2 };
        let ticket = encoder.readback_buffer(&buffer, 0..size).unwrap();
        let point = submit(
            &device,
            lane,
            83_910 + index as u64,
            encoder.finish().unwrap(),
        );
        block(device.wait_completion(&point)).unwrap();
        // SAFETY: the completed point covers the copies and this readback range.
        let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
        let expected = if pixel_count == 4 {
            [64, 128, 64, 128]
        } else {
            [64; 4]
        };
        assert_mask(&bytes, 0, expected, format, "copied depth");
        assert_mask(&bytes, 1, expected, format, "copied stencil");
        if tested_resolve {
            assert_mask(&bytes, 2, [255; 4], format, "depth min");
            assert_mask(&bytes, 3, [0; 4], format, "depth max");
        }
        println!(
            "{format:?}: grid={pixel_count}, copied depth/stencil coverage={expected:?}, native depth MIN/MAX={tested_resolve}"
        );
    }
}

fn depth_resolve_admitted(
    encoder: &CommandEncoder<Dx12>,
    source: &Texture<Dx12>,
    min: &Texture<Dx12>,
    max: &Texture<Dx12>,
    format: TextureFormat,
) -> bool {
    let min = encoder.resolve_depth_support(
        &region(source, DEPTH),
        &region(min, DEPTH),
        DepthResolveMode::Min,
    );
    let max = encoder.resolve_depth_support(
        &region(source, DEPTH),
        &region(max, DEPTH),
        DepthResolveMode::Max,
    );
    match (min, max) {
        (Ok(()), Ok(())) => true,
        (
            Err(Error::Unsupported("DX12 depth resolve format")),
            Err(Error::Unsupported("DX12 depth resolve format")),
        ) => {
            eprintln!("{format:?}: native depth resolve format not advertised");
            false
        }
        result => panic!("{format:?}: unexpected depth resolve query {result:?}"),
    }
}

fn transition(
    encoder: &mut CommandEncoder<Dx12>,
    texture: &Texture<Dx12>,
    aspects: TextureAspects,
    old: ImageLayout,
    new: ImageLayout,
) {
    let usage = |layout| {
        let (stages, accesses) = match layout {
            ImageLayout::Undefined => (StageMask::EMPTY, AccessMask::EMPTY),
            ImageLayout::DepthStencilAttachment => (StageMask::FRAGMENT, AccessMask::DEPTH_WRITE),
            ImageLayout::CopySrc => (StageMask::COPY, AccessMask::COPY_READ),
            ImageLayout::CopyDst => (StageMask::COPY, AccessMask::COPY_WRITE),
            ImageLayout::ResolveSrc => (StageMask::COLOR_OUTPUT, AccessMask::DEPTH_READ),
            ImageLayout::ResolveDst if aspects == DEPTH => {
                (StageMask::COLOR_OUTPUT, AccessMask::DEPTH_WRITE)
            }
            ImageLayout::ColorAttachment | ImageLayout::ResolveDst => {
                (StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE)
            }
            _ => unreachable!(),
        };
        TextureUses { stages, accesses }
    };
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition {
                from: usage(old),
                to: usage(new),
            },
            ownership: None,
            layout: Some((old, new)),
        })])
        .unwrap();
}

fn region(texture: &Texture<Dx12>, aspect: TextureAspects) -> TextureRegion<'_, Dx12> {
    TextureRegion {
        texture,
        aspect,
        origin: [0; 3],
        mip: 0,
        extent: EXTENT,
    }
}

fn copy_color(
    encoder: &mut CommandEncoder<Dx12>,
    texture: &Texture<Dx12>,
    output: &Buffer<Dx12>,
    index: u64,
) {
    encoder
        .texture_to_buffer(
            region(texture, TextureAspects::COLOR),
            output,
            TexelCopyBufferLayout {
                offset: index * IMAGE_BYTES,
                bytes_per_row: ROW_BYTES,
                rows_per_image: 4,
            },
        )
        .unwrap();
}

fn assert_mask(bytes: &[u8], index: usize, expected: [u8; 4], format: TextureFormat, case: &str) {
    for (y, red) in expected.into_iter().enumerate() {
        let start = index * IMAGE_BYTES as usize + y * ROW_BYTES as usize;
        assert_eq!(bytes[start], red, "{format:?} {case}, row {y}");
        assert_eq!(
            &bytes[start + 4..start + 16],
            &[0; 12],
            "{format:?} {case}, row {y}"
        );
    }
}
