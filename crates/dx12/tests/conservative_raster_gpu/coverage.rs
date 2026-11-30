//! Readback oracle for the conservative-raster coverage superset contract.

use super::*;
use std::sync::Arc;

/// Draws the same sub-pixel triangle with ordinary and conservative raster
/// state. `desc` supplies the fixture's WGSL shader and pipeline layout.
pub(super) fn assert_coverage(device: &Device<Dx12>, desc: &RasterPipelineDesc<Dx12>) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut ordinary_desc = desc.clone();
    ordinary_desc.primitive.conservative = false;
    let mut conservative_desc = desc.clone();
    conservative_desc.primitive.conservative = true;
    let ordinary = block(device.raster_pipeline(ordinary_desc)).unwrap();
    let conservative = block(device.raster_pipeline(conservative_desc)).unwrap();
    let color = |device: &Device<Dx12>| {
        device
            .create_texture(&TextureDesc {
                label: None,
                dimension: TextureDimension::D2,
                extent: [8, 8, 1],
                array_layers: 1,
                format: TextureFormat::Rgba8Unorm,
                mip_levels: 1,
                samples: 1,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                view_formats: vec![],
            })
            .unwrap()
    };
    let ordinary_color = color(device);
    let conservative_color = color(device);
    let ordinary_view = view(device, &ordinary_color);
    let conservative_view = view(device, &conservative_color);
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4096,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    encoder
        .transition_resources(&[
            transition(
                &ordinary_color,
                empty,
                render,
                ImageLayout::Undefined,
                ImageLayout::ColorAttachment,
            ),
            transition(
                &conservative_color,
                empty,
                render,
                ImageLayout::Undefined,
                ImageLayout::ColorAttachment,
            ),
        ])
        .unwrap();
    draw(&mut encoder, &ordinary, &ordinary_view);
    draw(&mut encoder, &conservative, &conservative_view);
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    encoder
        .transition_resources(&[
            transition(
                &ordinary_color,
                render,
                copy,
                ImageLayout::ColorAttachment,
                ImageLayout::CopySrc,
            ),
            transition(
                &conservative_color,
                render,
                copy,
                ImageLayout::ColorAttachment,
                ImageLayout::CopySrc,
            ),
        ])
        .unwrap();
    for (texture, offset) in [(&ordinary_color, 0), (&conservative_color, 2048)] {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture,
                    mip: 0,
                    origin: [0, 0, 0],
                    extent: [8, 8, 1],
                    aspect: TextureAspects::COLOR,
                },
                &readback,
                TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: 256,
                    rows_per_image: 8,
                },
            )
            .unwrap();
    }
    let ticket = encoder.readback_buffer(&readback, 0..4096).unwrap();
    let work = encoder.finish().unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_952,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("conservative-raster submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let pixel = |offset: usize, x: usize, y: usize| -> [u8; 4] {
        bytes[offset + y * 256 + x * 4..offset + y * 256 + x * 4 + 4]
            .try_into()
            .unwrap()
    };
    let covered = |color: [u8; 4]| color[0] != 0;
    let rows = |offset| {
        std::array::from_fn::<u8, 8, _>(|y| {
            (0..8).fold(0, |mask, x| {
                mask | (u8::from(covered(pixel(offset, x, y))) << x)
            })
        })
    };
    println!("ordinary coverage rows: {:?}", rows(0));
    println!("conservative coverage rows: {:?}", rows(2048));
    println!(
        "partially covered pixel (2,2): {:?} -> {:?}",
        pixel(0, 2, 2),
        pixel(2048, 2, 2)
    );
    for y in 0..8 {
        for x in 0..8 {
            assert!(
                !covered(pixel(0, x, y)) || covered(pixel(2048, x, y)),
                "conservative draw lost ordinary coverage at ({x}, {y})"
            );
        }
    }
    assert!(
        covered(pixel(0, 1, 1)),
        "ordinary interior pixel is covered"
    );
    assert!(
        !covered(pixel(0, 2, 2)),
        "ordinary center-outside pixel is clear"
    );
    assert!(
        covered(pixel(2048, 2, 2)),
        "conservative partial pixel is covered"
    );
    assert!(
        !covered(pixel(0, 6, 6)) && !covered(pixel(2048, 6, 6)),
        "far pixel stays clear"
    );
}

fn view(device: &Device<Dx12>, texture: &Texture<Dx12>) -> TextureView<Dx12> {
    device
        .create_view(
            texture,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap()
}

fn transition<'a>(
    texture: &'a Texture<Dx12>,
    from: TextureUses,
    to: TextureUses,
    old: ImageLayout,
    new: ImageLayout,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition { from, to },
        layout: Some((old, new)),
        ownership: None,
    })
}

fn draw(
    encoder: &mut CommandEncoder<Dx12>,
    pipeline: &RasterPipeline<Dx12>,
    view: &TextureView<Dx12>,
) {
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 0.0])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: 8,
                height: 8,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(Rect {
        x: 0,
        y: 0,
        width: 8,
        height: 8,
    })
    .unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
}
