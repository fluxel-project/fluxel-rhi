//! DX12 vertex-view admission and zero-stride execution coverage.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block as block_on;

const ZERO_STRIDE_SHADER: &[u8] = br#"
@vertex fn vs(@location(0) pos: vec2f, @location(1) instance_value: f32,
              @location(2) vertex_value: f32) -> @builtin(position) vec4f {
    let valid = instance_value == 42.0 && vertex_value == 24.0;
    return vec4f(pos, select(2.0, 0.5, valid), 1.0);
}
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
"#;

fn pipeline(device: &Device<fluxel_rhi_dx12::Dx12>) -> RasterPipeline<fluxel_rhi_dx12::Dx12> {
    let shader = |entry: &str, stage: ShaderStage| {
        block_on(device.shader(ShaderDesc {
            label: Some("zero-stride vertex view shader".into()),
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(ZERO_STRIDE_SHADER),
            entries: vec![ShaderEntryPoint {
                name: entry.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap()
    };
    let vertex = shader("vs", ShaderStage::Vertex);
    let fragment = shader("fs", ShaderStage::Fragment);
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    block_on(device.raster_pipeline(RasterPipelineDesc {
        label: Some("zero-stride vertex view pipeline".into()),
        layout,
        vertex: PipelineStage {
            module: vertex,
            entry: "vs".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: fragment,
            entry: "fs".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![
            VertexBufferLayout {
                stride: 8,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32(2),
                }],
            },
            VertexBufferLayout {
                stride: 0,
                step_mode: VertexStepMode::Instance,
                attributes: vec![VertexAttribute {
                    location: 1,
                    offset: 0,
                    format: VertexFormat::Float32(1),
                }],
            },
            VertexBufferLayout {
                stride: 0,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    location: 2,
                    offset: 0,
                    format: VertexFormat::Float32(1),
                }],
            },
        ],
        color_targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        })],
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }))
    .unwrap()
}

fn color_target(
    device: &Device<fluxel_rhi_dx12::Dx12>,
) -> (
    Texture<fluxel_rhi_dx12::Dx12>,
    TextureView<fluxel_rhi_dx12::Dx12>,
) {
    let texture = device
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
        .unwrap();
    let view = device
        .create_view(
            &texture,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    (texture, view)
}

fn raster_desc<'a>(
    colors: &'a [Option<ColorAttachment<'a, fluxel_rhi_dx12::Dx12>>; 1],
) -> RasterPassDesc<'a, fluxel_rhi_dx12::Dx12> {
    RasterPassDesc {
        label: None,
        colors,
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
    }
}

#[test]
fn primary_and_bundle_reject_invalid_vertex_views() {
    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let pipeline = pipeline(&device);
    let (color, view) = color_target(&device);
    let valid = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 8,
            usage: BufferUsage::VERTEX,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let copy_only = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 8,
            usage: BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();

    for (buffer, range, expected) in [
        (
            &copy_only,
            0..4,
            Error::Unsupported("DX12 vertex buffer usage"),
        ),
        (&valid, 4..u64::MAX, Error::InvalidRange),
    ] {
        let colors = [Some(ColorAttachment {
            view: AttachmentView::Texture(&view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            store: StoreOp::Store,
        })];
        let desc = raster_desc(&colors);
        let mut encoder = device.encoder(lane).unwrap();
        encoder
            .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &color,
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
                        stages: StageMask::COLOR_OUTPUT,
                        accesses: AccessMask::COLOR_WRITE,
                    },
                },
                layout: Some((ImageLayout::Undefined, ImageLayout::ColorAttachment)),
                ownership: None,
            })])
            .unwrap();
        let mut pass = encoder.begin_raster(&desc).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        assert_eq!(
            pass.set_vertex_buffer(0, buffer, range.clone()),
            Err(expected.clone())
        );
        drop(pass);

        let domain = device.secondary().unwrap();
        let mut secondary = domain
            .begin(&SecondaryRasterDesc {
                color_formats: vec![Some(TextureFormat::Rgba8Unorm)],
                depth_stencil_format: None,
                samples: 1,
                multiview_mask: None,
            })
            .unwrap();
        secondary.set_pipeline(&pipeline).unwrap();
        assert_eq!(secondary.set_vertex_buffer(0, buffer, range), Err(expected));
    }
}

#[test]
fn zero_stride_vertex_views_render_in_primary_and_bundle() {
    run_zero_stride(false);
    run_zero_stride(true);
}

fn run_zero_stride(bundle: bool) {
    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let pipeline = pipeline(&device);
    let (color, view) = color_target(&device);
    let positions = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 24,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let constants = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 8,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 2048,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let positions_data: [f32; 6] = [-0.8, -0.8, 0.8, -0.8, 0.0, 0.8];
    encoder
        .write_buffer(
            &positions,
            0,
            &positions_data
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    encoder
        .write_buffer(
            &constants,
            0,
            &[42.0f32.to_ne_bytes(), 24.0f32.to_ne_bytes()].concat(),
        )
        .unwrap();
    encoder
        .transition_resources(&[(&positions, 24), (&constants, 8)].map(|(buffer, size)| {
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer,
                    range: 0..size,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: BufferUses {
                        stages: StageMask::VERTEX_INPUT,
                        accesses: AccessMask::VERTEX_READ,
                    },
                },
                ownership: None,
            })
        }))
        .unwrap();
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let transition = |from, to, layout| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layout),
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[transition(
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )])
        .unwrap();
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Store,
    })];
    let inheritance = SecondaryRasterDesc {
        color_formats: vec![Some(TextureFormat::Rgba8Unorm)],
        depth_stencil_format: None,
        samples: 1,
        multiview_mask: None,
    };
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
            secondary_inheritance: bundle.then_some(inheritance.clone()),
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
    if bundle {
        let domain = device.secondary().unwrap();
        let mut secondary = domain.begin(&inheritance).unwrap();
        secondary.set_pipeline(&pipeline).unwrap();
        secondary.set_vertex_buffer(0, &positions, 0..24).unwrap();
        secondary.set_vertex_buffer(1, &constants, 0..4).unwrap();
        secondary.set_vertex_buffer(2, &constants, 4..8).unwrap();
        secondary.draw(0..3, 1..3).unwrap();
        let command = domain.finish(secondary).unwrap();
        domain.execute(&mut pass, &command).unwrap();
    } else {
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_vertex_buffer(0, &positions, 0..24).unwrap();
        pass.set_vertex_buffer(1, &constants, 0..4).unwrap();
        // A 4-byte base is intentionally not D3D12's common 16-byte alignment.
        pass.set_vertex_buffer(2, &constants, 4..8).unwrap();
        pass.draw(0..3, 1..3).unwrap();
    }
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            render,
            copy,
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &color,
                mip: 0,
                origin: [0, 0, 0],
                extent: [8, 8, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 8,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..2048).unwrap();
    // SAFETY: the single step uses the same graphics lane as the recording.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 915,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: ownership of the recorded pass and copy transfers to the queue.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let point = match outcome {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("submission rejected"),
    };
    block_on(device.wait_completion(&point)).unwrap();
    // SAFETY: the awaited completion point covers this readback ticket.
    let bytes = unsafe { block_on(device.read_after(ticket, &point)).unwrap().bytes };
    let center = 4 * 256 + 4 * 4;
    assert_eq!(
        &bytes[center..center + 4],
        &[255, 0, 0, 255],
        "bundle={bundle}"
    );
    println!("zero stride and 4-byte offset readback passed, bundle={bundle}");
}
