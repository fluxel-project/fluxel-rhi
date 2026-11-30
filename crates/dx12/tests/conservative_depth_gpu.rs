//! Native conservative-depth, discard, and fragment side-effect readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const WIDTH: u32 = 8;
const HEIGHT: u32 = 8;
const ROW: u64 = 256;
const PLANE: u64 = ROW * HEIGHT as u64;
const LAYERS: u32 = 4;
const STORAGE_OFFSET: u64 = 2 * LAYERS as u64 * PLANE;

fn transition<'a>(
    texture: &'a Texture<Dx12>,
    aspects: TextureAspects,
    from: TextureUses,
    to: TextureUses,
    layout: (ImageLayout, ImageLayout),
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects,
            mips: 0..1,
            layers: 0..LAYERS,
        },
        usage: StateTransition { from, to },
        layout: Some(layout),
        ownership: None,
    })
}

#[test]
fn native_conservative_depth_outputs_and_discard_read_back() {
    for (ordinal, format) in [ShaderFormat::Hlsl(60), ShaderFormat::Dxil]
        .into_iter()
        .enumerate()
    {
        check_native_conservative_depth(format, 8210 + ordinal as u64);
    }
}

fn check_native_conservative_depth(format: ShaderFormat, ordinal: u64) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let shader = |bytes: &'static [u8], entry: &str, stage| {
        block(device.shader(ShaderDesc {
            label: None,
            format,
            bytes: Arc::from(match format {
                ShaderFormat::Hlsl(_) => {
                    include_bytes!("assets/conservative_depth.hlsl").as_slice()
                }
                _ => bytes,
            }),
            entries: vec![ShaderEntryPoint {
                name: entry.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap()
    };
    let vertex = shader(
        include_bytes!("assets/conservative_depth_vertex.dxil"),
        "vertex",
        ShaderStage::Vertex,
    );
    let storage_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Fragment],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 4,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&storage_layout],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = |fragment: &'static [u8], entry| {
        let face = StencilFaceState {
            compare: CompareFunction::Always,
            fail: StencilOperation::Keep,
            depth_fail: StencilOperation::Keep,
            pass: StencilOperation::Keep,
        };
        let candidate = RasterPipelineDesc {
            label: None,
            layout: layout.clone(),
            vertex: PipelineStage {
                module: vertex.clone(),
                entry: "vertex".into(),
                constants: vec![],
            },
            fragment: Some(PipelineStage {
                module: shader(fragment, entry, ShaderStage::Fragment),
                entry: entry.into(),
                constants: vec![],
            }),
            vertex_buffers: vec![],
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
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil_front: face,
                stencil_back: face,
                stencil_read_mask: 0,
                stencil_write_mask: 0,
                depth_bias_constant: 0,
                depth_bias_slope_scale: 0.0,
                depth_bias_clamp: 0.0,
            }),
            multisample: MultisampleState {
                count: 1,
                mask: u64::from(u32::MAX),
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        };
        device.raster_pipeline_support(&candidate).unwrap();
        block(device.raster_pipeline(candidate)).unwrap()
    };
    let greater = pipeline(
        include_bytes!("assets/conservative_depth_greater.dxil"),
        "greater",
    );
    let less = pipeline(
        include_bytes!("assets/conservative_depth_less.dxil"),
        "less",
    );
    let discard = pipeline(
        include_bytes!("assets/conservative_depth_discard.dxil"),
        "discard_output",
    );
    let raster = pipeline(
        include_bytes!("assets/conservative_depth_raster.dxil"),
        "raster_depth",
    );
    let texture = |format, aspects| {
        let texture = device
            .create_texture(&TextureDesc {
                label: None,
                dimension: TextureDimension::D2,
                extent: [WIDTH, HEIGHT, 1],
                array_layers: LAYERS,
                format,
                mip_levels: 1,
                samples: 1,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                view_formats: vec![],
            })
            .unwrap();
        let views = (0..LAYERS)
            .map(|layer| {
                device
                    .create_view(
                        &texture,
                        &TextureViewDesc {
                            format,
                            dimension: TextureViewDimension::D2Array,
                            aspects,
                            mips: 0..1,
                            layers: layer..layer + 1,
                        },
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();
        (texture, views)
    };
    let (color, colors) = texture(TextureFormat::Rgba8Unorm, TextureAspects::COLOR);
    let (depth, depths) = texture(TextureFormat::Depth32Float, TextureAspects::DEPTH);
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: STORAGE_OFFSET + 4,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let storage = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let storage_group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &storage_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &storage,
                    range: 0..4,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let color_use = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let depth_use = TextureUses {
        stages: StageMask::FRAGMENT,
        accesses: AccessMask::DEPTH_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&storage, 0, &[0; 4]).unwrap();
    let buffer_barrier = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &storage,
                range: 0..4,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let shader_write = BufferUses {
        stages: StageMask::FRAGMENT,
        accesses: AccessMask::SHADER_WRITE,
    };
    encoder
        .transition_resources(&[
            transition(
                &color,
                TextureAspects::COLOR,
                empty,
                color_use,
                (ImageLayout::Undefined, ImageLayout::ColorAttachment),
            ),
            transition(
                &depth,
                TextureAspects::DEPTH,
                empty,
                depth_use,
                (ImageLayout::Undefined, ImageLayout::DepthStencilAttachment),
            ),
            buffer_barrier(
                BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
                shader_write,
            ),
        ])
        .unwrap();
    for (layer, pipeline) in [&greater, &less, &discard, &raster].into_iter().enumerate() {
        let colors = [Some(ColorAttachment {
            view: AttachmentView::Texture(&colors[layer]),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            store: StoreOp::Store,
        })];
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &colors,
                depth_stencil: Some(DepthStencilAttachment {
                    view: AttachmentView::Texture(&depths[layer]),
                    depth: Some((LoadOp::Clear(1.0), StoreOp::Store)),
                    stencil: None,
                    depth_read_only: false,
                    stencil_read_only: false,
                }),
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: WIDTH,
                    height: HEIGHT,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        pass.set_pipeline(pipeline).unwrap();
        pass.set_bind_group(0, &storage_group, &[]).unwrap();
        pass.draw(0..3, 0..1).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[
            transition(
                &color,
                TextureAspects::COLOR,
                color_use,
                copy,
                (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
            ),
            transition(
                &depth,
                TextureAspects::DEPTH,
                depth_use,
                copy,
                (ImageLayout::DepthStencilAttachment, ImageLayout::CopySrc),
            ),
            buffer_barrier(
                shader_write,
                BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            ),
        ])
        .unwrap();
    for (plane, (texture, aspect)) in [
        (&depth, TextureAspects::DEPTH),
        (&color, TextureAspects::COLOR),
    ]
    .into_iter()
    .enumerate()
    {
        for layer in 0..LAYERS {
            encoder
                .texture_to_buffer(
                    TextureRegion {
                        texture,
                        mip: 0,
                        origin: [0, 0, layer],
                        extent: [WIDTH, HEIGHT, 1],
                        aspect,
                    },
                    &output,
                    TexelCopyBufferLayout {
                        offset: (plane as u64 * u64::from(LAYERS) + u64::from(layer)) * PLANE,
                        bytes_per_row: ROW as u32,
                        rows_per_image: HEIGHT,
                    },
                )
                .unwrap();
        }
    }
    encoder
        .copy_buffer(&storage, 0, &output, STORAGE_OFFSET, 4)
        .unwrap();
    let ticket = encoder
        .readback_buffer(&output, 0..STORAGE_OFFSET + 4)
        .unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: The single commands step uses the graphics lane that recorded the work.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: The recording is submitted once to its originating device and lane.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("conservative-depth submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: The completed submission covers the output ticket.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    let depth_at = |layer: usize| {
        f32::from_le_bytes(
            bytes[layer * PLANE as usize + 4 * ROW as usize + 4 * 4
                ..layer * PLANE as usize + 4 * ROW as usize + 4 * 4 + 4]
                .try_into()
                .unwrap(),
        )
    };
    assert_eq!(depth_at(0), 0.75);
    assert_eq!(depth_at(1), 0.25);
    assert_eq!(depth_at(2), 1.0);
    assert_eq!(depth_at(3), 0.5);
    let color_at = |layer: usize| {
        let offset = (LAYERS as usize + layer) * PLANE as usize + 4 * ROW as usize + 4 * 4;
        &bytes[offset..offset + 4]
    };
    assert_eq!(color_at(0), &[255, 0, 0, 255]);
    assert_eq!(color_at(1), &[0, 255, 0, 255]);
    assert_eq!(color_at(2), &[0, 0, 0, 255]);
    assert_eq!(color_at(3), &[0, 0, 255, 255]);
    assert_eq!(&bytes[STORAGE_OFFSET as usize..], &0.5f32.to_le_bytes());
    println!(
        "{format:?}: greater 0.75/red, less 0.25/green, discard 1.0/black with UAV input 0.5, raster 0.5/blue"
    );
}
