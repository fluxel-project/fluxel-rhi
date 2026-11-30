//! Real GPU checks for stencil clear, write and comparison.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block as block_on;

#[test]
fn stencil_clear_write_and_reference_control_color() {
    check_stencil_layers(TextureFormat::Depth24PlusStencil8);
}

#[test]
fn stencil8_clear_replace_and_readonly_comparison_use_distinct_array_layers() {
    check_stencil_layers(TextureFormat::Stencil8);
}

fn check_stencil_layers(format: TextureFormat) {
    let stencil_only = format == TextureFormat::Stencil8;
    let aspects = if stencil_only {
        TextureAspects::STENCIL
    } else {
        TextureAspects::DEPTH | TextureAspects::STENCIL
    };
    let d = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let shader = |bytes: &'static [u8], name: &str, stage| {
        block_on(d.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: name.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap()
    };
    let vs = shader(
        include_bytes!("../../rhi/examples/assets/01_triangle/triangle_vs.dxil"),
        "vs_main",
        ShaderStage::Vertex,
    );
    let ps = shader(
        include_bytes!("../../rhi/examples/assets/01_triangle/triangle_ps.dxil"),
        "ps_main",
        ShaderStage::Fragment,
    );
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let face = StencilFaceState {
        compare: CompareFunction::Equal,
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
    };
    let pipeline = block_on(d.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout: layout.clone(),
        vertex: PipelineStage {
            module: vs.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: ps,
            entry: "ps_main".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![VertexBufferLayout {
            stride: 24,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32(3),
                },
                VertexAttribute {
                    location: 1,
                    offset: 12,
                    format: VertexFormat::Float32(3),
                },
            ],
        }],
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
            format,
            depth_write_enabled: false,
            depth_compare: CompareFunction::Always,
            stencil_front: face,
            stencil_back: face,
            stencil_read_mask: 255,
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
    }))
    .unwrap();
    let stencil_write_desc = RasterPipelineDesc {
        label: None,
        layout: layout.clone(),
        vertex: PipelineStage {
            module: vs.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: None,
        vertex_buffers: vec![VertexBufferLayout {
            stride: 24,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32(3),
                },
                VertexAttribute {
                    location: 1,
                    offset: 12,
                    format: VertexFormat::Float32(3),
                },
            ],
        }],
        color_targets: vec![],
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
            format,
            depth_write_enabled: false,
            depth_compare: CompareFunction::Always,
            stencil_front: StencilFaceState {
                compare: CompareFunction::Always,
                pass: StencilOperation::Replace,
                ..face
            },
            stencil_back: StencilFaceState {
                compare: CompareFunction::Always,
                pass: StencilOperation::Replace,
                ..face
            },
            stencil_read_mask: 255,
            stencil_write_mask: 255,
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
    if stencil_only {
        let depth = stencil_write_desc.depth_stencil.unwrap();
        for (label, invalid) in [
            (
                "depth writes",
                DepthStencilState {
                    depth_write_enabled: true,
                    ..depth
                },
            ),
            (
                "depth comparison",
                DepthStencilState {
                    depth_compare: CompareFunction::Less,
                    ..depth
                },
            ),
            (
                "constant depth bias",
                DepthStencilState {
                    depth_bias_constant: 1,
                    ..depth
                },
            ),
            (
                "slope depth bias",
                DepthStencilState {
                    depth_bias_slope_scale: 1.0,
                    ..depth
                },
            ),
            (
                "depth bias clamp",
                DepthStencilState {
                    depth_bias_clamp: 1.0,
                    ..depth
                },
            ),
        ] {
            let desc = RasterPipelineDesc {
                depth_stencil: Some(invalid),
                ..stencil_write_desc.clone()
            };
            let expected = d.raster_pipeline_support(&desc).unwrap_err();
            assert_eq!(
                block_on(d.raster_pipeline(desc)).err(),
                Some(expected),
                "{label}"
            );
        }
        assert!(
            block_on(d.raster_pipeline_with_dynamic_depth_bias(
                stencil_write_desc.clone(),
                DynamicDepthBias {
                    constant: 1,
                    slope_scale: 0.0,
                    clamp: 0.0
                },
            ))
            .is_err()
        );
    }
    let depth_pipeline = block_on(d.raster_pipeline(stencil_write_desc)).unwrap();
    let color = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [16, 16, 1],
            array_layers: 2,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
            view_formats: vec![],
        })
        .unwrap();
    let depth = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [16, 16, 1],
            array_layers: 2,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let views = |texture: &Texture<_>, format, aspect| {
        (0..2)
            .map(|layer| {
                d.create_view(
                    texture,
                    &TextureViewDesc {
                        format,
                        dimension: TextureViewDimension::D2Array,
                        aspects: aspect,
                        mips: 0..1,
                        layers: layer..layer + 1,
                    },
                )
                .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let colors = views(&color, TextureFormat::Rgba8Unorm, TextureAspects::COLOR);
    let depths = views(&depth, format, aspects);
    let vertex = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 72,
            usage: BufferUsage::VERTEX.union(BufferUsage::COPY_DST),
            memory: MemoryClass::Device,
        })
        .unwrap();
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 8192,
            usage: BufferUsage::COPY_DST.union(BufferUsage::MAP_READ),
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut e = d.encoder(lane).unwrap();
    let vertices: [f32; 18] = [
        -0.8, -0.8, 0.5, 1.0, 0.0, 0.0, 0.8, -0.8, 0.5, 1.0, 0.0, 0.0, 0.0, 0.8, 0.5, 1.0, 0.0, 0.0,
    ];
    e.write_buffer(
        &vertex,
        0,
        &vertices
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect::<Vec<_>>(),
    )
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
    let barrier = |from, to, layouts| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..2,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    e.transition_resources(&[barrier(
        empty,
        render,
        (ImageLayout::Undefined, ImageLayout::ColorAttachment),
    )])
    .unwrap();
    let stencil_write = TextureUses {
        stages: StageMask::FRAGMENT,
        accesses: if stencil_only {
            AccessMask::STENCIL_WRITE
        } else {
            AccessMask::DEPTH_WRITE
        },
    };
    let stencil_barrier = |from, to, layouts| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &depth,
                aspects,
                mips: 0..1,
                layers: 0..2,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    e.transition_resources(&[stencil_barrier(
        empty,
        stencil_write,
        (ImageLayout::Undefined, ImageLayout::DepthStencilAttachment),
    )])
    .unwrap();
    // Clear both stencil layers, then replace only the second layer's triangle with reference 7.
    for layer in 0..2 {
        let attachment = DepthStencilAttachment {
            view: AttachmentView::Texture(&depths[layer]),
            depth: (!stencil_only).then_some((LoadOp::Clear(1.0), StoreOp::Store)),
            stencil: Some((LoadOp::Clear(0), StoreOp::Store)),
            depth_read_only: false,
            stencil_read_only: false,
        };
        let mut pass = e
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &[],
                depth_stencil: Some(attachment),
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: 16,
                    height: 16,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        if layer == 1 {
            pass.set_pipeline(&depth_pipeline).unwrap();
            pass.stencil_reference(7).unwrap();
            pass.set_vertex_buffer(0, &vertex, 0..72).unwrap();
            pass.draw(0..3, 0..1).unwrap();
        }
        pass.finish().unwrap();
    }
    if stencil_only {
        e.transition_resources(&[stencil_barrier(
            stencil_write,
            TextureUses {
                stages: StageMask::FRAGMENT,
                accesses: AccessMask::STENCIL_READ,
            },
            (
                ImageLayout::DepthStencilAttachment,
                ImageLayout::DepthReadOnly,
            ),
        )])
        .unwrap();
    }
    for layer in 0..2 {
        let attachments = [Some(ColorAttachment {
            view: AttachmentView::Texture(&colors[layer]),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            store: StoreOp::Store,
        })];
        let depth_attachment = DepthStencilAttachment {
            view: AttachmentView::Texture(&depths[layer]),
            depth: (!stencil_only).then_some((LoadOp::Load, StoreOp::Store)),
            stencil: Some((LoadOp::Load, StoreOp::Store)),
            depth_read_only: false,
            stencil_read_only: stencil_only,
        };
        let mut pass = e
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &attachments,
                depth_stencil: Some(depth_attachment),
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: 16,
                    height: 16,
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
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        })
        .unwrap();
        pass.scissor(Rect {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        })
        .unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.stencil_reference(7).unwrap();
        pass.set_vertex_buffer(0, &vertex, 0..72).unwrap();
        pass.draw(0..3, 0..1).unwrap();
        pass.finish().unwrap();
    }
    e.transition_resources(&[barrier(
        render,
        copy,
        (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
    )])
    .unwrap();
    for layer in 0..2 {
        e.texture_to_buffer(
            TextureRegion {
                texture: &color,
                mip: 0,
                origin: [0, 0, layer],
                extent: [16, 16, 1],
                aspect: TextureAspects::COLOR,
            },
            &dst,
            TexelCopyBufferLayout {
                offset: u64::from(layer) * 4096,
                bytes_per_row: 256,
                rows_per_image: 16,
            },
        )
        .unwrap();
    }
    let ticket = e.readback_buffer(&dst, 0..8192).unwrap();
    let id = PlanId {
        device: d.id(),
        ordinal: 755321,
    };
    // SAFETY: the one-step plan uses this device's graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the work is consumed once on its recording lane.
    let outcome = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![e.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let point = match outcome {
        SubmitOutcome::Accepted(r) => r.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("submission rejected"),
    };
    block_on(d.wait_completion(&point)).unwrap();
    // SAFETY: the awaited completion point covers the readback.
    let bytes = unsafe { block_on(d.read_after(ticket, &point)).unwrap().bytes };
    let center = 8 * 256 + 8 * 4;
    println!(
        "{format:?}: clear layer center {:?}, replace layer center {:?}",
        &bytes[center..center + 4],
        &bytes[4096 + center..4096 + center + 4],
    );
    assert_eq!(
        &bytes[center..center + 4],
        &[0, 0, 0, 255],
        "clear value 0 must fail comparison with reference 7"
    );
    assert!(
        bytes[4096 + center] > 100,
        "replace with reference 7 must pass comparison"
    );
    let outside = 4096 + 256 + 4;
    assert_eq!(
        &bytes[outside..outside + 4],
        &[0, 0, 0, 255],
        "unwritten stencil must still fail"
    );
}
