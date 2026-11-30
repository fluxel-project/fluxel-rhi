//! DX12 input-assembler format admission and vertex decoding.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block as block_on;

#[test]
fn compressed_vertex_formats_are_decoded() {
    check_vertex_color(VertexFormat::Unorm8(4), [255, 0, 0, 255], [255, 0, 0, 255]);
}

#[test]
fn packed_rgb10a2_vertex_color_is_normalized() {
    let packed = 1023u32 | (514 << 10) | (257 << 20) | (2 << 30);
    check_vertex_color(
        VertexFormat::Rgb10a2Unorm,
        packed.to_le_bytes(),
        [255, 128, 64, 170],
    );
}

#[test]
fn bgra_vertex_color_is_swizzled() {
    check_vertex_color(
        VertexFormat::Bgra8Unorm,
        [37, 103, 211, 169],
        [211, 103, 37, 169],
    );
}

fn check_vertex_color(format: VertexFormat, color_bytes: [u8; 4], expected: [u8; 4]) {
    let d = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let vs = block_on(d.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Dxil,
        bytes: Arc::from(include_bytes!("assets/vertex_formats.vs.dxil").as_slice()),
        entries: vec![ShaderEntryPoint {
            name: "vs_main".into(),
            stage: ShaderStage::Vertex,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    let ps = block_on(d.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Dxil,
        bytes: Arc::from(include_bytes!("assets/vertex_formats.ps.dxil").as_slice()),
        entries: vec![ShaderEntryPoint {
            name: "ps_main".into(),
            stage: ShaderStage::Fragment,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let descriptor = |color_format| RasterPipelineDesc {
        label: None,
        layout: layout.clone(),
        vertex: PipelineStage {
            module: vs.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: ps.clone(),
            entry: "ps_main".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![VertexBufferLayout {
            stride: 12,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float16(2),
                },
                VertexAttribute {
                    location: 1,
                    offset: 4,
                    format: color_format,
                },
                VertexAttribute {
                    location: 2,
                    offset: 8,
                    format: VertexFormat::Uint8(2),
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
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    };
    if format == VertexFormat::Unorm8(4) {
        for unsupported in [
            VertexFormat::Float16(3),
            VertexFormat::Uint8(3),
            VertexFormat::Sint8(3),
            VertexFormat::Unorm8(3),
            VertexFormat::Snorm8(3),
            VertexFormat::Uint16(3),
            VertexFormat::Sint16(3),
            VertexFormat::Unorm16(3),
            VertexFormat::Snorm16(3),
            VertexFormat::Float64(1),
            VertexFormat::Uint64(1),
        ] {
            let expected = Error::Unsupported("DX12 vertex format");
            assert_eq!(d.vertex_format_support(unsupported), Err(expected.clone()));
            assert_eq!(
                d.raster_pipeline_support(&descriptor(unsupported)),
                Err(expected.clone())
            );
            assert_eq!(
                block_on(d.raster_pipeline(descriptor(unsupported))).err(),
                Some(expected)
            );
        }
    }
    let candidate = descriptor(format);
    let support = d.vertex_format_support(format);
    assert_eq!(d.raster_pipeline_support(&candidate), support);
    let creation = block_on(d.raster_pipeline(candidate));
    let pipeline = match support {
        Ok(()) => creation.unwrap(),
        Err(error @ Error::Unsupported("DX12 input assembler vertex format"))
            if matches!(
                format,
                VertexFormat::Rgb10a2Unorm | VertexFormat::Bgra8Unorm
            ) =>
        {
            assert_eq!(creation.err(), Some(error));
            println!("VERTEX_FORMAT_UNAVAILABLE: {format:?}");
            return;
        }
        Err(error) => panic!("unexpected {format:?} capability result: {error:?}"),
    };
    let color = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [16, 16, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
            view_formats: vec![],
        })
        .unwrap();
    let view = d
        .create_view(
            &color,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let vertex = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 40,
            usage: BufferUsage::VERTEX.union(BufferUsage::COPY_DST),
            memory: MemoryClass::Device,
        })
        .unwrap();
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 4096,
            usage: BufferUsage::COPY_DST.union(BufferUsage::MAP_READ),
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut e = d.encoder(lane).unwrap();
    let mut data = vec![0x5a; 4];
    for (x, y) in [(0xbc00u16, 0xbc00u16), (0x3c00, 0xbc00), (0, 0x3c00)] {
        data.extend_from_slice(&x.to_ne_bytes());
        data.extend_from_slice(&y.to_ne_bytes());
        data.extend_from_slice(&color_bytes);
        data.extend_from_slice(&[3, 5, 0, 0]);
    }
    e.write_buffer(&vertex, 0, &data).unwrap();
    e.transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer: &vertex,
            range: 0..40,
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
    })])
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
                layers: 0..1,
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
    let attachments = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
        store: StoreOp::Store,
    })];
    let mut pass = e
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &attachments,
            depth_stencil: None,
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
    pass.set_vertex_buffer(0, &vertex, 4..40).unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    e.transition_resources(&[barrier(
        render,
        copy,
        (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
    )])
    .unwrap();
    e.texture_to_buffer(
        TextureRegion {
            texture: &color,
            mip: 0,
            origin: [0, 0, 0],
            extent: [16, 16, 1],
            aspect: TextureAspects::COLOR,
        },
        &dst,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: 256,
            rows_per_image: 16,
        },
    )
    .unwrap();
    let ticket = e.readback_buffer(&dst, 0..4096).unwrap();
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
    assert_eq!(&bytes[center..center + 4], &expected, "{format:?}");
    println!("{format:?} decoded readback: {expected:?}");
}
