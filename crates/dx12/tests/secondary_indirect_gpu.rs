//! Secondary indirect replay on a real Direct3D 12 device.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn secondary_nonindexed_indirect_replays_and_restores_primary_state() {
    run(false);
}

#[test]
fn secondary_indexed_indirect_replays_and_restores_primary_state() {
    run(true);
}

fn run(indexed: bool) {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let shader = |bytes: &'static [u8], entry: &str, stage| {
        block(d.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: entry.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap()
    };
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = block(d.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: shader(
                include_bytes!("../../rhi/examples/assets/01_triangle/triangle_vs.dxil"),
                "vs_main",
                ShaderStage::Vertex,
            ),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader(
                include_bytes!("../../rhi/examples/assets/01_triangle/triangle_ps.dxil"),
                "ps_main",
                ShaderStage::Fragment,
            ),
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
            blend: Some(BlendState {
                color: BlendComponent {
                    src_factor: BlendFactor::One,
                    dst_factor: BlendFactor::One,
                    operation: BlendOperation::Add,
                },
                alpha: BlendComponent {
                    src_factor: BlendFactor::One,
                    dst_factor: BlendFactor::Zero,
                    operation: BlendOperation::Add,
                },
            }),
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
    .unwrap();
    let vertices = |size| {
        d.create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap()
    };
    let bundle_vertices = vertices(144);
    let primary_vertices = vertices(72);
    let arguments = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 128,
            usage: BufferUsage::INDIRECT | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let index = indexed.then(|| {
        d.create_buffer(&BufferDesc {
            label: None,
            size: 12,
            usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap()
    });
    let color = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [16, 16, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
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
    let readback = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 4096,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();

    let signature = SecondaryRasterDesc {
        color_formats: vec![Some(TextureFormat::Rgba8Unorm)],
        depth_stencil_format: None,
        samples: 1,
        multiview_mask: None,
    };
    let domain = d.secondary().unwrap();
    assert!(domain.supports_indirect_draw());
    assert!(domain.supports_multi_draw());
    let mut secondary = domain.begin(&signature).unwrap();
    secondary.set_pipeline(&pipeline).unwrap();
    secondary
        .set_vertex_buffer(0, &bundle_vertices, 0..144)
        .unwrap();
    secondary
        .viewport(Viewport {
            x: 0.,
            y: 0.,
            width: 16.,
            height: 16.,
            min_depth: 0.,
            max_depth: 1.,
        })
        .unwrap();
    if let Some(index) = &index {
        secondary
            .set_index_buffer(index, 0..12, IndexFormat::Uint16)
            .unwrap();
    }
    // The zero-count green record would visibly touch the middle-right band.
    secondary
        .scissor(Rect {
            x: 8,
            y: 6,
            width: 8,
            height: 4,
        })
        .unwrap();
    secondary.multi_draw(&arguments, 0, 0, 0, indexed).unwrap();
    secondary
        .scissor(Rect {
            x: 0,
            y: 2,
            width: 8,
            height: 4,
        })
        .unwrap();
    secondary.draw_indirect(&arguments, 32, indexed).unwrap();
    // The 32-byte stride deliberately leaves padding after each DX12 argument.
    secondary
        .scissor(Rect {
            x: 0,
            y: 10,
            width: 16,
            height: 4,
        })
        .unwrap();
    secondary
        .multi_draw(&arguments, 64, 2, 32, indexed)
        .unwrap();
    let bundle = domain.finish(secondary).unwrap();

    let mut records = [0u8; 128];
    let record = |start: u32| -> Vec<u32> {
        if indexed {
            vec![3, 1, start, 0, 0]
        } else {
            vec![3, 1, start, 0]
        }
    };
    // Zero-count is green; ordinary work is red; padded work is red and green.
    for (offset, record_words) in [
        (0usize, record(3)),
        (32, record(0)),
        (64, record(0)),
        (96, record(3)),
    ] {
        for (word, value) in record_words.iter().enumerate() {
            records[offset + word * 4..offset + word * 4 + 4].copy_from_slice(&value.to_ne_bytes());
        }
    }
    // Complete resource preparation before dropping public resource handles.
    let mut upload = d.encoder(lane).unwrap();
    upload.write_buffer(&arguments, 0, &records).unwrap();
    for (buffer, bytes) in [
        (
            &bundle_vertices,
            [
                triangle(-0.5, [0.25, 0., 0.]),
                triangle(0.5, [0., 0.25, 0.]),
            ]
            .concat(),
        ),
        (&primary_vertices, triangle(0.5, [0., 0.25, 0.]).to_vec()),
    ] {
        upload.write_buffer(buffer, 0, &bytes).unwrap();
        upload
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer,
                    range: 0..bytes.len() as u64,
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
    }
    if let Some(index) = &index {
        let indices = [0u16, 1, 2, 3, 4, 5]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect::<Vec<_>>();
        upload.write_buffer(index, 0, &indices).unwrap();
        upload
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: index,
                    range: 0..12,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: BufferUses {
                        stages: StageMask::VERTEX_INPUT,
                        accesses: AccessMask::INDEX_READ,
                    },
                },
                ownership: None,
            })])
            .unwrap();
    }
    upload
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &arguments,
                range: 0..128,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses {
                    stages: StageMask::INDIRECT,
                    accesses: AccessMask::INDIRECT_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    let upload_point = submit(&d, lane, 1, upload.finish().unwrap());
    block(d.wait_completion(&upload_point)).unwrap();
    drop(index);
    drop(arguments);
    drop(bundle_vertices);

    let mut encoder = d.encoder(lane).unwrap();
    let texture_barrier = |from, to, layouts| {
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
    let empty_texture = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render_texture = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy_texture = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    encoder
        .transition_resources(&[texture_barrier(
            empty_texture,
            render_texture,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )])
        .unwrap();
    let attachments = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0., 0., 0., 1.])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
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
            secondary_inheritance: Some(signature),
        })
        .unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_vertex_buffer(0, &primary_vertices, 0..72).unwrap();
    pass.viewport(Viewport {
        x: 0.,
        y: 0.,
        width: 16.,
        height: 16.,
        min_depth: 0.,
        max_depth: 1.,
    })
    .unwrap();
    pass.scissor(Rect {
        x: 8,
        y: 2,
        width: 8,
        height: 4,
    })
    .unwrap();
    domain.execute(&mut pass, &bundle).unwrap();
    // Each replay adds one quarter intensity to its own test pixels.
    domain.execute(&mut pass, &bundle).unwrap();
    // This primary green draw must land in the top-right band. If the last
    // bundle scissor leaks, it is clipped to the lower band instead.
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    drop(bundle);
    encoder
        .transition_resources(&[texture_barrier(
            render_texture,
            copy_texture,
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &color,
                mip: 0,
                origin: [0, 0, 0],
                extent: [16, 16, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 16,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..4096).unwrap();
    let point = submit(&d, lane, 2, encoder.finish().unwrap());
    block(d.wait_completion(&point)).unwrap();
    // SAFETY: the awaited point covers this readback ticket.
    let data = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
    let pixel = |x: usize, y: usize| &data[y * 256 + x * 4..y * 256 + x * 4 + 4];
    assert_eq!(pixel(12, 8), &[0, 0, 0, 255], "zero-count draw executed");
    assert_eq!(pixel(4, 4), &[128, 0, 0, 255], "single draw replay count");
    assert_eq!(
        pixel(4, 12),
        &[128, 0, 0, 255],
        "padded red draw replay count"
    );
    assert_eq!(
        pixel(12, 12),
        &[0, 128, 0, 255],
        "padded green draw replay count"
    );
    assert_eq!(
        pixel(12, 4),
        &[0, 64, 0, 255],
        "primary vertex buffer or scissor was not restored"
    );
    println!("indexed={indexed}: two indirect replays and one restored primary draw");
}

fn triangle(center: f32, rgb: [f32; 3]) -> [u8; 72] {
    let points = [[center - 0.4, -0.8], [center, 0.8], [center + 0.4, -0.8]];
    let mut bytes = [0; 72];
    for (point, vertex) in points.into_iter().zip(bytes.chunks_exact_mut(24)) {
        for (field, slot) in [point[0], point[1], 0.5, rgb[0], rgb[1], rgb[2]]
            .into_iter()
            .zip(vertex.chunks_exact_mut(4))
        {
            slot.copy_from_slice(&field.to_le_bytes());
        }
    }
    bytes
}

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    // SAFETY: the plan has one command step on this device's graphics lane.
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
    // SAFETY: the work is consumed once on the lane used for recording.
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
    match outcome {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("secondary indirect submission rejected"),
    }
}
