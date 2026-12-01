//! Occlusion query values consumed directly by native predication.

use super::*;

#[test]
fn occlusion_resolve_drives_true_and_false_predicates() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(lane) = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .map(|lane| lane.id)
    else {
        eprintln!("SKIP: no DX12 graphics lane");
        return;
    };
    let Some(predication) = device.predication() else {
        eprintln!("SKIP: native predication unsupported");
        return;
    };
    let Some(queries) = device.queries(QueryKind::Occlusion) else {
        eprintln!("SKIP: native occlusion queries unsupported");
        return;
    };

    let query_set = queries
        .create(&QueryDesc {
            kind: QueryKind::Occlusion,
            count: 2,
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(
            &br#"
                @vertex
                fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
                    let positions = array<vec2<f32>, 3>(
                        vec2<f32>(-1.0, -1.0),
                        vec2<f32>(3.0, -1.0),
                        vec2<f32>(-1.0, 3.0),
                    );
                    return vec4<f32>(positions[index], 0.0, 1.0);
                }

                @fragment
                fn fs_main() -> @location(0) vec4<f32> {
                    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
                }
            "#[..],
        ),
        entries: vec![
            ShaderEntryPoint {
                name: "vs_main".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            },
            ShaderEntryPoint {
                name: "fs_main".into(),
                stage: ShaderStage::Fragment,
                workgroup_size: None,
            },
        ],
        required_features: vec![],
    }))
    .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: shader.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader,
            entry: "fs_main".into(),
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
    let color = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let color_view = device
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
    let resolved = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::QUERY_RESOLVE | BufferUsage::INDIRECT,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let source = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let uses = |stages, accesses| BufferUses { stages, accesses };
    let empty = uses(StageMask::EMPTY, AccessMask::EMPTY);
    let copy_read = uses(StageMask::COPY, AccessMask::COPY_READ);
    let copy_write = uses(StageMask::COPY, AccessMask::COPY_WRITE);
    let predicate_read = uses(StageMask::INDIRECT, AccessMask::INDIRECT_READ);
    let transition = |encoder: &mut CommandEncoder<_>, buffer: &Buffer<_>, from, to| {
        encoder
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer,
                    range: 0..16,
                },
                usage: StateTransition { from, to },
                ownership: None,
            })])
            .unwrap();
    };

    let mut encoder = device.encoder(lane).unwrap();
    queries.reset(&mut encoder, &query_set, 0..2).unwrap();
    encoder
        .write_buffer(
            &source,
            0,
            &[0x1122_3344_5566_7788u64, 0x99aa_bbcc_ddee_ff00]
                .map(u64::to_le_bytes)
                .concat(),
        )
        .unwrap();
    encoder.write_buffer(&output, 0, &[0; 16]).unwrap();
    transition(&mut encoder, &source, empty, copy_read);
    transition(&mut encoder, &output, empty, copy_write);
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
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&color_view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Discard,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: Some(&query_set),
            secondary_inheritance: None,
        })
        .unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 4.0,
        height: 4.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(Rect {
        x: 0,
        y: 0,
        width: 4,
        height: 4,
    })
    .unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    queries.begin_occlusion(&mut pass, &query_set, 0).unwrap();
    pass.draw(0..3, 0..1).unwrap();
    queries.end_occlusion(&mut pass).unwrap();
    queries.begin_occlusion(&mut pass, &query_set, 1).unwrap();
    pass.draw(0..0, 0..1).unwrap();
    queries.end_occlusion(&mut pass).unwrap();
    pass.finish().unwrap();

    queries
        .resolve(&mut encoder, &query_set, 0..2, &resolved, 0)
        .unwrap();
    // DX12 records the resolve's COPY_DEST transitions internally and returns
    // the query destination to COMMON before the caller's next use.
    transition(&mut encoder, &resolved, empty, predicate_read);
    predication
        .set(
            &mut encoder,
            Some(Predicate {
                buffer: &resolved,
                offset: 0,
                op: PredicateOp::SkipIfZero,
            }),
        )
        .unwrap();
    encoder.copy_buffer(&source, 0, &output, 0, 8).unwrap();
    predication
        .set(
            &mut encoder,
            Some(Predicate {
                buffer: &resolved,
                offset: 8,
                op: PredicateOp::SkipIfZero,
            }),
        )
        .unwrap();
    encoder.copy_buffer(&source, 8, &output, 8, 8).unwrap();
    predication.set(&mut encoder, None).unwrap();
    transition(&mut encoder, &output, copy_write, copy_read);
    let ticket = encoder.readback_buffer(&output, 0..16).unwrap();
    let point = submit(&device, lane, 84_030, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the awaited completion point covers the output readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let output =
        [0, 8].map(|offset| u64::from_ne_bytes(bytes[offset..offset + 8].try_into().unwrap()));
    assert_eq!(output, [0x1122_3344_5566_7788, 0]);
    println!("occlusion resolved predicate outputs: {output:?}");
}
