//! Predicate state inherited by a DX12 raster bundle.

use super::*;

/// A primary pass may change or clear its predicate between executions of the
/// same bundle.  The bundle itself contains no predicate command: D3D12 must
/// apply the primary command list's current predicate when it reaches its draw.
#[test]
fn raster_bundle_inherits_true_false_and_unbound_predicates() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(predication) = device.predication() else {
        eprintln!("SKIP: native predication unsupported");
        return;
    };
    let Some(secondary) = device.secondary() else {
        eprintln!("SKIP: native secondary commands unsupported");
        return;
    };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let source = b"@vertex fn vs_main(@location(0) position: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(position, 0.5, 1.0); } @fragment fn ps_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }";
    let shader = block(device.shader(ShaderDesc {
        label: Some("predication bundle shader".into()),
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(&source[..]),
        entries: vec![
            ShaderEntryPoint {
                name: "vs_main".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            },
            ShaderEntryPoint {
                name: "ps_main".into(),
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
        label: Some("predication bundle pipeline".into()),
        layout,
        vertex: PipelineStage {
            module: shader.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader,
            entry: "ps_main".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![VertexBufferLayout {
            stride: 8,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![VertexAttribute {
                location: 0,
                offset: 0,
                format: VertexFormat::Float32(2),
            }],
        }],
        color_targets: vec![Some(ColorTargetState {
            format: TextureFormat::R32Float,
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
            label: Some("predication bundle color".into()),
            dimension: TextureDimension::D2,
            extent: [18, 16, 1],
            array_layers: 1,
            format: TextureFormat::R32Float,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let color_view = device
        .create_view(
            &color,
            &TextureViewDesc {
                format: TextureFormat::R32Float,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let vertex = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 24,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let predicate = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::INDIRECT | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4096,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let signature = SecondaryRasterDesc {
        color_formats: vec![Some(TextureFormat::R32Float)],
        depth_stencil_format: None,
        samples: 1,
        multiview_mask: None,
    };
    let mut bundle_encoder = secondary.begin(&signature).unwrap();
    bundle_encoder.set_pipeline(&pipeline).unwrap();
    bundle_encoder.set_vertex_buffer(0, &vertex, 0..24).unwrap();
    bundle_encoder.draw(0..3, 0..1).unwrap();
    let bundle = secondary.finish(bundle_encoder).unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    let vertices = [-1.0f32, -1.0, 3.0, -1.0, -1.0, 3.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    encoder.write_buffer(&vertex, 0, &vertices).unwrap();
    // The first bundle execution is allowed, the second is suppressed.
    encoder
        .write_buffer(&predicate, 0, &[1u64, 0].map(u64::to_le_bytes).concat())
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
    encoder
        .transition_resources(&[
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &predicate,
                    range: 0..16,
                },
                ownership: None,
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
            }),
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &color,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
                ownership: None,
                usage: StateTransition {
                    from: empty,
                    to: render,
                },
                layout: Some((ImageLayout::Undefined, ImageLayout::ColorAttachment)),
            }),
        ])
        .unwrap();
    let attachments = [Some(ColorAttachment {
        view: AttachmentView::Texture(&color_view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: Some("predication bundle pass"),
            colors: &attachments,
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: 18,
                height: 16,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: Some(signature),
        })
        .unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 18.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    let stripe = |x| Rect {
        x,
        y: 0,
        width: 6,
        height: 16,
    };
    pass.scissor(stripe(0)).unwrap();
    predication
        .set_raster(
            &mut pass,
            Some(Predicate {
                buffer: &predicate,
                offset: 0,
                op: PredicateOp::SkipIfZero,
            }),
        )
        .unwrap();
    secondary.execute(&mut pass, &bundle).unwrap();
    pass.scissor(stripe(6)).unwrap();
    predication
        .set_raster(
            &mut pass,
            Some(Predicate {
                buffer: &predicate,
                offset: 8,
                op: PredicateOp::SkipIfZero,
            }),
        )
        .unwrap();
    secondary.execute(&mut pass, &bundle).unwrap();
    pass.scissor(stripe(12)).unwrap();
    predication.set_raster(&mut pass, None).unwrap();
    secondary.execute(&mut pass, &bundle).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            ownership: None,
            usage: StateTransition {
                from: render,
                to: copy,
            },
            layout: Some((ImageLayout::ColorAttachment, ImageLayout::CopySrc)),
        })])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &color,
                mip: 0,
                origin: [0, 0, 0],
                extent: [18, 16, 1],
                aspect: TextureAspects::COLOR,
            },
            &output,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 16,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..4096).unwrap();
    let point = submit(&device, lane, 84_030, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the awaited completion point covers the texture-to-buffer copy.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let sample = |x: usize| {
        f32::from_le_bytes(
            bytes[8 * 256 + x * 4..8 * 256 + x * 4 + 4]
                .try_into()
                .unwrap(),
        )
    };
    let actual = [sample(2), sample(8), sample(14)];
    println!("bundle predicate readback: {actual:?}");
    assert_eq!(actual, [1.0, 0.0, 1.0]);
}
