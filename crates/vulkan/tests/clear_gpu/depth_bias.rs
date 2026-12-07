//! Depth clear, depth testing, and dynamic depth-bias restoration.
use super::*;
#[test]
fn depth_clear_controls_depth_test() {
    check_depth_bias(false);
}

#[test]
fn secondary_depth_bias_is_applied_and_reset_on_rebind() {
    check_depth_bias(true);
}

fn check_depth_bias(use_secondary: bool) {
    let d = block_on(VulkanInstance::new().unwrap().open_default()).unwrap();
    d.vertex_format_support(VertexFormat::Float32(3)).unwrap();
    assert_eq!(
        d.vertex_format_support(VertexFormat::Float32(0)),
        Err(Error::InvalidRange)
    );
    let lane = d
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let shader = |bytes: &'static [u8], name: &str, stage| {
        block_on(d.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::SpirV,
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
        include_bytes!("../../../rhi/examples/assets/01_triangle/triangle_vs.spv"),
        "vs_main",
        ShaderStage::Vertex,
    );
    let ps = shader(
        include_bytes!("../../../rhi/examples/assets/01_triangle/triangle_ps.spv"),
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
        compare: CompareFunction::Always,
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
    };
    let pipeline_desc = RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: vs,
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
    if !use_secondary {
        let mut invalid = pipeline_desc.clone();
        invalid.vertex_buffers[0].attributes[0].format = VertexFormat::Float32(0);
        assert!(matches!(
            block_on(d.raster_pipeline(invalid)),
            Err(Error::InvalidRange)
        ));
        for (location, offset) in [
            (d.capabilities().limits.max_vertex_attributes, 0),
            (0, u64::from(u32::MAX) + 1),
        ] {
            let mut invalid = pipeline_desc.clone();
            let attribute = &mut invalid.vertex_buffers[0].attributes[0];
            attribute.location = location;
            attribute.offset = offset;
            assert_eq!(
                d.raster_pipeline_support(&invalid),
                Err(Error::InvalidRange)
            );
            assert!(matches!(
                block_on(d.raster_pipeline(invalid)),
                Err(Error::InvalidRange)
            ));
        }
        let mut invalid = pipeline_desc.clone();
        invalid.vertex.entry = "missing".into();
        let expected = d.raster_pipeline_support(&invalid).unwrap_err();
        assert!(matches!(expected, Error::Shader(_)));
        assert!(matches!(block_on(d.raster_pipeline(invalid)), Err(actual) if actual == expected));
        for (format, mask, samples) in [
            (TextureFormat::Depth32Float, 15, 1),
            (TextureFormat::Rgba8Unorm, 16, 1),
            (TextureFormat::Rgba8Unorm, 15, 3),
        ] {
            let mut invalid = pipeline_desc.clone();
            let color = invalid.color_targets[0].as_mut().unwrap();
            color.format = format;
            color.write_mask = mask;
            invalid.multisample.count = samples;
            let expected = d
                .pipeline_attachment_support(
                    &invalid.color_targets,
                    invalid.depth_stencil,
                    invalid.multisample,
                )
                .unwrap_err();
            assert!(
                matches!(block_on(d.raster_pipeline(invalid)), Err(actual) if actual == expected)
            );
        }
    }
    d.pipeline_attachment_support(
        &pipeline_desc.color_targets,
        pipeline_desc.depth_stencil,
        pipeline_desc.multisample,
    )
    .unwrap();
    d.raster_pipeline_support(&pipeline_desc).unwrap();
    let pipeline = block_on(
        d.raster_pipeline_with_dynamic_depth_bias(pipeline_desc, DynamicDepthBias::default()),
    )
    .unwrap();
    let color = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [16, 16, 1],
            array_layers: 3,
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
            array_layers: 3,
            format: TextureFormat::Depth32Float,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let views = |texture: &Texture<_>, format, aspect| {
        (0..3)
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
    let depths = views(&depth, TextureFormat::Depth32Float, TextureAspects::DEPTH);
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
            size: 12288,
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
                layers: 0..3,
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
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: &depth,
            aspects: TextureAspects::DEPTH,
            mips: 0..1,
            layers: 0..3,
        },
        usage: StateTransition {
            from: empty,
            to: TextureUses {
                stages: StageMask::FRAGMENT,
                accesses: AccessMask::DEPTH_WRITE,
            },
        },
        layout: Some((ImageLayout::Undefined, ImageLayout::DepthStencilAttachment)),
        ownership: None,
    })])
    .unwrap();
    e.clear_texture(&depth, 0..1, 0..3, TextureClearValue::Depth(1.0))
        .unwrap();
    let signature = use_secondary.then(|| SecondaryRasterDesc {
        color_formats: vec![Some(TextureFormat::Rgba8Unorm)],
        depth_stencil_format: Some(TextureFormat::Depth32Float),
        samples: 1,
        multiview_mask: None,
    });
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let area = Rect {
        x: 0,
        y: 0,
        width: 16,
        height: 16,
    };
    // The unbiased z=0.5 triangle passes LESS against depth one.
    let bias = DynamicDepthBias {
        constant: 16_777_216,
        slope_scale: 0.0,
        clamp: 0.0,
    };
    for layer in 0..3 {
        let attachments = [Some(ColorAttachment {
            view: AttachmentView::Texture(&colors[layer]),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            store: StoreOp::Store,
        })];
        let depth_attachment = DepthStencilAttachment {
            view: AttachmentView::Texture(&depths[layer]),
            depth: Some((LoadOp::Load, StoreOp::Store)),
            stencil: None,
            depth_read_only: false,
            stencil_read_only: false,
        };
        let mut pass = e
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &attachments,
                depth_stencil: Some(depth_attachment),
                render_area: area,
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: signature.clone(),
            })
            .unwrap();
        if let Some(signature) = &signature {
            let domain = d.secondary().unwrap();
            let mut secondary = domain.begin(signature).unwrap();
            assert_eq!(secondary.set_depth_bias(bias), Err(Error::InvalidState));
            secondary.viewport(viewport).unwrap();
            secondary.scissor(area).unwrap();
            secondary.set_pipeline(&pipeline).unwrap();
            if layer != 0 {
                secondary.set_depth_bias(bias).unwrap();
            }
            if layer == 2 {
                secondary.set_pipeline(&pipeline).unwrap();
            }
            secondary.set_vertex_buffer(0, &vertex, 0..72).unwrap();
            secondary.draw(0..3, 0..1).unwrap();
            domain
                .execute(&mut pass, &domain.finish(secondary).unwrap())
                .unwrap();
        } else {
            pass.viewport(viewport).unwrap();
            pass.scissor(area).unwrap();
            pass.set_pipeline(&pipeline).unwrap();
            if layer != 0 {
                pass.set_depth_bias(bias).unwrap();
            }
            if layer == 2 {
                // Rebinding the pipeline restores its initial zero bias.
                pass.set_pipeline(&pipeline).unwrap();
            }
            pass.set_vertex_buffer(0, &vertex, 0..72).unwrap();
            pass.draw(0..3, 0..1).unwrap();
        }
        pass.finish().unwrap();
    }
    e.transition_resources(&[barrier(
        render,
        copy,
        (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
    )])
    .unwrap();
    for layer in 0..3 {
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
    let ticket = e.readback_buffer(&dst, 0..12288).unwrap();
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
    assert!(
        bytes[center] > 100,
        "initial zero bias must let the triangle pass"
    );
    assert_eq!(
        &bytes[4096 + center..4096 + center + 4],
        &[0, 0, 0, 255],
        "positive dynamic depth bias must make the triangle fail"
    );
    assert!(
        bytes[8192 + center] > 100,
        "rebinding must restore the pipeline's initial zero depth bias"
    );
}
