//! Fragment-stage feedback and lifetime across recorded native work.

use super::*;

const VERTEX: &[u8] = br#"
@vertex fn main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(corners[index], 0.5, 1.0);
}
"#;

#[test]
fn sampler_feedback_fragment_writes_survive_public_handle_drop() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(domain) = device.sampler_feedback() else {
        eprintln!("SKIP: DX12 sampler feedback unsupported");
        return;
    };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    for (ordinal, mode, written) in [
        (81_201, SamplerFeedbackMode::MinMip, 0u8),
        (81_202, SamplerFeedbackMode::MipRegionUsed, 255u8),
    ] {
        let mut encoder = device.encoder(lane).unwrap();
        let ticket = record(&device, &domain, &mut encoder, mode);
        // The recording scope has released every public map, sampled texture,
        // group, sampler, shader, pipeline and attachment handle.
        let bytes = readback(&device, lane, ordinal, encoder, ticket);
        for y in 0..8 {
            for x in 0..8 {
                let expected = if x == 0 && y == 0 {
                    written
                } else {
                    255 - written
                };
                assert_eq!(bytes[y * 256 + x], expected, "{mode:?} at ({x}, {y})");
            }
        }
        println!(
            "fragment feedback {mode:?}: one written texel and 63 clear texels after public handle drop"
        );
    }
}

fn record(
    device: &Device<Dx12>,
    domain: &SamplerFeedbackDomain<'_, Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    mode: SamplerFeedbackMode,
) -> ReadbackTicket<Dx12> {
    let sampled = sampled_texture(device);
    let map = domain
        .create_map(
            &sampled,
            SamplerFeedbackDesc {
                mode,
                mip_region: [4, 4],
            },
        )
        .unwrap();
    let view_desc = |mips| TextureViewDesc {
        format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips,
        layers: 0..1,
    };
    let view = device.create_view(&sampled, &view_desc(0..3)).unwrap();
    let sampler = device
        .create_sampler(&SamplerDesc {
            label: None,
            address: [AddressMode::ClampToEdge; 3],
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mip_filter: FilterMode::Nearest,
            lod: 0.0..3.0,
            anisotropy: 1,
            compare: None,
            border: None,
        })
        .unwrap();
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Fragment],
        ty,
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let group_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                entry(
                    0,
                    BindingType::SampledTexture {
                        sample: TextureSampleType::Float,
                        dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    1,
                    BindingType::Sampler {
                        filtering: false,
                        comparison: false,
                    },
                ),
                entry(
                    2,
                    BindingType::SamplerFeedback {
                        mode,
                        dimension: TextureViewDimension::D2,
                    },
                ),
            ],
        })
        .unwrap();
    // SAFETY: the shader uses the map with this same texture's full view and
    // the tier-compatible clamp sampler in the same group.
    let paired_feedback = unsafe { map.binding() };
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::SamplerFeedback(paired_feedback),
                },
            ],
        })
        .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&group_layout],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = feedback_pipeline(device, layout, mode);
    let output = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 8, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let target = device.create_view(&output, &view_desc(0..1)).unwrap();
    encoder
        .transition_resources(&[
            first_use(
                &sampled,
                3,
                ImageLayout::Common,
                ImageLayout::ShaderReadOnly,
                StageMask::FRAGMENT,
                AccessMask::SHADER_READ,
            ),
            first_use(
                &output,
                1,
                ImageLayout::Undefined,
                ImageLayout::ColorAttachment,
                StageMask::COLOR_OUTPUT,
                AccessMask::COLOR_WRITE,
            ),
        ])
        .unwrap();
    domain.clear(encoder, &map).unwrap();
    domain
        .transition(
            encoder,
            &map,
            SamplerFeedbackState::UnorderedAccess,
            SamplerFeedbackState::UnorderedAccess,
        )
        .unwrap();
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &[Some(ColorAttachment {
                view: AttachmentView::Texture(&target),
                resolve_target: None,
                load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
                store: StoreOp::Store,
            })],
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
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    record_decode_readback(device, domain, &map, encoder)
}

fn first_use(
    texture: &Texture<Dx12>,
    mips: u32,
    old: ImageLayout,
    new: ImageLayout,
    stages: StageMask,
    accesses: AccessMask,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            mips: 0..mips,
            layers: 0..1,
            aspects: TextureAspects::COLOR,
        },
        ownership: None,
        layout: Some((old, new)),
        usage: StateTransition {
            from: TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            to: TextureUses { stages, accesses },
        },
    })
}

fn feedback_pipeline(
    device: &Device<Dx12>,
    layout: PipelineLayout<Dx12>,
    mode: SamplerFeedbackMode,
) -> RasterPipeline<Dx12> {
    let kind = match mode {
        SamplerFeedbackMode::MinMip => "SAMPLER_FEEDBACK_MIN_MIP",
        SamplerFeedbackMode::MipRegionUsed => "SAMPLER_FEEDBACK_MIP_REGION_USED",
    };
    let fragment = format!(
        "
Texture2D<float4> paired : register(t0);
SamplerState sample_state : register(s1);
FeedbackTexture2D<{kind}> feedback : register(u2);
float4 main(float4 position : SV_Position) : SV_Target {{
    if (position.x < 1.0 && position.y < 1.0) {{
        feedback.WriteSamplerFeedbackLevel(paired, sample_state, float2(0.0625, 0.0625), 0.0);
    }}
    return float4(1.0, 0.0, 0.0, 1.0);
}}
"
    );
    let stage = |format, bytes, stage, required_features: Vec<String>| PipelineStage {
        module: block(device.shader(ShaderDesc {
            label: None,
            format,
            bytes,
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage,
                workgroup_size: None,
            }],
            required_features,
        }))
        .unwrap(),
        entry: "main".into(),
        constants: vec![],
    };
    let descriptor = RasterPipelineDesc {
        label: None,
        layout,
        vertex: stage(
            ShaderFormat::Wgsl,
            Arc::from(VERTEX),
            ShaderStage::Vertex,
            vec![],
        ),
        fragment: Some(stage(
            ShaderFormat::Hlsl(65),
            Arc::from(fragment.into_bytes()),
            ShaderStage::Fragment,
            vec![SHADER_FEATURE_SAMPLER_FEEDBACK.into()],
        )),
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
    };
    device.raster_pipeline_support(&descriptor).unwrap();
    block(device.raster_pipeline(descriptor)).unwrap()
}
