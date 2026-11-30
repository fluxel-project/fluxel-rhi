//! Hardware readback for a sampled depth cube's six native faces.

use super::*;
use std::sync::Arc;

const DEPTH_CUBE_SAMPLE_HLSL: &str = r#"
TextureCube<float> image : register(t0);
RWByteAddressBuffer result : register(u1);
SamplerState sampler0 : register(s2);

[numthreads(1, 1, 1)] void main() {
    const float3 directions[6] = {
        float3( 1, 0, 0), float3(-1, 0, 0),
        float3( 0, 1, 0), float3( 0,-1, 0),
        float3( 0, 0, 1), float3( 0, 0,-1),
    };
    for (uint face = 0; face < 6; ++face) {
        result.Store(face * 4, asuint(image.SampleLevel(sampler0, directions[face], 0)));
    }
}
"#;

const DEPTH_CUBE_ARRAY_SAMPLE_HLSL: &str = r#"
TextureCubeArray<float> image : register(t0);
RWByteAddressBuffer result : register(u1);
SamplerState sampler0 : register(s2);

[numthreads(1, 1, 1)] void main() {
    const float3 directions[6] = {
        float3( 1, 0, 0), float3(-1, 0, 0),
        float3( 0, 1, 0), float3( 0,-1, 0),
        float3( 0, 0, 1), float3( 0, 0,-1),
    };
    for (uint cube = 0; cube < 2; ++cube) {
        for (uint face = 0; face < 6; ++face) {
            float depth = image.SampleLevel(sampler0, float4(directions[face], float(cube)), 0);
            result.Store((cube * 6 + face) * 4, asuint(depth));
        }
    }
}
"#;

#[test]
fn depth32_float_cube_sample_readback_keeps_native_face_order() {
    check_cube(
        TextureViewDimension::Cube,
        0,
        &[0.125, 0.25, 0.375, 0.5, 0.625, 0.75],
        DEPTH_CUBE_SAMPLE_HLSL,
        99_654,
    );
}

#[test]
fn depth32_float_cube_array_samples_both_cubes_from_nonzero_face() {
    check_cube(
        TextureViewDimension::CubeArray,
        1,
        &[
            0.0625, 0.125, 0.1875, 0.25, 0.3125, 0.375, 0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875,
        ],
        DEPTH_CUBE_ARRAY_SAMPLE_HLSL,
        99_655,
    );
}

fn check_cube(
    dimension: TextureViewDimension,
    first_face: u32,
    depth_values: &[f32],
    source: &str,
    ordinal: u64,
) {
    let face_end = first_face + depth_values.len() as u32;
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 8, 1],
            array_layers: face_end,
            format: TextureFormat::Depth32Float,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .unwrap();
    let cube_desc = TextureViewDesc {
        format: TextureFormat::Depth32Float,
        dimension,
        aspects: TextureAspects::DEPTH,
        mips: 0..1,
        layers: first_face..face_end,
    };
    assert_eq!(
        device.texture_view_usage_support(&texture, &cube_desc, TextureUsage::TEXTURE_BINDING),
        Ok(())
    );
    let cube = device
        .create_texture_view_with_usage(&texture, &cube_desc, TextureUsage::TEXTURE_BINDING)
        .unwrap();
    let output_size = std::mem::size_of_val(depth_values) as u64;
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: output_size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: output_size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::SampledTexture {
                        sample: TextureSampleType::Depth,
                        dimension,
                        multisampled: false,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: output_size,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::Sampler {
                        filtering: false,
                        comparison: false,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
            ],
        })
        .unwrap();
    let sampler = device
        .create_sampler(&SamplerDesc {
            label: None,
            address: [AddressMode::ClampToEdge; 3],
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mip_filter: FilterMode::Nearest,
            lod: 0.0..1.0,
            anisotropy: 1,
            compare: None,
            border: None,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&cube),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..output_size,
                        view: StorageBufferView::Raw,
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(60),
        bytes: Arc::from(source.as_bytes()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: pipeline_layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                required_subgroup_size: None,
                cache: None,
            }),
    )
    .unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::DEPTH,
                mips: 0..1,
                layers: 0..face_end,
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: TextureUses {
                    stages: StageMask::FRAGMENT,
                    accesses: AccessMask::DEPTH_WRITE,
                },
            },
            layout: Some((ImageLayout::Undefined, ImageLayout::DepthStencilAttachment)),
            ownership: None,
        })])
        .unwrap();
    for face in 0..face_end {
        // The prefix texel provides a distinct value if the native view
        // ignores First2DArrayFace and incorrectly starts at layer zero.
        let depth = face
            .checked_sub(first_face)
            .map_or(1.0, |index| depth_values[index as usize]);
        encoder
            .clear_texture(
                &texture,
                0..1,
                face..face + 1,
                TextureClearValue::Depth(depth),
            )
            .unwrap();
    }
    encoder
        .transition_resources(&[
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &texture,
                    aspects: TextureAspects::DEPTH,
                    mips: 0..1,
                    layers: 0..face_end,
                },
                usage: StateTransition {
                    from: TextureUses {
                        stages: StageMask::FRAGMENT,
                        accesses: AccessMask::DEPTH_WRITE,
                    },
                    to: TextureUses {
                        stages: StageMask::COMPUTE,
                        accesses: AccessMask::SHADER_READ,
                    },
                },
                layout: Some((
                    ImageLayout::DepthStencilAttachment,
                    ImageLayout::ShaderReadOnly,
                )),
                ownership: None,
            }),
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &output,
                    range: 0..output_size,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: BufferUses {
                        stages: StageMask::COMPUTE,
                        accesses: AccessMask::SHADER_WRITE,
                    },
                },
                ownership: None,
            }),
        ])
        .unwrap();
    {
        let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..output_size,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::COMPUTE,
                    accesses: AccessMask::SHADER_WRITE,
                },
                to: BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    encoder
        .copy_buffer(&output, 0, &readback, 0, output_size)
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..output_size).unwrap();
    // SAFETY: the plan contains the encoder's single direct-lane command step.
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
    // SAFETY: the command payload belongs to the matching submission step.
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("depth cube sampling submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion point covers this readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let samples = bytes
        .chunks_exact(std::mem::size_of::<f32>())
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    println!(
        "Depth32Float {dimension:?} first face {first_face}, expected {depth_values:?}, read back {samples:?}"
    );
    assert_eq!(samples, depth_values);
}
