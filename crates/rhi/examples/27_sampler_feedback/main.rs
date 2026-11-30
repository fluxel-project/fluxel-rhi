//! Headless DX12 sampler-feedback write, decode, and readback proof.

#[cfg(windows)]
#[path = "../utils/mod.rs"]
mod utils;

#[cfg(windows)]
const HLSL: &str = r#"
Texture2D<float4> paired : register(t0);
SamplerState mip_sampler : register(s1);
FeedbackTexture2D<SAMPLER_FEEDBACK_MIN_MIP> feedback : register(u2);

[numthreads(1, 1, 1)]
void main() {
    feedback.WriteSamplerFeedbackLevel(paired, mip_sampler, float2(0.0625, 0.0625), 0.0);
}
"#;

#[cfg(windows)]
fn run() -> fluxel_rhi::api::Result<()> {
    use fluxel_rhi::api::*;
    use fluxel_rhi::dx12::Dx12Instance;
    use std::sync::Arc;

    let device = utils::block_on(Dx12Instance::new()?.open_default())?;
    let Some(feedback) = device.sampler_feedback() else {
        println!("SKIP: DX12 sampler feedback is unsupported on this device");
        return Ok(());
    };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .ok_or(Error::WrongLane)?
        .id;
    let texture = device.create_texture(&TextureDesc {
        label: Some("27 sampler-feedback paired texture".into()),
        dimension: TextureDimension::D2,
        extent: [32, 32, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 3,
        samples: 1,
        usage: TextureUsage::TEXTURE_BINDING,
        view_formats: vec![],
    })?;
    let map = feedback.create_map(
        &texture,
        SamplerFeedbackDesc {
            mode: SamplerFeedbackMode::MinMip,
            mip_region: [4, 4],
        },
    )?;
    let shape = map.decode_layout();
    if shape.minimum_extent != [8, 8] || shape.mip_levels != 1 {
        return Err(Error::Backend(format!(
            "unexpected sampler-feedback decode layout: {shape:?}"
        )));
    }
    let view = device.create_view(
        &texture,
        &TextureViewDesc {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2,
            aspects: TextureAspects::COLOR,
            mips: 0..3,
            layers: 0..1,
        },
    )?;
    let sampler = device.create_sampler(&SamplerDesc {
        label: Some("27 sampler-feedback nearest sampler".into()),
        address: [AddressMode::ClampToEdge; 3],
        mag_filter: FilterMode::Nearest,
        min_filter: FilterMode::Nearest,
        mip_filter: FilterMode::Nearest,
        lod: 0.0..3.0,
        anisotropy: 1,
        compare: None,
        border: None,
    })?;
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        ty,
        visibility: vec![ShaderStage::Compute],
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let layout = device.create_bind_group_layout(&BindGroupLayoutDesc {
        label: Some("27 sampler-feedback bindings".into()),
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
                    mode: SamplerFeedbackMode::MinMip,
                    dimension: TextureViewDimension::D2,
                },
            ),
        ],
    })?;
    let group = device.create_bind_group(&BindGroupDesc {
        label: Some("27 sampler-feedback group".into()),
        layout: &layout,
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
                // SAFETY: the feedback map outlives this bind group and the
                // layout's mode and D2 dimension exactly match the map.
                resource: BindingResource::SamplerFeedback(unsafe { map.binding() }),
            },
        ],
    })?;
    let shader = utils::block_on(device.shader(ShaderDesc {
        label: Some("27 sampler-feedback HLSL".into()),
        format: ShaderFormat::Hlsl(65),
        bytes: Arc::from(HLSL.as_bytes()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: None,
        }],
        required_features: vec![SHADER_FEATURE_SAMPLER_FEEDBACK.into()],
    }))?;
    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDesc {
        label: Some("27 sampler-feedback pipeline layout".into()),
        groups: &[&layout],
        push_constants: &[],
    })?;
    let pipeline = utils::block_on(
        device
            .compute()
            .ok_or(Error::Unsupported("compute queue"))?
            .create_pipeline(ComputePipelineDesc {
                label: Some("27 sampler-feedback pipeline".into()),
                layout: pipeline_layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                required_subgroup_size: None,
                cache: None,
            }),
    )?;
    let decoded = device.create_texture(&TextureDesc {
        label: Some("27 sampler-feedback decoded min-mip".into()),
        dimension: TextureDimension::D2,
        extent: [8, 8, 1],
        array_layers: 1,
        format: TextureFormat::R8Uint,
        mip_levels: shape.mip_levels,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        view_formats: vec![],
    })?;
    let readback = device.create_buffer(&BufferDesc {
        label: Some("27 sampler-feedback decoded readback".into()),
        size: 2048,
        usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        memory: MemoryClass::Readback,
    })?;
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let shader_read = TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ,
    };
    let resolve_write = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy_read = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut encoder = device.encoder(lane)?;
    encoder.transition_resources(&[
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..3,
                layers: 0..1,
            },
            ownership: None,
            layout: Some((ImageLayout::Common, ImageLayout::ShaderReadOnly)),
            usage: StateTransition {
                from: empty,
                to: shader_read,
            },
        }),
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &decoded,
                aspects: TextureAspects::COLOR,
                mips: 0..shape.mip_levels,
                layers: 0..1,
            },
            ownership: None,
            layout: Some((ImageLayout::Common, ImageLayout::ResolveDst)),
            usage: StateTransition {
                from: empty,
                to: resolve_write,
            },
        }),
    ])?;
    feedback.clear(&mut encoder, &map)?;
    feedback.transition(
        &mut encoder,
        &map,
        SamplerFeedbackState::UnorderedAccess,
        SamplerFeedbackState::UnorderedAccess,
    )?;
    {
        let mut pass = device
            .compute()
            .ok_or(Error::Unsupported("compute queue"))?
            .begin(&mut encoder)?;
        pass.set_pipeline(&pipeline)?;
        pass.set_bind_group(0, &group, &[])?;
        pass.dispatch([1, 1, 1])?;
        pass.finish()?;
    }
    feedback.transition(
        &mut encoder,
        &map,
        SamplerFeedbackState::UnorderedAccess,
        SamplerFeedbackState::ResolveSource,
    )?;
    feedback.decode(&mut encoder, &map, &decoded)?;
    encoder.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture: &decoded,
            aspects: TextureAspects::COLOR,
            mips: 0..shape.mip_levels,
            layers: 0..1,
        },
        ownership: None,
        layout: Some((ImageLayout::ResolveDst, ImageLayout::CopySrc)),
        usage: StateTransition {
            from: resolve_write,
            to: copy_read,
        },
    })])?;
    encoder.texture_to_buffer(
        TextureRegion {
            texture: &decoded,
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
    )?;
    let ticket = encoder.readback_buffer(&readback, 0..2048)?;
    let work = encoder.finish()?;
    // SAFETY: one command recording is submitted once to its matching lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 27,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: `work` belongs to `step` and is consumed by exactly one submit.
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
        let _ = utils::block_on(device.wait_idle());
        return Err(Error::InvalidState);
    };
    let point = &receipt
        .checkpoints
        .into_iter()
        .find(|checkpoint| checkpoint.covers.lane_frontiers == vec![(lane, step)])
        .ok_or(Error::InvalidState)?
        .point;
    utils::block_on(device.wait_completion(point))?;
    // SAFETY: `point` covers the command list that created `ticket`.
    let bytes = unsafe { utils::block_on(device.read_after(ticket, point))?.bytes };
    if bytes[0] != 0 || bytes[7 * 256 + 7] != 255 {
        return Err(Error::Backend(format!(
            "sampler-feedback decode mismatch: first={}, far={}",
            bytes[0],
            bytes[7 * 256 + 7]
        )));
    }
    println!(
        "sampler feedback decoded: first={} far={} (expected 0/255)",
        bytes[0],
        bytes[7 * 256 + 7]
    );
    Ok(())
}

#[cfg(windows)]
fn main() {
    if let Err(error) = run() {
        eprintln!("27_sampler_feedback: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("27_sampler_feedback requires DX12 on Windows");
    std::process::exit(1);
}
