//! DX12 opaque sampler-feedback clear, write, decode, and readback coverage.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "sampler_feedback_gpu/admission.rs"]
mod admission;
#[path = "sampler_feedback_gpu/array.rs"]
mod array;
#[path = "sampler_feedback_gpu/raster.rs"]
mod raster;
#[path = "support/mod.rs"]
mod support;
use support::block;

const DECODE_ROW_BYTES: u32 = 256;
const DECODE_LAYER_BYTES: u64 = 8 * DECODE_ROW_BYTES as u64;

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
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
        _ => panic!("sampler-feedback submission failed"),
    }
}

fn sampled_texture(device: &Device<Dx12>) -> Texture<Dx12> {
    device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [32, 32, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 3,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .unwrap()
}

fn decode_readback(
    device: &Device<Dx12>,
    domain: &SamplerFeedbackDomain<'_, Dx12>,
    lane: LaneId,
    map: &SamplerFeedbackMap<Dx12>,
    mut encoder: CommandEncoder<Dx12>,
    ordinal: u64,
) -> Vec<u8> {
    let ticket = record_decode_readback(device, domain, map, &mut encoder);
    readback(device, lane, ordinal, encoder, ticket)
}

fn record_decode_readback(
    device: &Device<Dx12>,
    domain: &SamplerFeedbackDomain<'_, Dx12>,
    map: &SamplerFeedbackMap<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
) -> ReadbackTicket<Dx12> {
    let shape = map.decode_layout();
    assert_eq!(shape.minimum_extent, [8, 8]);
    let size = DECODE_LAYER_BYTES * u64::from(shape.array_layers);
    let decoded = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 8, 1],
            array_layers: shape.array_layers,
            format: TextureFormat::R8Uint,
            mip_levels: shape.mip_levels,
            samples: 1,
            usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    let dst = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            memory: MemoryClass::Readback,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        })
        .unwrap();
    let write = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let read = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let barrier = |from, to, layout| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &decoded,
                mips: 0..shape.mip_levels,
                layers: 0..shape.array_layers,
                aspects: TextureAspects::COLOR,
            },
            ownership: None,
            layout: Some(layout),
            usage: StateTransition { from, to },
        })
    };
    domain
        .transition(
            encoder,
            map,
            SamplerFeedbackState::UnorderedAccess,
            SamplerFeedbackState::ResolveSource,
        )
        .unwrap();
    encoder
        .transition_resources(&[barrier(
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            write,
            (ImageLayout::Common, ImageLayout::ResolveDst),
        )])
        .unwrap();
    domain.decode(encoder, map, &decoded).unwrap();
    encoder
        .transition_resources(&[barrier(
            write,
            read,
            (ImageLayout::ResolveDst, ImageLayout::CopySrc),
        )])
        .unwrap();
    for layer in 0..shape.array_layers {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture: &decoded,
                    mip: 0,
                    origin: [0, 0, layer],
                    extent: [8, 8, 1],
                    aspect: TextureAspects::COLOR,
                },
                &dst,
                TexelCopyBufferLayout {
                    offset: u64::from(layer) * DECODE_LAYER_BYTES,
                    bytes_per_row: DECODE_ROW_BYTES,
                    rows_per_image: 8,
                },
            )
            .unwrap();
    }
    encoder.readback_buffer(&dst, 0..size).unwrap()
}

fn readback(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    encoder: CommandEncoder<Dx12>,
    ticket: ReadbackTicket<Dx12>,
) -> Vec<u8> {
    let point = submit(device, lane, ordinal, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the waited point covers the single recording's copy and readback.
    unsafe { block(device.read_after(ticket, &point)) }
        .unwrap()
        .bytes
}

#[test]
fn sampler_feedback_clear_decode_uses_mode_specific_values() {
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
    let sampled = sampled_texture(&device);
    assert!(matches!(
        domain.create_map(
            &sampled,
            SamplerFeedbackDesc {
                mode: SamplerFeedbackMode::MinMip,
                mip_region: [2, 4]
            }
        ),
        Err(Error::InvalidRange)
    ));
    for (ordinal, mode, expected) in [
        (81_001, SamplerFeedbackMode::MinMip, 255u8),
        (81_002, SamplerFeedbackMode::MipRegionUsed, 0u8),
    ] {
        let map = domain
            .create_map(
                &sampled,
                SamplerFeedbackDesc {
                    mode,
                    mip_region: [4, 4],
                },
            )
            .unwrap();
        assert_eq!(map.decode_layout().minimum_extent, [8, 8]);
        let mut encoder = device.encoder(lane).unwrap();
        domain.clear(&mut encoder, &map).unwrap();
        let bytes = decode_readback(&device, &domain, lane, &map, encoder, ordinal);
        assert!(
            (0..8).all(|row| bytes[row * 256..row * 256 + 8] == [expected; 8]),
            "mode={mode:?}, first row={:?}",
            &bytes[..8]
        );
    }
}

#[test]
fn sampler_feedback_hlsl_write_decodes_min_mip_and_mip_region() {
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
    for (ordinal, mode, expected) in [
        (81_101, SamplerFeedbackMode::MinMip, 0u8),
        (81_102, SamplerFeedbackMode::MipRegionUsed, 255u8),
    ] {
        let sampled = sampled_texture(&device);
        let map = domain
            .create_map(
                &sampled,
                SamplerFeedbackDesc {
                    mode,
                    mip_region: [4, 4],
                },
            )
            .unwrap();
        let view = device
            .create_view(
                &sampled,
                &TextureViewDesc {
                    format: TextureFormat::Rgba8Unorm,
                    dimension: TextureViewDimension::D2,
                    aspects: TextureAspects::COLOR,
                    mips: 0..3,
                    layers: 0..1,
                },
            )
            .unwrap();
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
            ty,
            visibility: vec![ShaderStage::Compute],
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        };
        let entries = |dimension| {
            vec![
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
                entry(2, BindingType::SamplerFeedback { mode, dimension }),
            ]
        };
        let layout = device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries: entries(TextureViewDimension::D2),
            })
            .unwrap();
        let group = device
            .create_bind_group(&BindGroupDesc {
                label: None,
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
                        resource: BindingResource::SamplerFeedback(unsafe { map.binding() }),
                    },
                ],
            })
            .unwrap();
        let template = if mode == SamplerFeedbackMode::MinMip {
            "SAMPLER_FEEDBACK_MIN_MIP"
        } else {
            "SAMPLER_FEEDBACK_MIP_REGION_USED"
        };
        let source = format!(
            "Texture2D<float4> paired:register(t0); SamplerState samp:register(s1); FeedbackTexture2D<{template}> feedback:register(u2); [numthreads(1,1,1)] void main() {{ feedback.WriteSamplerFeedbackLevel(paired,samp,float2(0.0625,0.0625),0.0); }}"
        );
        let shader = block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Hlsl(65),
            bytes: Arc::from(source.into_bytes()),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: None,
            }],
            required_features: vec![SHADER_FEATURE_SAMPLER_FEEDBACK.into()],
        }))
        .unwrap();
        let compute = device.compute().unwrap();
        let pipeline_layout = device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[&layout],
                push_constants: &[],
            })
            .unwrap();
        let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
            label: None,
            layout: pipeline_layout,
            compute: PipelineStage {
                module: shader,
                entry: "main".into(),
                constants: vec![],
            },
            required_subgroup_size: None,
            cache: None,
        }))
        .unwrap();
        let mut encoder = device.encoder(lane).unwrap();
        encoder
            .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &sampled,
                    mips: 0..3,
                    layers: 0..1,
                    aspects: TextureAspects::COLOR,
                },
                ownership: None,
                layout: Some((ImageLayout::Common, ImageLayout::ShaderReadOnly)),
                usage: StateTransition {
                    from: TextureUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: TextureUses {
                        stages: StageMask::COMPUTE,
                        accesses: AccessMask::SHADER_READ,
                    },
                },
            })])
            .unwrap();
        domain.clear(&mut encoder, &map).unwrap();
        domain
            .transition(
                &mut encoder,
                &map,
                SamplerFeedbackState::UnorderedAccess,
                SamplerFeedbackState::UnorderedAccess,
            )
            .unwrap();
        {
            let mut pass = compute.begin(&mut encoder).unwrap();
            pass.set_pipeline(&pipeline).unwrap();
            pass.set_bind_group(0, &group, &[]).unwrap();
            pass.dispatch([1, 1, 1]).unwrap();
            pass.finish().unwrap();
        }
        let bytes = decode_readback(&device, &domain, lane, &map, encoder, ordinal);
        assert_eq!(
            bytes[0],
            expected,
            "mode={mode:?}, first row={:?}",
            &bytes[..8]
        );
        assert_eq!(bytes[7 * 256 + 7], 255 - expected, "mode={mode:?}");
    }
}
