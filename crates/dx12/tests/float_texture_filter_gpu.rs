//! DX12 float texture support, typed binding admission and linear GPU sampling agree.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "float_texture_filter_gpu/admission.rs"]
mod admission;
#[path = "support/mod.rs"]
mod support;
use support::block;

const SHADER: &[u8] = br#"
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var<storage, read_write> result: array<vec4<f32>, 2>;

@compute @workgroup_size(1) fn load() {
    result[0] = textureLoad(image, vec2<i32>(0, 0), 0);
    result[1] = textureLoad(image, vec2<i32>(1, 0), 0);
}

@compute @workgroup_size(1) fn linear_samples() {
    result[0] = textureSampleLevel(image, linear_sampler, vec2<f32>(0.375, 0.5), 0.0);
    result[1] = textureSampleLevel(image, linear_sampler, vec2<f32>(0.625, 0.5), 0.0);
}
"#;

const LEFT: [f32; 4] = [-2.0, 4.0, -8.0, 2.0];
const RIGHT: [f32; 4] = [10.0, -4.0, 4.0, 6.0];
const BYTES: u64 = 32;

#[test]
fn float_texture_queries_match_load_and_linear_sampling() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let sampler = device
        .create_sampler(&SamplerDesc {
            label: None,
            address: [AddressMode::ClampToEdge; 3],
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mip_filter: FilterMode::Nearest,
            lod: 0.0..1.0,
            anisotropy: 1,
            compare: None,
            border: None,
        })
        .unwrap();
    let shader = block(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(SHADER),
            entries: ["load", "linear_samples"]
                .into_iter()
                .map(|name| ShaderEntryPoint {
                    name: name.into(),
                    stage: ShaderStage::Compute,
                    workgroup_size: Some([1, 1, 1]),
                })
                .collect(),
            required_features: vec![],
        }),
    )
    .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let cases = [
        (TextureFormat::R32Float, 1),
        (TextureFormat::Rg32Float, 2),
        (TextureFormat::Rgba32Float, 4),
    ];
    let tickets = cases.map(|(format, lanes)| {
        let desc = TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [2, 1, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING | TextureUsage::COPY_DST,
            view_formats: vec![],
        };
        let Support::Supported(support) = device.texture_support(&desc) else {
            panic!("{format:?}: single-sample load route unavailable")
        };
        let view = upload(&device, &mut encoder, &desc, lanes);
        let loads = record(&device, &mut encoder, &shader, &view, None).unwrap();
        let filtered = record(&device, &mut encoder, &shader, &view, Some(&sampler));
        if !support.filterable {
            assert_eq!(
                filtered.as_ref().err(),
                Some(&Error::Unsupported("DX12 sampled texture format support"))
            );
        }
        assert_eq!(support.filterable, filtered.is_ok(), "{format:?}");
        (format, lanes, loads, filtered.ok())
    });
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let read = |ticket| {
        // SAFETY: this checkpoint covers every dispatch and readback in the packet.
        let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
        std::array::from_fn::<[f32; 4], 2, _>(|texel| {
            std::array::from_fn(|channel| {
                let offset = texel * 16 + channel * 4;
                f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
            })
        })
    };
    let mut rejected_filter = false;
    for (format, lanes, loads, filtered) in tickets {
        let fill_missing = |values: [f32; 4]| {
            let mut output = [0.0, 0.0, 0.0, 1.0];
            output[..lanes].copy_from_slice(&values[..lanes]);
            output
        };
        let actual_loads = read(loads);
        assert_eq!(
            actual_loads,
            [fill_missing(LEFT), fill_missing(RIGHT)],
            "{format:?} loads"
        );
        if let Some(filtered) = filtered {
            let actual = read(filtered);
            let expected = [0.25, 0.75].map(|weight| {
                fill_missing(std::array::from_fn(|i| {
                    LEFT[i] + (RIGHT[i] - LEFT[i]) * weight
                }))
            });
            println!("{format:?}: filterable=true load={actual_loads:?} linear={actual:?}");
            assert_eq!(actual, expected, "{format:?} fractional sampling");
        } else {
            rejected_filter = true;
            println!("{format:?}: filterable=false load={actual_loads:?} linear binding rejected");
        }
    }
    if !rejected_filter {
        eprintln!("SKIP: default adapter filters all three tested 32-bit float formats");
    }
}

fn upload(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    desc: &TextureDesc,
    lanes: usize,
) -> TextureView<Dx12> {
    let texture = device.create_texture(desc).unwrap();
    let data: Vec<_> = LEFT[..lanes]
        .iter()
        .chain(&RIGHT[..lanes])
        .flat_map(|value| value.to_le_bytes())
        .collect();
    encoder
        .write_texture(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: desc.extent,
                aspect: TextureAspects::COLOR,
            },
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: data.len() as u32,
                rows_per_image: 1,
            },
            &data,
        )
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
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
                    stages: StageMask::COMPUTE,
                    accesses: AccessMask::SHADER_READ,
                },
            },
            layout: Some((ImageLayout::Common, ImageLayout::ShaderReadOnly)),
            ownership: None,
        })])
        .unwrap();
    device
        .create_view(
            &texture,
            &TextureViewDesc {
                format: desc.format,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap()
}

fn record(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    shader: &Shader<Dx12>,
    view: &TextureView<Dx12>,
    sampler: Option<&Sampler<Dx12>>,
) -> Result<ReadbackTicket<Dx12>> {
    let filtering = sampler.is_some();
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty,
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let sample = if filtering {
        TextureSampleType::Float
    } else {
        TextureSampleType::UnfilterableFloat
    };
    let mut layout_entries = vec![entry(
        0,
        BindingType::SampledTexture {
            sample,
            dimension: TextureViewDimension::D2,
            multisampled: false,
        },
    )];
    if filtering {
        layout_entries.push(entry(
            1,
            BindingType::Sampler {
                filtering: true,
                comparison: false,
            },
        ));
    }
    layout_entries.push(entry(
        2,
        BindingType::StorageBuffer {
            dynamic_offset: false,
            min_size: BYTES,
            access: StorageAccess::ReadWrite,
        },
    ));
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: layout_entries,
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: BYTES,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut entries = vec![BindGroupEntry {
        binding: 0,
        resource: BindingResource::TextureView(view),
    }];
    if let Some(sampler) = sampler {
        entries.push(BindGroupEntry {
            binding: 1,
            resource: BindingResource::Sampler(sampler),
        });
    }
    entries.push(BindGroupEntry {
        binding: 2,
        resource: BindingResource::StorageBufferView {
            buffer: &output,
            range: 0..BYTES,
            view: StorageBufferView::Raw,
        },
    });
    let group = device.create_bind_group(&BindGroupDesc {
        label: None,
        layout: &layout,
        entries: &entries,
    })?;
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let compute = device.compute().unwrap();
    let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pipeline_layout,
        compute: PipelineStage {
            module: shader.clone(),
            entry: if filtering { "linear_samples" } else { "load" }.into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    }))
    .unwrap();
    let barrier = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..BYTES,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let shader_write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    encoder
        .transition_resources(&[barrier(
            BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            shader_write,
        )])
        .unwrap();
    let mut pass = compute.begin(encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[barrier(
            shader_write,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    Ok(encoder.readback_buffer(&output, 0..BYTES).unwrap())
}

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    // SAFETY: the plan has one step on the lane that recorded the work.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 53_261,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: each command is bound once to its only recording lane.
    let result = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = result else {
        panic!("float texture work rejected")
    };
    receipt.checkpoints.into_iter().next().unwrap().point
}
