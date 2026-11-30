//! Default and explicit descriptor roles for RGBA8/BGRA8 UNORM–sRGB pairs.

use super::*;

const STORAGE: TextureUsage = TextureUsage::STORAGE_BINDING;
const SAMPLED: TextureUsage = TextureUsage::TEXTURE_BINDING;
const MARKERS: [[u8; 4]; 2] = [[48, 128, 192, 71], [224, 96, 32, 173]];
const SAMPLE: &[u8] = br#"
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> values: array<vec4<f32>, 2>;
@compute @workgroup_size(1) fn main() {
    values[0] = textureLoad(image, vec2<i32>(0), 0);
    values[1] = textureLoad(image, vec2<i32>(0), 1);
}
"#;

#[test]
fn linear_and_srgb_views_follow_sampled_and_storage_roles() {
    use TextureFormat::*;
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    for (linear, srgb, dxgi, bgra) in [
        (
            Rgba8Unorm,
            Rgba8UnormSrgb,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            false,
        ),
        (Bgra8Unorm, Bgra8UnormSrgb, DXGI_FORMAT_B8G8R8A8_UNORM, true),
    ] {
        let (load, store) = typed_access(&native, dxgi);
        for (base, alternate) in [(linear, srgb), (srgb, linear)] {
            let linear_desc = view_desc(linear, TextureViewDimension::D2, 0..1);
            let srgb_desc = view_desc(srgb, TextureViewDimension::D2, 0..1);
            for usage in [STORAGE, STORAGE | SAMPLED] {
                let desc = TextureDesc {
                    usage,
                    view_formats: vec![alternate],
                    ..texture_desc(base, 1)
                };
                let created = device.create_texture(&desc);
                let support = match device.texture_support(&desc) {
                    Support::Supported(support) => support,
                    Support::Unsupported(reason) => {
                        assert_eq!(created.err(), Some(Error::Unsupported(reason)));
                        assert!(!load && !store, "{base:?} {usage:?}: {reason}");
                        eprintln!("SKIP: {base:?} {usage:?}: {reason}");
                        continue;
                    }
                };
                let texture = created.unwrap();
                let sampled = usage.contains(SAMPLED);
                let expected = if sampled {
                    vec![base, alternate]
                } else {
                    vec![linear]
                };
                assert_eq!(support.compatible_view_formats, expected);
                for view in [&linear_desc, &srgb_desc] {
                    let default = device.create_view(&texture, view);
                    assert_eq!(
                        default.is_ok(),
                        expected.contains(&view.format),
                        "{base:?} {view:?} {usage:?}"
                    );
                    assert_eq!(
                        device.texture_view_support(&texture, view),
                        default.as_ref().map(|_| ()).map_err(Clone::clone)
                    );
                    check_view(&device, &texture, view, STORAGE, view.format == linear);
                    check_view(&device, &texture, view, SAMPLED, sampled);
                    check_view(
                        &device,
                        &texture,
                        view,
                        STORAGE | SAMPLED,
                        sampled && view.format == linear,
                    );
                    if view.format == linear && store {
                        let layout = check_layout(
                            &device,
                            linear,
                            TextureViewDimension::D2,
                            StorageAccess::Write,
                            &[ShaderStage::Compute],
                        )
                        .unwrap();
                        device
                            .create_bind_group(&BindGroupDesc {
                                label: None,
                                layout: &layout,
                                entries: &[BindGroupEntry {
                                    binding: 0,
                                    resource: BindingResource::TextureView(
                                        default.as_ref().unwrap(),
                                    ),
                                }],
                            })
                            .unwrap();
                    }
                }
                println!(
                    "{base:?} {usage:?}: default view formats {:?}",
                    support.compatible_view_formats
                );
            }

            // An sRGB allocation needs a declared linear UAV format.
            let single = TextureDesc {
                usage: STORAGE,
                ..texture_desc(srgb, 1)
            };
            let Support::Unsupported(reason) = device.texture_support(&single) else {
                panic!("{srgb:?} storage allocation admitted without a linear view");
            };
            assert_eq!(
                device.create_texture(&single).err(),
                Some(Error::Unsupported(reason))
            );

            if load || store {
                let texture = device
                    .create_texture(&TextureDesc {
                        usage: STORAGE | SAMPLED | TextureUsage::COPY_DST,
                        mip_levels: 3,
                        view_formats: vec![alternate],
                        ..texture_desc(base, 1)
                    })
                    .unwrap();
                let span = TextureViewDesc {
                    mips: 1..3,
                    ..srgb_desc
                };
                check_view(&device, &texture, &span, SAMPLED, true);
                check_view(&device, &texture, &span, STORAGE, false);
                let linear_span = TextureViewDesc {
                    format: linear,
                    ..span.clone()
                };
                check_view(&device, &texture, &linear_span, SAMPLED, true);
                check_view(&device, &texture, &linear_span, STORAGE, false);
                for mip in 1..3 {
                    let linear_mip = TextureViewDesc {
                        mips: mip..mip + 1,
                        ..linear_span.clone()
                    };
                    check_view(&device, &texture, &linear_mip, STORAGE, true);
                }
                assert!(device.texture_view_support(&texture, &linear_span).is_err());
                assert!(device.create_view(&texture, &linear_span).is_err());
                let default = device.create_view(&texture, &span).unwrap();
                assert_eq!(device.texture_view_support(&texture, &span), Ok(()));
                sample_mips(&device, &texture, &default, base, bgra);
            }
        }
    }
}

fn sample_mips(
    device: &Device<Dx12>,
    texture: &Texture<Dx12>,
    view: &TextureView<Dx12>,
    base: TextureFormat,
    bgra: bool,
) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 32,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 32,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: [
                BindingType::SampledTexture {
                    sample: TextureSampleType::UnfilterableFloat,
                    dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 32,
                    access: StorageAccess::ReadWrite,
                },
            ]
            .into_iter()
            .enumerate()
            .map(|(binding, ty)| BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: vec![ShaderStage::Compute],
                ty,
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            })
            .collect(),
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..32,
                        view: StorageBufferView::Raw,
                    },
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
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SAMPLE),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let compute = device.compute().unwrap();
    let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pipeline_layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    }))
    .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    for (index, marker) in MARKERS.into_iter().enumerate() {
        let mut physical = marker;
        if bgra {
            physical.swap(0, 2);
        }
        let mip = 1 + index as u32;
        let side = 4 >> mip;
        encoder
            .write_texture(
                TextureRegion {
                    texture,
                    mip,
                    origin: [0, 0, 0],
                    extent: [side, side, 1],
                    aspect: TextureAspects::COLOR,
                },
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: side * 4,
                    rows_per_image: side,
                },
                &physical.repeat((side * side) as usize),
            )
            .unwrap();
    }
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let output_barrier = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..32,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture,
                    aspects: TextureAspects::COLOR,
                    mips: 1..3,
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
            }),
            output_barrier(
                BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                write,
            ),
        ])
        .unwrap();
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[output_barrier(
            write,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 32).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..32).unwrap();
    // SAFETY: the plan contains one command step for the encoder's lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_974
                    + u64::from(bgra) * 2
                    + u64::from(matches!(
                        base,
                        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
                    )),
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the finished encoder belongs to the planned step.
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
        panic!("{base:?} sRGB mip sampling submission rejected");
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion point covers the ticket's copy.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let actual = bytes
        .chunks_exact(4)
        .map(|value| f32::from_ne_bytes(value.try_into().unwrap()))
        .collect::<Vec<_>>();
    let expected = MARKERS.map(|marker| {
        let [r, g, b, a] = marker.map(|value| value as f32 / 255.0);
        let decode = |value: f32| ((value + 0.055) / 1.055).powf(2.4);
        [decode(r), decode(g), decode(b), a]
    });
    println!("{base:?} SRV mips 1..3 expected {expected:?}, read back {actual:?}");
    assert_eq!(actual.len(), 8);
    for (actual, expected) in actual.into_iter().zip(expected.into_iter().flatten()) {
        assert!(
            (actual - expected).abs() < 0.003,
            "{base:?}: {actual} vs {expected}"
        );
    }
}
