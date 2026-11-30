//! Native integer image atomics with old-value and post-operation readbacks.

use super::*;
use fluxel_rhi_dx12::Dx12;

#[path = "native/gates.rs"]
mod gates;

const UINT: [&str; 8] = [
    SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_ADD,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_MIN,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_MAX,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_AND,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_OR,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_XOR,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_EXCHANGE,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_COMPARE_EXCHANGE,
];
const SINT: [&str; 8] = [
    SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_ADD,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_MIN,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_MAX,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_AND,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_OR,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_XOR,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_EXCHANGE,
    SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_COMPARE_EXCHANGE,
];
const HLSL: &str = include_str!("../assets/texture_atomics/native_matrix.hlsl");
const UINT_DXIL: &[u8] = include_bytes!("../assets/texture_atomics/native_uint.dxil");
const SINT_DXIL: &[u8] = include_bytes!("../assets/texture_atomics/native_sint.dxil");
const WIDTH: u32 = 9;
const ROW_BYTES: u64 = WIDTH as u64 * 4;
const PITCH: u64 = 256;
const TEXTURE_OFFSET: u64 = 512;
const READBACK_BYTES: u64 = TEXTURE_OFFSET + PITCH;

#[test]
fn native_uint_image_atomics_return_old_and_store_new_values() {
    run_matrix(
        false,
        TextureFormat::R32Uint,
        TextureFormat::R32Sint,
        &UINT,
        UINT_DXIL,
        [
            u32::MAX - 2,
            0xffff_fff0,
            0x8000_0001,
            0xf0f0_f0f0,
            0x0f0f_0f0f,
            0xaaaa_5555,
            1,
            7,
            9,
        ],
        [
            2,
            15,
            0x8000_0001,
            0x00f0_00f0,
            0x0fff_0fff,
            0x5555_5555,
            99,
            77,
            9,
        ],
    );
}

#[test]
fn native_sint_image_atomics_return_old_and_store_new_values() {
    run_matrix(
        true,
        TextureFormat::R32Sint,
        TextureFormat::R32Uint,
        &SINT,
        SINT_DXIL,
        [
            i32::MIN as u32,
            20,
            30,
            0xf0f0_f0f0,
            0x0f0f_0f0f,
            0xaaaa_5555,
            1,
            7,
            9,
        ],
        [
            0x8000_0005,
            (-25i32) as u32,
            30,
            0x00f0_00f0,
            0xff0f_ff0f,
            0x5555_5555,
            (-99i32) as u32,
            (-77i32) as u32,
            9,
        ],
    );
}

fn shader_sources(signed: bool, dxil: &'static [u8]) -> [(ShaderFormat, Arc<[u8]>); 2] {
    let source = if signed {
        Arc::from(format!("#define SIGNED_TEXTURE 1\n{HLSL}").into_bytes())
    } else {
        Arc::from(HLSL.as_bytes())
    };
    [
        (ShaderFormat::Hlsl(60), source),
        (ShaderFormat::Dxil, Arc::from(dxil)),
    ]
}

fn shader_desc(format: ShaderFormat, bytes: Arc<[u8]>, features: &[&str]) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes,
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([WIDTH, 1, 1]),
        }],
        required_features: features.iter().map(|&feature| feature.into()).collect(),
    }
}

fn atomic_layout(
    device: &Device<Dx12>,
    format: TextureFormat,
    dimension: TextureViewDimension,
) -> Result<BindGroupLayout<Dx12>> {
    device.create_bind_group_layout(&BindGroupLayoutDesc {
        label: None,
        entries: [
            BindingType::StorageTexture {
                format,
                dimension,
                access: StorageAccess::Atomic,
            },
            BindingType::StorageBuffer {
                dynamic_offset: false,
                min_size: ROW_BYTES,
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
}

fn run_matrix(
    signed: bool,
    format: TextureFormat,
    other_format: TextureFormat,
    features: &[&str],
    dxil: &'static [u8],
    initial: [u32; WIDTH as usize],
    expected: [u32; WIDTH as usize],
) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let layout = atomic_layout(&device, format, TextureViewDimension::D2);
    let sources = shader_sources(signed, dxil);
    if sources.iter().any(|(route, bytes)| {
        matches!(
            device.shader_route(&shader_desc(*route, bytes.clone(), features)),
            ShaderRoute::Unsupported
        )
    }) {
        eprintln!("SKIP: {format:?} full native atomic operation matrix unavailable");
        return;
    }
    let layout = layout.unwrap();
    let compute = device.compute().unwrap();
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [WIDTH, 1, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::STORAGE_BINDING | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &texture,
            &TextureViewDesc {
                format,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: ROW_BYTES,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: READBACK_BYTES,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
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
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..ROW_BYTES,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap();
    for (index, (route, bytes)) in sources.into_iter().enumerate() {
        let shader = block(device.shader(shader_desc(route, bytes, features))).unwrap();
        let pipeline_desc = |group: &BindGroupLayout<Dx12>| ComputePipelineDesc {
            label: None,
            layout: device
                .create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[group],
                    push_constants: &[],
                })
                .unwrap(),
            compute: PipelineStage {
                module: shader.clone(),
                entry: "main".into(),
                constants: vec![],
            },
            required_subgroup_size: None,
            cache: None,
        };
        for (wrong_format, dimension) in [
            (other_format, TextureViewDimension::D2),
            (format, TextureViewDimension::D2Array),
        ] {
            if let Ok(wrong) = atomic_layout(&device, wrong_format, dimension) {
                let error = block(compute.create_pipeline(pipeline_desc(&wrong))).err();
                assert_eq!(
                    error,
                    Some(Error::Unsupported(
                        "DX12 R32 atomic shader requires a matching 2D atomic UAV"
                    )),
                    "{format:?} {route:?} wrong layout {wrong_format:?} {dimension:?}"
                );
                println!("{format:?} {route:?}: rejected layout {wrong_format:?} {dimension:?}");
            }
        }
        let pipeline = block(compute.create_pipeline(pipeline_desc(&layout))).unwrap();
        let region = || TextureRegion {
            texture: &texture,
            mip: 0,
            origin: [0, 0, 0],
            extent: [WIDTH, 1, 1],
            aspect: TextureAspects::COLOR,
        };
        let mut encoder = device.encoder(lane).unwrap();
        let buffer_barrier = |from, to| {
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &output,
                    range: 0..ROW_BYTES,
                },
                usage: StateTransition { from, to },
                ownership: None,
            })
        };
        let texture_barrier = |from, to, old, new| {
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &texture,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition { from, to },
                layout: Some((old, new)),
                ownership: None,
            })
        };
        let texture_copy = TextureUses {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        };
        let texture_empty = TextureUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        };
        let texture_atomic = TextureUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
        };
        let buffer_copy = BufferUses {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        };
        let buffer_empty = BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        };
        let buffer_write = BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_WRITE,
        };
        if index != 0 {
            encoder
                .transition_resources(&[texture_barrier(
                    texture_copy,
                    texture_empty,
                    ImageLayout::CopySrc,
                    ImageLayout::Common,
                )])
                .unwrap();
        }
        let input: Vec<u8> = initial.into_iter().flat_map(u32::to_le_bytes).collect();
        encoder
            .write_texture(
                region(),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: ROW_BYTES as u32,
                    rows_per_image: 1,
                },
                &input,
            )
            .unwrap();
        let before_output = if index == 0 {
            buffer_empty
        } else {
            buffer_copy
        };
        encoder
            .transition_resources(&[
                texture_barrier(
                    texture_empty,
                    texture_atomic,
                    ImageLayout::Common,
                    ImageLayout::General,
                ),
                buffer_barrier(before_output, buffer_write),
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
            .transition_resources(&[
                texture_barrier(
                    texture_atomic,
                    texture_copy,
                    ImageLayout::General,
                    ImageLayout::CopySrc,
                ),
                buffer_barrier(buffer_write, buffer_copy),
            ])
            .unwrap();
        encoder
            .copy_buffer(&output, 0, &readback, 0, ROW_BYTES)
            .unwrap();
        encoder
            .texture_to_buffer(
                region(),
                &readback,
                TexelCopyBufferLayout {
                    offset: TEXTURE_OFFSET,
                    bytes_per_row: PITCH as u32,
                    rows_per_image: 1,
                },
            )
            .unwrap();
        let ticket = encoder
            .readback_buffer(&readback, 0..READBACK_BYTES)
            .unwrap();
        // SAFETY: the one command step uses the encoder's graphics lane.
        let plan = unsafe {
            SubmissionPlan::from_compiled(
                PlanId {
                    device: device.id(),
                    ordinal: 181_989 + index as u64,
                },
                Arc::from([StepDesc {
                    lane,
                    kind: StepKind::Commands,
                    waits: vec![],
                }]),
            )
        };
        let step = plan.step(0);
        // SAFETY: the command payload comes from the encoder for that step.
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
            panic!("{format:?} {route:?} submission rejected");
        };
        let point = receipt.checkpoints.into_iter().next().unwrap().point;
        block(device.wait_completion(&point)).unwrap();
        // SAFETY: this completion covers both copies into the readback buffer.
        let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
        let words = |offset: usize| -> [u32; WIDTH as usize] {
            std::array::from_fn(|index| {
                let start = offset + index * 4;
                u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
            })
        };
        let old = words(0);
        let new = words(TEXTURE_OFFSET as usize);
        println!("{format:?} {route:?}: old={old:08x?}, new={new:08x?}");
        assert_eq!(old, initial, "{format:?} {route:?} atomic return");
        assert_eq!(new, expected, "{format:?} {route:?} post-atomic texels");
    }
}
