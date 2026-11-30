//! Native F16 WGSL uniform ABI readback and validation on DX12.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[path = "native_f16_uniform_gpu/boundaries.rs"]
mod boundaries;

const SHADER: &[u8] = include_bytes!("assets/native_f16_uniform.wgsl");
const PARAMETER_SIZE: u64 = 64;

fn lane(device: &Device<Dx12>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id
}

fn buffer(
    device: &Device<Dx12>,
    size: u64,
    usage: BufferUsage,
    memory: MemoryClass,
) -> Buffer<Dx12> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage,
            memory,
        })
        .unwrap()
}

fn shader(device: &Device<Dx12>) -> Shader<Dx12> {
    block(device.shader(ShaderDesc {
        label: Some("native f16 uniform ABI".into()),
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SHADER),
        entries: vec![
            ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([1, 1, 1]),
            },
            ShaderEntryPoint {
                name: "array_main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([2, 1, 1]),
            },
        ],
        required_features: vec![SHADER_FEATURE_F16.into()],
    }))
    .unwrap()
}

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    work: RecordedWork<Dx12>,
    ordinal: u64,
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
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("F16 uniform submission rejected"),
    }
}

fn uses(stage: StageMask, access: AccessMask) -> BufferUses {
    BufferUses {
        stages: stage,
        accesses: access,
    }
}
fn transition<'a>(
    buffer: &'a Buffer<Dx12>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..size,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}

#[test]
fn f16_uniform_adjacent_halves_nested_matrix_and_dynamic_cbv_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_f16 {
        eprintln!("SKIP: native F16 unavailable");
        return;
    }
    let lane = lane(&device);
    let uniform = buffer(
        &device,
        512,
        BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        MemoryClass::Device,
    );
    let output = buffer(
        &device,
        24,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        MemoryClass::Device,
    );
    let readback = buffer(
        &device,
        24,
        BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        MemoryClass::Readback,
    );
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::UniformBuffer {
                        dynamic_offset: true,
                        min_size: PARAMETER_SIZE,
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
                        min_size: 24,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
            ],
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: &uniform,
                        range: 0..256,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..24,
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
    let shader = shader(&device);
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
    let mut bytes = vec![0u8; 512];
    for (offset, value) in [
        (0, 0x3e00u16),
        (2, 0xc000),
        (8, 0x3800),
        (10, 0x4200),
        (12, 0xb800),
        (16, 0x4500),
        (20, 0x3400),
        (32, 0x3555),
        (34, 0x3c00),
        (48, 0x3a00),
    ] {
        bytes[256 + offset..258 + offset].copy_from_slice(&value.to_le_bytes());
    }
    bytes[292..296].copy_from_slice(&7.25f32.to_le_bytes());
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&uniform, 0, &bytes).unwrap();
    let empty = uses(StageMask::EMPTY, AccessMask::EMPTY);
    let uniform_read = uses(StageMask::COMPUTE, AccessMask::UNIFORM_READ);
    let write = uses(StageMask::COMPUTE, AccessMask::SHADER_WRITE);
    let copy = uses(StageMask::COPY, AccessMask::COPY_READ);
    encoder
        .transition_resources(&[
            transition(&uniform, 512, empty, uniform_read),
            transition(&output, 24, empty, write),
        ])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[256]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(&output, 24, write, copy)])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 24).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..24).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap(), 0xf16_0001);
    block(device.wait_completion(&point)).unwrap();
    let actual = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let words: Vec<_> = actual
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(
        words,
        vec![
            0xc000_3e00,
            0x4200_3800,
            0x3400_b800,
            0x3c00_3555,
            7.25f32.to_bits(),
            0x0000_3a00,
        ]
    );
}

#[test]
fn f16_uniform_array_and_layout_limits_are_checked() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_f16 {
        return;
    }
    let shader = shader(&device);
    let output_layout = |min_size| {
        device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: vec![ShaderStage::Compute],
                        ty: BindingType::UniformBuffer {
                            dynamic_offset: false,
                            min_size,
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
                            min_size: 24,
                            access: StorageAccess::ReadWrite,
                        },
                        count: BindingCount::One,
                        partially_bound: false,
                        nonuniform_indexing: false,
                    },
                ],
            })
            .unwrap()
    };
    let too_short = output_layout(PARAMETER_SIZE - 1);
    let too_short_pipeline = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&too_short],
            push_constants: &[],
        })
        .unwrap();
    assert!(matches!(
        block(
            device
                .compute()
                .unwrap()
                .create_pipeline(ComputePipelineDesc {
                    label: None,
                    layout: too_short_pipeline,
                    compute: PipelineStage {
                        module: shader.clone(),
                        entry: "main".into(),
                        constants: vec![]
                    },
                    required_subgroup_size: None,
                    cache: None
                })
        ),
        Err(Error::Shader(message))
            if message == "WGSL uniform requires a minimum binding size of 64 bytes, layout declares 63"
    ));
    let too_large = br#"
enable f16;
struct Row { @align(16) @size(16) data: vec4h }
@group(0) @binding(0) var<uniform> input: array<Row, 4097>;
@group(0) @binding(1) var<storage, read_write> output: array<u32, 1>;
@compute @workgroup_size(1) fn main() {
    output[0] = bitcast<u32>(f32(input[4096].data.w));
}
"#;
    assert!(matches!(
        block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(too_large.as_slice()),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([1, 1, 1])
            }],
            required_features: vec![SHADER_FEATURE_F16.into()]
        })),
        Err(Error::Unsupported(
            "DX12 WGSL uniform exceeds the constant buffer size"
        ))
    ));
}

#[test]
fn f16_uniform_binding_array_uses_divergent_fixed_selector() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_f16
        || !device.capabilities().nonuniform_uniform_buffer_indexing
    {
        eprintln!("SKIP: native F16 or nonuniform uniform arrays unavailable");
        return;
    }
    let lane = lane(&device);
    let value = || {
        buffer(
            &device,
            256,
            BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            MemoryClass::Device,
        )
    };
    let values = [value(), value()];
    let output = buffer(
        &device,
        8,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        MemoryClass::Device,
    );
    let readback = buffer(
        &device,
        8,
        BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        MemoryClass::Readback,
    );
    let empty = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![],
        })
        .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::UniformBuffer {
                        dynamic_offset: false,
                        min_size: 4,
                    },
                    count: BindingCount::Fixed(2),
                    partially_bound: false,
                    nonuniform_indexing: true,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 8,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
            ],
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Array(
                        values
                            .iter()
                            .map(|value| {
                                Some(BindingResource::Buffer {
                                    buffer: value,
                                    range: 0..256,
                                })
                            })
                            .collect(),
                    ),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..8,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&empty, &layout],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: pipeline_layout,
                compute: PipelineStage {
                    module: shader(&device),
                    entry: "array_main".into(),
                    constants: vec![],
                },
                required_subgroup_size: None,
                cache: None,
            }),
    )
    .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&values[0], 0, &0xc000_3e00u32.to_le_bytes())
        .unwrap();
    encoder
        .write_buffer(&values[1], 0, &0x4200_3800u32.to_le_bytes())
        .unwrap();
    let blank = uses(StageMask::EMPTY, AccessMask::EMPTY);
    let uniform_read = uses(StageMask::COMPUTE, AccessMask::UNIFORM_READ);
    let write = uses(StageMask::COMPUTE, AccessMask::SHADER_WRITE);
    let copy = uses(StageMask::COPY, AccessMask::COPY_READ);
    encoder
        .transition_resources(&[
            transition(&values[0], 256, blank, uniform_read),
            transition(&values[1], 256, blank, uniform_read),
            transition(&output, 8, blank, write),
        ])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(1, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(&output, 8, write, copy)])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 8).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..8).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap(), 0xf16_0002);
    block(device.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        0xc000_3e00
    );
    assert_eq!(
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        0x4200_3800
    );
}
