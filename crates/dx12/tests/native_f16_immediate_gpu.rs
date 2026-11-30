//! Real-device coverage for standard WGSL f16 immediate data.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const F16_IMMEDIATE: &[u8] = br#"
enable f16;

struct Nested {
  selector: u32,
  low: f16,
  high: f16,
}

struct Data {
  first: f16,
  second: f16,
  transform: mat3x3<f16>,
  nested: Nested,
  tail: f16,
}

var<immediate> data: Data;
@group(0) @binding(0) var<storage, read_write> output: array<u32, 4>;

@compute @workgroup_size(1)
fn main() {
  output[0] = pack2x16float(vec2<f32>(f32(data.first), f32(data.second)));
  output[1] = pack2x16float(vec2<f32>(f32(data.transform[data.nested.selector][2]), f32(data.nested.low)));
  output[2] = pack2x16float(vec2<f32>(f32(data.nested.high), f32(data.tail)));
  output[3] = pack2x16float(vec2<f32>(f32(data.transform[1][0]), f32(data.transform[2][1])));
}
"#;

const F32_PACKING: &[u8] = br#"
@group(0) @binding(0) var<storage, read_write> words: array<u32, 4>;
@compute @workgroup_size(1)
fn main() {
  let input = vec2f(bitcast<f32>(words[0]), bitcast<f32>(words[1]));
  words[2] = pack2x16float(input);
  let decoded = unpack2x16float(words[3]);
  words[3] = bitcast<u32>(quantizeToF16(decoded.x + input.x));
}
"#;

#[test]
fn standard_wgsl_f32_packing_does_not_require_f16_extension() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(F32_PACKING),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let stage = PipelineStage {
        module: shader,
        entry: "main".into(),
        constants: vec![],
    };
    let layout = device
        .infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[])
        .unwrap();
    let buffer = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: layout.bind_group_layout(0).unwrap(),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &buffer,
                    range: 0..16,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let compute = device.compute().unwrap();
    let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout,
        compute: stage,
        cache: None,
        required_subgroup_size: None,
    }))
    .unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let before = [
        (0.25f32 + 1.0f32 / 16384.0).to_bits(),
        (-0.5f32).to_bits(),
        u32::MAX,
        0x3c00_3a00,
    ];
    let after = [before[0], before[1], 0xb800_3400, 1.0f32.to_bits()];
    let as_bytes = |words: [u32; 4]| {
        words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let transition = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &buffer,
                range: 0..16,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let shader_access = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&buffer, 0, &as_bytes(before)).unwrap();
    encoder
        .transition_resources(&[transition(
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            shader_access,
        )])
        .unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            shader_access,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&buffer, 0, &output, 0, 16).unwrap();
    let ticket = encoder.readback_buffer(&output, 0..16).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: This submission's completion point covers the readback.
    let actual = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(actual, as_bytes(after));
    println!("WGSL f32 pack/unpack/quantize read back without the f16 extension");
}

#[test]
fn standard_wgsl_f16_immediate_packs_adjacent_halves_and_matrix_padding() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_f16 || !device.capabilities().wgsl_immediate_data {
        eprintln!("SKIP: f16 or standard WGSL immediate data unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 16,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &output,
                    range: 0..16,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let shader = shader(&device).unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&group_layout],
            push_constants: &[PushConstantRange {
                stages: vec![ShaderStage::Compute],
                range: 0..48,
            }],
        })
        .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )
    .unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let transition = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..16,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[transition(empty, write)])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();

    // The first pair shares the first DWORD. The matrix begins at byte 8;
    // every vec3<f16> column has an eight-byte stride, so its third half is
    // stored in the low half of the following DWORD. The nested pair at 36
    // shares another DWORD. Each call updates exactly one root-constant DWORD.
    pass.push_constants(0, &word(0x3c00, 0xc000)).unwrap();
    pass.push_constants(16, &word(0x3e00, 0x0000)).unwrap();
    pass.push_constants(24, &word(0x0000, 0x4100)).unwrap();
    pass.push_constants(28, &word(0x4300, 0x0000)).unwrap();
    pass.push_constants(32, &2u32.to_ne_bytes()).unwrap();
    pass.push_constants(36, &word(0xb800, 0x4600)).unwrap();
    pass.push_constants(40, &word(0x4700, 0x0000)).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(write, copy)])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 16).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..16).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the submitted completion covers the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let words: Vec<_> = bytes[..16]
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(
        words,
        vec![
            packed(0x3c00, 0xc000),
            packed(0x4300, 0xb800),
            packed(0x4600, 0x4700),
            packed(0x3e00, 0x4100),
        ]
    );
}

fn word(low: u16, high: u16) -> [u8; 4] {
    packed(low, high).to_ne_bytes()
}

fn packed(low: u16, high: u16) -> u32 {
    u32::from(low) | u32::from(high) << 16
}

fn shader(device: &Device<Dx12>) -> Result<Shader<Dx12>> {
    block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(F16_IMMEDIATE),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![
            SHADER_FEATURE_F16.into(),
            SHADER_FEATURE_IMMEDIATE_DATA.into(),
        ],
    }))
}

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 68_413,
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
        _ => panic!("f16 immediate fixture submit rejected"),
    }
}
