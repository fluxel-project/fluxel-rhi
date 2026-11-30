//! Standard WGSL immediate-address-space admission and GPU readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const LEGAL: &[u8] = br#"
struct Nested { weight: f32, _padding: f32, pair: vec2<u32>, }
struct Data { transform: mat3x2<f32>, nested: Nested, tail: u32, }
var<immediate> data: Data;
@group(0) @binding(0) var<storage, read_write> output: array<u32, 4>;
@compute @workgroup_size(1) fn main() {
  output[0] = bitcast<u32>(data.transform[2][1]);
  output[1] = bitcast<u32>(data.nested.weight);
  output[2] = data.nested.pair.y;
  output[3] = data.tail;
}
"#;

#[test]
fn standard_wgsl_immediate_matrix_and_nested_struct_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().wgsl_immediate_data {
        eprintln!("SKIP: standard WGSL immediate address space unavailable");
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
    let shader = shader(&device, LEGAL).unwrap();
    let layout = pipeline_layout(&device, &group_layout, 0..44).unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: layout.clone(),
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
    let transition = |buffer, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..16,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[transition(&output, empty, write)])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    // WGSL offsets: matrix columns occupy 0, 8, and 16; nested members are
    // at 24, 32/36, and the outer tail is at 40.  Start cleared, then update
    // only the four words read below to prove partial DWORD writes.
    pass.push_constants(0, &[0; 44]).unwrap();
    pass.push_constants(20, &6.25f32.to_ne_bytes()).unwrap();
    pass.push_constants(24, &3.5f32.to_ne_bytes()).unwrap();
    pass.push_constants(36, &0x1122_3344u32.to_ne_bytes())
        .unwrap();
    pass.push_constants(40, &0x5566_7788u32.to_ne_bytes())
        .unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(&output, write, copy)])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 16).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..16).unwrap();
    let work = encoder.finish().unwrap();
    let point = submit(&device, lane, work);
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
            6.25f32.to_bits(),
            3.5f32.to_bits(),
            0x1122_3344,
            0x5566_7788,
        ]
    );
}

#[test]
fn standard_wgsl_immediate_rejects_arrays_and_missing_range() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().wgsl_immediate_data {
        return;
    }
    for source in [
        b"var<immediate> data: array<u32, 2>; @compute @workgroup_size(1) fn main() {}"
            .as_slice(),
        b"struct Bad { values: array<u32, 2>, } var<immediate> data: Bad; @compute @workgroup_size(1) fn main() {}"
            .as_slice(),
        b"struct Inner { values: array<u32, 2>, } struct Bad { inner: Inner, } var<immediate> data: Bad; @compute @workgroup_size(1) fn main() {}"
            .as_slice(),
    ] {
        assert!(matches!(shader(&device, source), Err(Error::Shader(_))));
    }
    let layout = device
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
    let shader = shader(&device, LEGAL).unwrap();
    let insufficient = pipeline_layout(&device, &layout, 0..4).unwrap();
    assert!(matches!(
        block(
            device
                .compute()
                .unwrap()
                .create_pipeline(ComputePipelineDesc {
                    label: None,
                    layout: insufficient,
                    compute: PipelineStage {
                        module: shader,
                        entry: "main".into(),
                        constants: vec![],
                    },
                    cache: None,
                    required_subgroup_size: None,
                })
        ),
        Err(Error::Shader(_))
    ));
}

fn shader(device: &Device<Dx12>, bytes: &[u8]) -> Result<Shader<Dx12>> {
    block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![SHADER_FEATURE_IMMEDIATE_DATA.into()],
    }))
}

fn pipeline_layout(
    device: &Device<Dx12>,
    group: &BindGroupLayout<Dx12>,
    range: std::ops::Range<u32>,
) -> Result<PipelineLayout<Dx12>> {
    device.create_pipeline_layout(&PipelineLayoutDesc {
        label: None,
        groups: &[group],
        push_constants: &[PushConstantRange {
            stages: vec![ShaderStage::Compute],
            range,
        }],
    })
}

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 68_412,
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
        _ => panic!("immediate fixture submit rejected"),
    }
}
