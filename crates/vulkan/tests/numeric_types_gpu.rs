//! Real-device readback for explicit Vulkan numeric shader capabilities.
#![cfg(all(windows, feature = "hardware-tests"))]

#[path = "support/mod.rs"]
mod support;

use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::{Vulkan, VulkanInstance};
use std::sync::Arc;
use support::block_on;

const NATIVE_FEATURES: [&str; 4] = [
    SHADER_FEATURE_F16,
    SHADER_FEATURE_I16,
    SHADER_FEATURE_F64,
    SHADER_FEATURE_INT64,
];

#[test]
fn native_spirv_numeric_capabilities_execute_and_read_back() {
    let Some((device, lane)) = open_numeric_device(&NATIVE_FEATURES) else {
        return;
    };
    assert!(device.capabilities().shader_f16);
    assert!(device.capabilities().shader_i16);
    assert!(device.capabilities().shader_f64);
    assert!(device.capabilities().shader_int64);

    let output = device
        .create_buffer(&BufferDesc {
            label: Some("numeric direct SPIR-V output".into()),
            size: 32,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: Some("numeric direct SPIR-V readback".into()),
            size: 32,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group_layout = storage_layout(&device, 32);
    let group = storage_group(&device, &group_layout, &output, 32);
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: Some("numeric direct SPIR-V pipeline layout".into()),
            groups: &[&group_layout],
            push_constants: &[],
        })
        .unwrap();
    let desc = ShaderDesc {
        label: Some("numeric direct SPIR-V".into()),
        format: ShaderFormat::SpirV,
        bytes: Arc::from(include_bytes!("assets/numeric_types/numeric_types.spv").as_slice()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: NATIVE_FEATURES
            .into_iter()
            .map(|feature| feature.into())
            .collect(),
    };
    for feature in NATIVE_FEATURES {
        let mut individual = desc.clone();
        individual.required_features = vec![feature.into()];
        assert!(matches!(
            device.shader_route(&individual),
            ShaderRoute::Direct(_)
        ));
        block_on(device.shader(individual)).unwrap();
    }
    let mut undeclared = desc.clone();
    undeclared.required_features.clear();
    assert!(matches!(
        device.shader_route(&undeclared),
        ShaderRoute::Direct(_)
    ));
    block_on(device.shader(undeclared)).unwrap();
    assert!(matches!(device.shader_route(&desc), ShaderRoute::Direct(_)));
    let shader = block_on(device.shader(desc)).unwrap();
    let pipeline = block_on(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: Some("numeric direct SPIR-V pipeline".into()),
                layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![
                        ("half_left".into(), SpecializationValue::F16Bits(0x4000)),
                        ("half_right".into(), SpecializationValue::F16Bits(0x4500)),
                        ("short_left".into(), SpecializationValue::I16(32767)),
                        ("short_right".into(), SpecializationValue::I16(4)),
                        ("double_left".into(), SpecializationValue::F64(16_777_217.0)),
                        (
                            "double_right".into(),
                            SpecializationValue::F64(-16_777_175.0),
                        ),
                        ("wide_left".into(), SpecializationValue::I64(40 << 32)),
                        ("wide_right".into(), SpecializationValue::I64(2 << 32)),
                    ],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )
    .unwrap();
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
                range: 0..32,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    encoder
        .transition_resources(&[transition(empty, write)])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([2, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(write, copy)])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 32).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..32).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap(), 0x4e55_4d01);
    block_on(device.wait_completion(&point)).unwrap();
    // SAFETY: `point` covers the copy into the ticket's readback buffer.
    let bytes = unsafe { block_on(device.read_after(ticket, &point)).unwrap().bytes };
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(values, [7, 3, 42, 42, 8, 4, 43, 43]);
    eprintln!("Vulkan SPIR-V F16/I16/F64/Int64 values: {values:?}");
}

#[test]
fn standard_wgsl_f16_executes_and_native_numeric_names_remain_unavailable() {
    let Some((device, lane)) = open_numeric_device(&[SHADER_FEATURE_F16]) else {
        return;
    };
    let wgsl = ShaderDesc {
        label: Some("standard WGSL f16".into()),
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(
            br#"
enable f16;
@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let value = f16(2.0) + f16(5.0) + f16(id.x);
  output[id.x] = u32(value);
}
"#
            .as_slice(),
        ),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![SHADER_FEATURE_F16.into()],
    };
    assert!(matches!(device.shader_route(&wgsl), ShaderRoute::Naga(_)));
    let mut undeclared_f16 = wgsl.clone();
    undeclared_f16.required_features.clear();
    assert!(matches!(
        block_on(device.shader(undeclared_f16)),
        Err(Error::Unsupported(_)) | Err(Error::Shader(_))
    ));

    let invalid_native_wgsl = [
        (SHADER_FEATURE_I16, "i16"),
        (SHADER_FEATURE_F64, "f64"),
        (SHADER_FEATURE_INT64, "i64"),
    ];
    for (feature, ty) in invalid_native_wgsl {
        let source =
            format!("@compute @workgroup_size(1) fn main() {{ let value: {ty} = {ty}(1); }}");
        let desc = ShaderDesc {
            label: Some(format!("invalid WGSL {feature}")),
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(source.into_bytes()),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([1, 1, 1]),
            }],
            required_features: vec![feature.into()],
        };
        assert!(matches!(
            device.shader_route(&desc),
            ShaderRoute::Unsupported
        ));
        assert!(matches!(
            block_on(device.shader(desc)),
            Err(Error::Unsupported(_)) | Err(Error::Shader(_))
        ));
    }

    let values = run_wgsl(&device, lane, wgsl.clone(), 0x4e55_4d02).unwrap();
    assert_eq!(values, [7, 8]);
    eprintln!("Vulkan standard WGSL f16 values: {values:?}");

    let storage = ShaderDesc {
        bytes: Arc::from(
            br#"
enable f16;
@group(0) @binding(0) var<storage, read_write> output: array<vec2<f16>>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let value = f16(7.0) + f16(id.x);
  output[id.x] = vec2(value, value + f16(0.5));
}
"#
            .as_slice(),
        ),
        ..wgsl
    };
    match run_wgsl(&device, lane, storage, 0x4e55_4d03) {
        Ok(values) => {
            assert_eq!(values, [0x4780_4700, 0x4840_4800]);
            eprintln!("Vulkan standard WGSL f16 storage words: {values:x?}");
        }
        Err(Error::Unsupported("Vulkan storageBuffer16BitAccess")) => {
            eprintln!("SKIP: Vulkan 16-bit storage buffer access unavailable");
        }
        Err(error) => panic!("WGSL f16 storage: {error:?}"),
    }
}

fn run_wgsl(
    device: &Device<Vulkan>,
    lane: LaneId,
    desc: ShaderDesc,
    ordinal: u64,
) -> Result<Vec<u32>> {
    let output = device
        .create_buffer(&BufferDesc {
            label: Some("standard WGSL f16 output".into()),
            size: 8,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: Some("standard WGSL f16 readback".into()),
            size: 8,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group_layout = storage_layout(device, 8);
    let group = storage_group(device, &group_layout, &output, 8);
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: Some("standard WGSL f16 pipeline layout".into()),
            groups: &[&group_layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block_on(device.shader(desc))?;
    let pipeline = block_on(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: Some("standard WGSL f16 pipeline".into()),
                layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )?;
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
                range: 0..8,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    encoder
        .transition_resources(&[transition(empty, write)])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([2, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(write, copy)])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 8).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..8).unwrap();
    let point = submit(device, lane, encoder.finish().unwrap(), ordinal);
    block_on(device.wait_completion(&point)).unwrap();
    // SAFETY: `point` covers the copy into the ticket's readback buffer.
    let bytes = unsafe { block_on(device.read_after(ticket, &point)).unwrap().bytes };
    Ok(bytes
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
        .collect())
}

fn open_numeric_device(features: &[&'static str]) -> Option<(Device<Vulkan>, LaneId)> {
    let native = VulkanInstance::new().unwrap();
    let instance = native.instance().unwrap();
    let adapter = instance
        .enumerate()
        .unwrap()
        .into_iter()
        .next()
        .expect("a graphics-capable Vulkan adapter");
    eprintln!("Vulkan numeric-types adapter: {}", adapter.name);
    let baseline = block_on(instance.open(DeviceRequest {
        adapter: adapter.id,
        required_features: vec![],
    }))
    .unwrap();
    let support = baseline.capabilities().require_named_features(features);
    drop(baseline);
    let requested = block_on(instance.open(DeviceRequest {
        adapter: adapter.id,
        required_features: features.to_vec(),
    }));
    if let Err(Error::Unsupported(feature)) = support {
        assert!(matches!(requested, Err(Error::Unsupported(name)) if name == feature));
        eprintln!("SKIP: Vulkan numeric capability {feature} unavailable");
        return None;
    }
    let device = requested.unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    Some((device, lane))
}

fn storage_layout(device: &Device<Vulkan>, size: u64) -> BindGroupLayout<Vulkan> {
    device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: size,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap()
}

fn storage_group(
    device: &Device<Vulkan>,
    layout: &BindGroupLayout<Vulkan>,
    buffer: &Buffer<Vulkan>,
    size: u64,
) -> BindGroup<Vulkan> {
    device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer,
                    range: 0..size,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap()
}

fn submit(
    device: &Device<Vulkan>,
    lane: LaneId,
    work: RecordedWork<Vulkan>,
    ordinal: u64,
) -> CompletionPoint<Vulkan> {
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
        SubmitOutcome::Rejected { error, .. } => {
            panic!("numeric shader submission rejected: {error:?}")
        }
        SubmitOutcome::PartiallyAccepted { error, .. } => {
            panic!("numeric shader submission partially accepted: {error:?}")
        }
        SubmitOutcome::Indeterminate { error, .. } => {
            panic!("numeric shader submission indeterminate: {error:?}")
        }
    }
}
