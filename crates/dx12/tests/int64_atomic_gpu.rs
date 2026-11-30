//! Independent DX12 Int64 atomic execution for buffers and workgroup memory.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "int64_atomic_gpu/gates.rs"]
mod gates;
#[path = "support/mod.rs"]
mod support;
use support::block;

const BUFFER_FEATURES: [&str; 10] = [
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_ADD,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_MIN,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_MAX,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_UMIN,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_UMAX,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_AND,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_OR,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_XOR,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_EXCHANGE,
    SHADER_FEATURE_INT64_ATOMIC_BUFFER_COMPARE_EXCHANGE,
];
const WORKGROUP_FEATURES: [&str; 10] = [
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_ADD,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_MIN,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_MAX,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_UMIN,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_UMAX,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_AND,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_OR,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_XOR,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_EXCHANGE,
    SHADER_FEATURE_INT64_ATOMIC_WORKGROUP_COMPARE_EXCHANGE,
];

const LANES: usize = 11;
const VALUES_BYTES: u64 = LANES as u64 * 8;
const VIEW_OFFSET: u64 = 32;
const HLSL: &str = include_str!("assets/int64_atomics/int64_atomics.hlsl");
const INITIAL: [u64; LANES] = [
    40,
    (-4i64) as u64,
    (-7i64) as u64,
    0x8000_0000_0000_0009,
    0x8000_0000_0000_0000,
    0xf0f0_f0f0_f0f0_f0f0,
    0x0101_0101_0101_0101,
    0xff00_ff00_ff00_ff00,
    0x1111_1111_1111_1111,
    0xcafe,
    0xcafe,
];
const EXPECTED: [u64; LANES] = [
    45,
    (-9i64) as u64,
    12,
    4,
    0xf000_0000_0000_0000,
    0x00f0_00f0_00f0_00f0,
    0x1111_1111_1111_1111,
    u64::MAX,
    0xdead_beef_dead_beef,
    0xbeef,
    0xcafe,
];

fn target_offset(lane: usize, stride: usize) -> usize {
    VIEW_OFFSET as usize + lane * stride + if matches!(lane, 1 | 2) { 0 } else { 8 }
}

#[derive(Clone, Copy, Debug)]
enum Domain {
    Raw,
    Structured,
    Workgroup,
}

#[test]
fn native_int64_atomics_return_old_and_final_values() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    for (index, domain) in [Domain::Raw, Domain::Structured, Domain::Workgroup]
        .into_iter()
        .enumerate()
    {
        let (features, supported, define, dxil, target) = match domain {
            Domain::Raw => (
                BUFFER_FEATURES,
                device.capabilities().shader_int64_atomic_buffer_add,
                "#define DOMAIN_RAW 1",
                include_bytes!("assets/int64_atomics/raw.dxil").as_slice(),
                Some((StorageBufferView::Raw, 16)),
            ),
            Domain::Structured => (
                BUFFER_FEATURES,
                device.capabilities().shader_int64_atomic_buffer_add,
                "#define DOMAIN_STRUCTURED 1",
                include_bytes!("assets/int64_atomics/structured.dxil").as_slice(),
                Some((StorageBufferView::Structured { stride: 16 }, 16)),
            ),
            Domain::Workgroup => (
                WORKGROUP_FEATURES,
                device.capabilities().shader_int64_atomic_workgroup_add,
                "#define DOMAIN_GROUPSHARED 1",
                include_bytes!("assets/int64_atomics/groupshared.dxil").as_slice(),
                None,
            ),
        };
        if !supported {
            eprintln!("SKIP: {domain:?} Int64 atomics unavailable on this adapter");
            continue;
        }
        for (route, (format, source)) in [
            (
                ShaderFormat::Hlsl(66),
                Arc::from(format!("{define}\n{HLSL}").into_bytes()),
            ),
            (ShaderFormat::Dxil, Arc::from(dxil)),
        ]
        .into_iter()
        .enumerate()
        {
            let shader = ShaderDesc {
                label: None,
                format,
                bytes: source,
                entries: vec![ShaderEntryPoint {
                    name: "main".into(),
                    stage: ShaderStage::Compute,
                    workgroup_size: Some([LANES as u32, 1, 1]),
                }],
                required_features: features.into_iter().map(str::to_owned).collect(),
            };
            let (old, new) = execute(&device, shader, target, (index * 2 + route) as u64);
            println!("{domain:?} {format:?}: old={old:016x?}, new={new:016x?}");
            assert_eq!(old, INITIAL, "{domain:?} {format:?} returned values");
            assert_eq!(new, EXPECTED, "{domain:?} {format:?} final values");
        }
    }
}

fn execute(
    device: &Device<Dx12>,
    shader: ShaderDesc,
    target: Option<(StorageBufferView, usize)>,
    ordinal: u64,
) -> ([u64; LANES], [u64; LANES]) {
    const GUARD: u8 = 0x5a;
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let target_buffer = target.map(|(_, stride)| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size: 2 * VIEW_OFFSET + (LANES * stride) as u64,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                memory: MemoryClass::Device,
            })
            .unwrap()
    });
    let target_bytes = target.map_or(0, |(_, stride)| 2 * VIEW_OFFSET + (LANES * stride) as u64);
    let output_bytes = if target.is_some() {
        VALUES_BYTES
    } else {
        VALUES_BYTES * 2
    };
    let readback_bytes = output_bytes + target_bytes;
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: output_bytes,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: readback_bytes,
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut entries = Vec::new();
    let mut resources = Vec::new();
    if let (Some(target_buffer), Some((view, stride))) = (&target_buffer, target) {
        let size = (LANES * stride) as u64;
        entries.push(storage_layout_entry(0, size));
        resources.push(storage_resource(
            0,
            target_buffer,
            VIEW_OFFSET..VIEW_OFFSET + size,
            view,
        ));
    }
    entries.push(storage_layout_entry(1, output_bytes));
    resources.push(storage_resource(
        1,
        &output,
        0..output_bytes,
        StorageBufferView::Raw,
    ));
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &resources,
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(shader)).unwrap();
    let compute = device.compute().unwrap();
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

    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let read_write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut encoder = device.encoder(lane).unwrap();
    if let (Some(target_buffer), Some((_, stride))) = (&target_buffer, target) {
        let mut upload = vec![GUARD; target_bytes as usize];
        for (index, value) in INITIAL.into_iter().enumerate() {
            let start = target_offset(index, stride);
            upload[start..start + 8].copy_from_slice(&value.to_le_bytes());
        }
        encoder.write_buffer(target_buffer, 0, &upload).unwrap();
        encoder
            .transition_resources(&[barrier(target_buffer, target_bytes, empty, read_write)])
            .unwrap();
    }
    encoder
        .transition_resources(&[barrier(&output, output_bytes, empty, write)])
        .unwrap();
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[barrier(&output, output_bytes, write, copy)])
        .unwrap();
    encoder
        .copy_buffer(&output, 0, &readback, 0, output_bytes)
        .unwrap();
    if let Some(target_buffer) = &target_buffer {
        encoder
            .transition_resources(&[barrier(target_buffer, target_bytes, read_write, copy)])
            .unwrap();
        encoder
            .copy_buffer(target_buffer, 0, &readback, output_bytes, target_bytes)
            .unwrap();
    }
    let ticket = encoder
        .readback_buffer(&readback, 0..readback_bytes)
        .unwrap();
    // SAFETY: the one command step uses the encoder's graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 182_030 + ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the finished encoder is consumed exactly once on the planned lane.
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
        panic!("Int64 atomic command step rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: this accepted point covers every copy into this readback.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let word = |start| u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
    let old = std::array::from_fn(|index| word(index * 8));
    let new = if let Some((_, stride)) = target {
        let mut expected_bytes = vec![GUARD; target_bytes as usize];
        for (index, value) in EXPECTED.into_iter().enumerate() {
            let start = target_offset(index, stride);
            expected_bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            &bytes[output_bytes as usize..],
            expected_bytes,
            "target and guard bytes"
        );
        std::array::from_fn(|index| word(output_bytes as usize + target_offset(index, stride)))
    } else {
        std::array::from_fn(|index| word(VALUES_BYTES as usize + index * 8))
    };
    (old, new)
}

fn storage_layout_entry(binding: u32, min_size: u64) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty: BindingType::StorageBuffer {
            dynamic_offset: false,
            min_size,
            access: StorageAccess::ReadWrite,
        },
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    }
}

fn storage_resource(
    binding: u32,
    buffer: &Buffer<Dx12>,
    range: std::ops::Range<u64>,
    view: StorageBufferView,
) -> BindGroupEntry<'_, Dx12> {
    BindGroupEntry {
        binding,
        resource: BindingResource::StorageBufferView {
            buffer,
            range,
            view,
        },
    }
}

fn barrier(
    buffer: &Buffer<Dx12>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..size,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}
