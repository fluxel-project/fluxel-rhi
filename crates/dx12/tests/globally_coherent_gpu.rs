//! Same-dispatch DX12 workgroup publication using a globallycoherent UAV.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const GROUPS: u32 = 64;
const HEADER_BYTES: u64 = 8;
const PAYLOAD_BYTES: u64 = GROUPS as u64 * 4;
const PUBLISHED_BYTES: u64 = HEADER_BYTES + PAYLOAD_BYTES;
const RESULT_BYTES: u64 = PUBLISHED_BYTES + 8;
const READBACK_BYTES: u64 = PUBLISHED_BYTES + RESULT_BYTES;

#[test]
fn globally_coherent_uav_publishes_every_workgroup_before_the_last_ticket_reads() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(!device.capabilities().shader_memory_coherent_spirv);
    assert!(!device.capabilities().shader_memory_volatile_spirv);

    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: [PUBLISHED_BYTES, RESULT_BYTES]
                .into_iter()
                .enumerate()
                .map(|(binding, min_size)| BindGroupLayoutEntry {
                    binding: binding as u32,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                })
                .collect(),
        })
        .unwrap();
    for (index, (format, source)) in [
        (
            ShaderFormat::Hlsl(60),
            include_bytes!("assets/globally_coherent/publish.hlsl").as_slice(),
        ),
        (
            ShaderFormat::Dxil,
            include_bytes!("assets/globally_coherent/publish.dxil").as_slice(),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let pipeline_layout = device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[&layout],
                push_constants: &[],
            })
            .unwrap();
        let shader = block(device.shader(ShaderDesc {
            label: None,
            format,
            bytes: Arc::from(source),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([1, 1, 1]),
            }],
            required_features: vec![],
        }))
        .unwrap();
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
        for (run, seed) in [0xb33f_cafe, 0x183c_8fc9].into_iter().enumerate() {
            let (published, result) =
                run_dispatch(&device, &layout, &pipeline, seed, (index * 2 + run) as u64);
            assert_eq!(published[0], GROUPS, "{format:?} final counter");
            assert_eq!(published[1], seed, "{format:?} seed");
            assert!(result[0] < GROUPS, "{format:?} winning group {}", result[0]);
            assert_eq!(result[1], GROUPS - 1, "{format:?} final ticket");
            let marker_end = GROUPS as usize + 2;
            assert_eq!(
                &result[marker_end..],
                &[GROUPS, seed],
                "{format:?} in-shader counter and seed"
            );
            for (group, (&marker, &observed)) in published[2..]
                .iter()
                .zip(&result[2..marker_end])
                .enumerate()
            {
                let expected = seed ^ 0x9e37_79b9u32.wrapping_mul(group as u32 + 1);
                assert_eq!(marker, expected, "{format:?} published group {group}");
                assert_eq!(
                    observed, expected,
                    "{format:?} in-shader read of group {group}"
                );
            }
            println!(
                "{format:?} seed={seed:08x} final counter={} winner={} ticket={} observed {} markers",
                published[0], result[0], result[1], GROUPS
            );
        }
    }
}

fn run_dispatch(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    pipeline: &ComputePipeline<Dx12>,
    seed: u32,
    ordinal: u64,
) -> (Vec<u32>, Vec<u32>) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let create_storage = |size| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let published = create_storage(PUBLISHED_BYTES);
    let result = create_storage(RESULT_BYTES);
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: READBACK_BYTES,
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &[(&published, PUBLISHED_BYTES), (&result, RESULT_BYTES)]
                .into_iter()
                .enumerate()
                .map(|(binding, (buffer, size))| BindGroupEntry {
                    binding: binding as u32,
                    resource: BindingResource::StorageBufferView {
                        buffer,
                        range: 0..size,
                        view: StorageBufferView::Raw,
                    },
                })
                .collect::<Vec<_>>(),
        })
        .unwrap();
    let mut input = [0; PUBLISHED_BYTES as usize];
    input[4..8].copy_from_slice(&seed.to_le_bytes());
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&published, 0, &input).unwrap();
    encoder
        .write_buffer(&result, 0, &[0xa5; RESULT_BYTES as usize])
        .unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let publish = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let snapshot = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let barrier = |buffer, size, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[
            barrier(&published, PUBLISHED_BYTES, empty, publish),
            barrier(&result, RESULT_BYTES, empty, snapshot),
        ])
        .unwrap();
    {
        let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([GROUPS, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    // These transitions are after both the publication and the reads inside
    // the dispatch. They only prepare the two snapshot buffers for copying.
    encoder
        .transition_resources(&[
            barrier(&published, PUBLISHED_BYTES, publish, copy),
            barrier(&result, RESULT_BYTES, snapshot, copy),
        ])
        .unwrap();
    encoder
        .copy_buffer(&published, 0, &readback, 0, PUBLISHED_BYTES)
        .unwrap();
    encoder
        .copy_buffer(&result, 0, &readback, PUBLISHED_BYTES, RESULT_BYTES)
        .unwrap();
    let ticket = encoder
        .readback_buffer(&readback, 0..READBACK_BYTES)
        .unwrap();
    // SAFETY: the single packet step uses the encoder's graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 182_050 + ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the finished encoder is consumed once by its planned step.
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
        panic!("coherent publication dispatch rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: both copies precede this accepted completion point.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let words = |bytes: &[u8]| {
        bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    };
    let (published, result) = bytes.split_at(PUBLISHED_BYTES as usize);
    (words(published), words(result))
}
