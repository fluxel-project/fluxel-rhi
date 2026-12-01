//! Indexed BLAS refit proves private index snapshots on a real Vulkan device.
#![cfg(feature = "hardware-tests")]

#[path = "support/mod.rs"]
mod support;
#[path = "index_snapshot_refit_gpu/traversal.rs"]
mod traversal;

use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::{Vulkan, VulkanInstance};
use std::sync::Arc;
use support::block;

#[test]
fn indexed_refit_uses_immutable_u16_and_u32_snapshots() {
    run(IndexFormat::Uint16, Case::Refit);
    run(IndexFormat::Uint32, Case::Refit);
}

#[test]
fn indexed_refit_rejects_a_different_snapshot_identity() {
    run(IndexFormat::Uint16, Case::DifferentSnapshot);
}

#[test]
fn indexed_refit_waits_for_u16_snapshot_on_a_compute_lane() {
    run(IndexFormat::Uint16, Case::CrossQueue);
}

#[test]
fn indexed_refit_uses_accepted_u32_snapshot_across_packets() {
    run(IndexFormat::Uint32, Case::SeparatePackets);
}

#[test]
fn indexed_refit_rejects_a_snapshot_from_dropped_recording() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.ray_query || !caps.acceleration_structure_update {
        eprintln!("SKIP: Vulkan ray query or acceleration-structure update unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    if !ray.supports_index_snapshots() {
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let buffer = |size, usage| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let indices = buffer(
        6,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
    );
    let source = AccelerationIndices {
        buffer: indices.clone(),
        offset: 0,
        count: 3,
        format: IndexFormat::Uint16,
    };
    let mut abandoned = device.encoder(lane).unwrap();
    abandoned
        .write_buffer(&indices, 0, &indices_bytes(IndexFormat::Uint16, [0, 1, 2]))
        .unwrap();
    transition_buffer(
        &mut abandoned,
        &indices,
        6,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
        BufferUses {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        },
    );
    let snapshot = ray.snapshot_indices(&mut abandoned, &source).unwrap();
    drop(abandoned);

    let vertices = buffer(72, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let desc = snapshot_desc(&vertices, snapshot);
    let blas = ray.create_acceleration(&desc).unwrap();
    let sizes = ray.sizes(&desc).unwrap();
    let scratch = buffer(sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&vertices, 0, &triangle_pair(0.0))
        .unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let accel_read = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    };
    let accel_write = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    };
    transition_buffer(&mut encoder, &vertices, 72, empty, accel_read);
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        empty,
        accel_write,
    );
    ray.build(&mut encoder, &blas, &scratch, &desc).unwrap();
    submit_rejected(&device, lane, encoder.finish().unwrap(), 891_705);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Refit,
    DifferentSnapshot,
    CrossQueue,
    SeparatePackets,
}

fn run(format: IndexFormat, case: Case) {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.ray_query || !caps.acceleration_structure_update {
        eprintln!("SKIP: Vulkan ray query or acceleration-structure update unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    if !ray.supports_index_snapshots() {
        eprintln!("SKIP: Vulkan acceleration index snapshots unavailable");
        return;
    }
    let direct = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("Vulkan graphics lane")
        .id;
    let lane = if case == Case::CrossQueue {
        let Some(compute) = device
            .lanes()
            .iter()
            .find(|lane| lane.class == LaneClass::Compute)
        else {
            eprintln!("SKIP: Vulkan compute lane unavailable");
            return;
        };
        compute.id
    } else {
        direct
    };
    let buffer = |size, usage| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let width = match format {
        IndexFormat::Uint16 => 2,
        IndexFormat::Uint32 => 4,
    };
    let source_offset = if case == Case::SeparatePackets {
        width
    } else {
        0
    };
    let source_size = source_offset + 3 * width;
    // Three uint16 values deliberately occupy six bytes, so snapshot copies
    // cannot accidentally round their public byte range to a DWORD.
    let indices = buffer(
        source_size,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
    );
    let vertices = buffer(72, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let updated_indices = buffer(3 * width, BufferUsage::COPY_SRC | BufferUsage::COPY_DST);
    let updated_vertices = buffer(72, BufferUsage::COPY_SRC | BufferUsage::COPY_DST);
    let source = AccelerationIndices {
        buffer: indices.clone(),
        offset: source_offset,
        count: 3,
        format,
    };
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let accel_read = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    };
    let accel_write = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    };
    let mut encoder = device.encoder(direct).unwrap();
    encoder
        .write_buffer(&indices, source_offset, &indices_bytes(format, [0, 1, 2]))
        .unwrap();
    encoder
        .write_buffer(&updated_indices, 0, &indices_bytes(format, [3, 4, 5]))
        .unwrap();
    // Snapshot creation deliberately has no implicit source transition. This
    // caller-provided COPY_READ transition is the ordering contract.
    transition_buffer(&mut encoder, &indices, source_size, empty, copy_read);
    let snapshot = ray.snapshot_indices(&mut encoder, &source).unwrap();
    assert_eq!(snapshot.byte_len(), 3 * width);
    let other_snapshot = (case == Case::DifferentSnapshot)
        .then(|| ray.snapshot_indices(&mut encoder, &source).unwrap());
    let copy_write = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    transition_buffer(&mut encoder, &indices, source_size, copy_read, copy_write);
    transition_buffer(&mut encoder, &updated_indices, 3 * width, empty, copy_read);
    encoder
        .copy_buffer(&updated_indices, 0, &indices, source_offset, 3 * width)
        .unwrap();

    let (mut encoder, producer) = match case {
        Case::CrossQueue => {
            let producer = encoder.finish().unwrap();
            let destination = AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_READ,
            };
            (
                device.encoder(lane).unwrap(),
                Some((direct, producer, destination)),
            )
        }
        Case::SeparatePackets => {
            let point = submit_accepted(&device, direct, encoder.finish().unwrap(), 891_702);
            block(device.wait_completion(&point)).unwrap();
            (device.encoder(direct).unwrap(), None)
        }
        Case::Refit | Case::DifferentSnapshot => (encoder, None),
    };
    // Geometry staging is local to the consumer lane. The cross-lane case
    // therefore proves that only the private snapshot needs the StepWait.
    encoder
        .write_buffer(&vertices, 0, &triangle_pair(4.0))
        .unwrap();
    encoder
        .write_buffer(&updated_vertices, 0, &triangle_pair(0.0))
        .unwrap();

    let desc = snapshot_desc(&vertices, snapshot.clone());
    let blas = ray.create_acceleration(&desc).unwrap();
    let sizes = ray.sizes(&desc).unwrap();
    let scratch = buffer(sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition_buffer(&mut encoder, &vertices, 72, empty, accel_read);
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        empty,
        accel_write,
    );
    ray.build(&mut encoder, &blas, &scratch, &desc).unwrap();

    transition_buffer(&mut encoder, &vertices, 72, accel_read, copy_write);
    transition_buffer(&mut encoder, &updated_vertices, 72, empty, copy_read);
    encoder
        .copy_buffer(&updated_vertices, 0, &vertices, 0, 72)
        .unwrap();
    if let Some(other) = other_snapshot {
        let incompatible = snapshot_desc(&vertices, other);
        prepare_update(
            &mut encoder,
            &vertices,
            &scratch,
            &blas,
            sizes.scratch_bytes,
        );
        ray.update(&mut encoder, &blas, &scratch, &incompatible)
            .unwrap();
        submit_rejected(&device, lane, encoder.finish().unwrap(), 891_704);
        return;
    }
    prepare_update(
        &mut encoder,
        &vertices,
        &scratch,
        &blas,
        sizes.scratch_bytes,
    );
    ray.update(&mut encoder, &blas, &scratch, &desc).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &blas,
            before: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_WRITE,
            },
            after: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_READ,
            },
        }])
        .unwrap();

    let tlas_desc = AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            mask: 255,
            custom_index: 0,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let tlas_sizes = ray.sizes(&tlas_desc).unwrap();
    let tlas_scratch = buffer(tlas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition_buffer(
        &mut encoder,
        &tlas_scratch,
        tlas_sizes.scratch_bytes,
        empty,
        accel_write,
    );
    ray.build(&mut encoder, &tlas, &tlas_scratch, &tlas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_WRITE,
            },
            after: AccessScope {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::ACCEL_READ,
            },
        }])
        .unwrap();
    traversal::query_and_readback(&device, lane, encoder, tlas, producer, 891_701);
    eprintln!(
        "Vulkan {format:?} snapshot ({case:?}), offset {source_offset}, {} bytes: hit after source mutation",
        snapshot.byte_len()
    );
}

fn snapshot_desc(
    vertices: &Buffer<Vulkan>,
    indices: AccelerationIndexSnapshot<Vulkan>,
) -> AccelerationDesc<Vulkan> {
    AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::SnapshotTriangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 6,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices,
            opaque: true,
            transform: None,
        }]),
        fast_trace: true,
        allow_update: true,
    }
}

fn prepare_update(
    encoder: &mut CommandEncoder<Vulkan>,
    vertices: &Buffer<Vulkan>,
    scratch: &Buffer<Vulkan>,
    blas: &AccelerationStructure<Vulkan>,
    scratch_size: u64,
) {
    let copy_write = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let accel_read = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    };
    let accel_write = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    };
    transition_buffer(encoder, vertices, 72, copy_write, accel_read);
    transition_buffer(encoder, scratch, scratch_size, accel_write, accel_write);
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: blas,
            before: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_WRITE,
            },
            after: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
            },
        }])
        .unwrap();
}

fn transition_buffer(
    encoder: &mut CommandEncoder<Vulkan>,
    buffer: &Buffer<Vulkan>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) {
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })])
        .unwrap();
}

fn triangle_pair(x: f32) -> Vec<u8> {
    [
        x - 1.0,
        -1.0,
        0.0,
        x + 1.0,
        -1.0,
        0.0,
        x,
        1.0,
        0.0,
        3.0,
        -1.0,
        0.0,
        5.0,
        -1.0,
        0.0,
        4.0,
        1.0,
        0.0,
    ]
    .into_iter()
    .flat_map(f32::to_ne_bytes)
    .collect()
}

fn indices_bytes(format: IndexFormat, values: [u32; 3]) -> Vec<u8> {
    match format {
        IndexFormat::Uint16 => values
            .into_iter()
            .flat_map(|x| u16::try_from(x).unwrap().to_ne_bytes())
            .collect(),
        IndexFormat::Uint32 => values.into_iter().flat_map(u32::to_ne_bytes).collect(),
    }
}

fn submit_accepted(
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
        _ => panic!("snapshot initialization submission rejected"),
    }
}

fn submit_rejected(
    device: &Device<Vulkan>,
    lane: LaneId,
    work: RecordedWork<Vulkan>,
    ordinal: u64,
) {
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
    assert!(matches!(
        outcome,
        SubmitOutcome::Rejected {
            error: Error::InvalidState,
            ..
        }
    ));
}
