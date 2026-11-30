//! Indexed BLAS refit retains its captured indices after source mutation.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[path = "index_snapshot_refit/submission.rs"]
mod submission;
#[path = "index_snapshot_refit/timing.rs"]
mod timing;
#[path = "index_snapshot_refit/traversal.rs"]
mod traversal;
use traversal::query_and_readback;

#[test]
fn indexed_blas_refit_uses_captured_u16_and_u32_indices() {
    run(IndexFormat::Uint16, Case::SameQueue);
    run(IndexFormat::Uint32, Case::SameQueue);
}

#[test]
fn indexed_blas_refit_rejects_a_different_snapshot() {
    run(IndexFormat::Uint16, Case::DifferentSnapshot);
}

#[test]
fn indexed_blas_refit_waits_for_the_snapshot_on_another_queue() {
    run(IndexFormat::Uint16, Case::CrossQueue);
    run(IndexFormat::Uint32, Case::CrossQueue);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    SameQueue,
    DifferentSnapshot,
    CrossQueue,
}

fn run(format: IndexFormat, case: Case) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query {
        eprintln!("SKIP: ray query unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    if !ray.supports_index_snapshots() {
        eprintln!("SKIP: indexed BLAS snapshots unavailable");
        return;
    }
    let direct = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let compute = if case == Case::CrossQueue {
        let Some(lane) = device
            .lanes()
            .iter()
            .find(|lane| lane.class == LaneClass::Compute)
        else {
            eprintln!("SKIP: DX12 compute queue unavailable");
            return;
        };
        Some(lane.id)
    } else {
        None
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
    let vertices = buffer(72, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let index_width = match format {
        IndexFormat::Uint16 => 2,
        IndexFormat::Uint32 => 4,
    };
    let indices = buffer(
        3 * index_width,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
    );
    let index_source = AccelerationIndices {
        buffer: indices.clone(),
        offset: 0,
        count: 3,
        format,
    };
    let mut encoder = device.encoder(direct).unwrap();
    encoder
        .write_buffer(&indices, 0, &index_bytes(format, [0, 1, 2]))
        .unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let state = |stages, accesses| BufferUses { stages, accesses };
    let transition = |buffer, size, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let accel_read = state(StageMask::ACCELERATION, AccessMask::ACCEL_READ);
    let accel_write = state(StageMask::ACCELERATION, AccessMask::ACCEL_WRITE);
    let copy_read = state(StageMask::COPY, AccessMask::COPY_READ);
    encoder
        .transition_resources(&[transition(&indices, 3 * index_width, empty, copy_read)])
        .unwrap();
    let (snapshot, timing) = timing::capture(&device, &ray, direct, &mut encoder, &index_source);
    assert_eq!(snapshot.byte_len(), 3 * index_width);
    let producer = if let Some(compute) = compute {
        // Keep the public source buffer on its original queue. Only the private
        // snapshot crosses the dependency to the consumer.
        encoder
            .transition_resources(&[transition(&indices, 3 * index_width, copy_read, empty)])
            .unwrap();
        encoder
            .write_buffer(&indices, 0, &index_bytes(format, [3, 4, 5]))
            .unwrap();
        let work = encoder.finish().unwrap();
        encoder = device.encoder(compute).unwrap();
        Some((direct, work))
    } else {
        None
    };
    let lane = compute.unwrap_or(direct);
    encoder
        .write_buffer(&vertices, 0, &triangle_pair(4.0))
        .unwrap();
    encoder
        .transition_resources(&[transition(&vertices, 72, empty, accel_read)])
        .unwrap();
    let blas_desc = AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::SnapshotTriangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 6,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: snapshot.clone(),
            opaque: true,
            transform: None,
        }]),
        fast_trace: true,
        allow_update: true,
    };
    let blas = ray.create_acceleration(&blas_desc).unwrap();
    let blas_sizes = ray.sizes(&blas_desc).unwrap();
    let blas_scratch = buffer(blas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    encoder
        .transition_resources(&[transition(
            &blas_scratch,
            blas_sizes.scratch_bytes,
            empty,
            accel_write,
        )])
        .unwrap();
    // The captured [0,1,2] initially addresses the triangle at x=4. The
    // overwritten source [3,4,5] continues to address that location after refit.
    ray.build(&mut encoder, &blas, &blas_scratch, &blas_desc)
        .unwrap();
    encoder
        .transition_resources(&[transition(&vertices, 72, accel_read, empty)])
        .unwrap();
    encoder
        .write_buffer(&vertices, 0, &triangle_pair(0.0))
        .unwrap();
    if producer.is_none() {
        encoder
            .transition_resources(&[transition(&indices, 3 * index_width, copy_read, empty)])
            .unwrap();
        encoder
            .write_buffer(&indices, 0, &index_bytes(format, [3, 4, 5]))
            .unwrap();
    }
    if case == Case::DifferentSnapshot {
        encoder
            .transition_resources(&[transition(&indices, 3 * index_width, empty, copy_read)])
            .unwrap();
        let other_snapshot = ray.snapshot_indices(&mut encoder, &index_source).unwrap();
        let incompatible = AccelerationDesc {
            input: AccelerationInput::Blas(vec![AccelerationGeometry::SnapshotTriangles {
                vertices: vertices.clone(),
                vertex_offset: 0,
                vertex_count: 6,
                vertex_format: VertexFormat::Float32(3),
                stride: 12,
                indices: other_snapshot,
                opaque: true,
                transform: None,
            }]),
            fast_trace: true,
            allow_update: true,
        };
        encoder
            .transition_resources(&[
                transition(&vertices, 72, empty, accel_read),
                transition(
                    &blas_scratch,
                    blas_sizes.scratch_bytes,
                    accel_write,
                    accel_write,
                ),
                ResourceTransition::Acceleration {
                    target: &blas,
                    before: AccessScope {
                        stages: StageMask::ACCELERATION,
                        accesses: AccessMask::ACCEL_WRITE,
                    },
                    after: AccessScope {
                        stages: StageMask::ACCELERATION,
                        accesses: AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
                    },
                },
            ])
            .unwrap();
        ray.update(&mut encoder, &blas, &blas_scratch, &incompatible)
            .unwrap();
        submit_rejected(&device, lane, encoder.finish().unwrap());
        return;
    }
    encoder
        .transition_resources(&[
            transition(&vertices, 72, empty, accel_read),
            transition(
                &blas_scratch,
                blas_sizes.scratch_bytes,
                accel_write,
                accel_write,
            ),
            ResourceTransition::Acceleration {
                target: &blas,
                before: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_WRITE,
                },
                after: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
                },
            },
        ])
        .unwrap();
    // A green result means either the refit was skipped (old x=4 positions)
    // or it read the overwritten source indices.  Red proves both contracts.
    ray.update(&mut encoder, &blas, &blas_scratch, &blas_desc)
        .unwrap();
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
    encoder
        .transition_resources(&[transition(
            &tlas_scratch,
            tlas_sizes.scratch_bytes,
            empty,
            accel_write,
        )])
        .unwrap();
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
    drop(blas_desc);
    drop(tlas_desc);
    drop((
        vertices,
        index_source,
        indices,
        snapshot,
        blas,
        blas_scratch,
        tlas_scratch,
    ));
    query_and_readback(&device, lane, encoder, tlas, producer, timing);
}

fn triangle_pair(first_x: f32) -> Vec<u8> {
    let values = [
        first_x - 1.0,
        -1.0,
        0.0,
        first_x + 1.0,
        -1.0,
        0.0,
        first_x,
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
    ];
    values.into_iter().flat_map(f32::to_ne_bytes).collect()
}

fn index_bytes(format: IndexFormat, values: [u32; 3]) -> Vec<u8> {
    match format {
        IndexFormat::Uint16 => values
            .into_iter()
            .flat_map(|value| u16::try_from(value).unwrap().to_ne_bytes())
            .collect(),
        IndexFormat::Uint32 => values.into_iter().flat_map(u32::to_ne_bytes).collect(),
    }
}

fn submit_rejected(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_803,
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
