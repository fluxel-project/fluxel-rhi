//! Real Vulkan evidence for measured BLAS revisions and exact TLAS copies.
#![cfg(feature = "hardware-tests")]

#[path = "support/mod.rs"]
mod support;

use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::{Vulkan, VulkanInstance};
use std::sync::Arc;

#[path = "index_snapshot_refit_gpu/traversal.rs"]
mod traversal;
use support::block_on as block;

#[test]
fn measured_blas_and_exact_tlas_copy_preserve_traversal() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.ray_query || !caps.acceleration_compaction || !caps.acceleration_structure_update {
        eprintln!("SKIP: Vulkan ray query, compaction, or update unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("Vulkan graphics lane")
        .id;
    let ray = device.ray().expect("ray-query device has ray domain");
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
    let vertices = buffer(36, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let blas_desc = AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: None,
            opaque: true,
        }]),
        fast_trace: true,
        allow_update: true,
    };
    let source = ray.create_compactable_acceleration(&blas_desc).unwrap();
    let bounds = ray.compactable_sizes(&blas_desc).unwrap();
    let scratch = buffer(bounds.scratch_bytes, BufferUsage::ACCEL_SCRATCH);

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
    let copy_write = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let transition_buffer =
        |encoder: &mut CommandEncoder<Vulkan>, buffer: &Buffer<Vulkan>, size, from, to| {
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
        };
    let transition_acceleration = |encoder: &mut CommandEncoder<Vulkan>,
                                   target: &AccelerationStructure<Vulkan>,
                                   before,
                                   after| {
        encoder
            .transition_resources(&[ResourceTransition::Acceleration {
                target,
                before: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: before,
                },
                after: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: after,
                },
            }])
            .unwrap();
    };

    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&vertices, 0, &triangle()).unwrap();
    transition_buffer(&mut encoder, &vertices, 36, copy_write, accel_read);
    transition_buffer(
        &mut encoder,
        &scratch,
        bounds.scratch_bytes,
        empty,
        accel_write,
    );
    let blas_ticket = ray
        .build_for_compaction(&mut encoder, &source, &scratch, &blas_desc)
        .unwrap();
    assert_eq!(ray.compacted_size(&blas_ticket).unwrap(), None);
    let blas_point = submit(&device, lane, encoder, 892_001);
    block(device.wait_completion(&blas_point)).unwrap();
    let blas_size = ray
        .compacted_size(&blas_ticket)
        .unwrap()
        .expect("completed BLAS size");
    assert!(blas_size > 0 && blas_size <= bounds.storage_bytes);
    assert!(matches!(
        ray.compact(&mut device.encoder(lane).unwrap(), &blas_ticket),
        Err(Error::Unsupported(
            "Vulkan bottom-level acceleration compaction"
        ))
    ));

    let mut encoder = device.encoder(lane).unwrap();
    transition_buffer(
        &mut encoder,
        &scratch,
        bounds.scratch_bytes,
        accel_write,
        accel_write,
    );
    transition_acceleration(
        &mut encoder,
        &source,
        AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
    );
    let refit_ticket = ray
        .update_for_compaction(&mut encoder, &source, &scratch, &blas_desc)
        .unwrap();
    transition_acceleration(
        &mut encoder,
        &source,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ,
    );
    let tlas_desc = AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: source.clone(),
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
        allow_update: true,
    };
    let tlas_source = ray.create_compactable_acceleration(&tlas_desc).unwrap();
    let tlas_bounds = ray.compactable_sizes(&tlas_desc).unwrap();
    let tlas_scratch = buffer(tlas_bounds.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition_buffer(
        &mut encoder,
        &tlas_scratch,
        tlas_bounds.scratch_bytes,
        empty,
        accel_write,
    );
    let tlas_ticket = ray
        .build_for_compaction(&mut encoder, &tlas_source, &tlas_scratch, &tlas_desc)
        .unwrap();
    assert_eq!(ray.compacted_size(&tlas_ticket).unwrap(), None);
    assert!(matches!(
        ray.compact(&mut device.encoder(lane).unwrap(), &tlas_ticket),
        Err(Error::InvalidState)
    ));
    let copy_point = submit(&device, lane, encoder, 892_002);
    block(device.wait_completion(&copy_point)).unwrap();
    let tlas_size = ray
        .compacted_size(&tlas_ticket)
        .unwrap()
        .expect("completed TLAS size");
    assert!(tlas_size > 0 && tlas_size <= tlas_bounds.storage_bytes);
    let refit_size = ray.compacted_size(&refit_ticket).unwrap().unwrap();
    assert!((1..=bounds.storage_bytes).contains(&refit_size));

    let mut encoder = device.encoder(lane).unwrap();
    transition_acceleration(
        &mut encoder,
        &tlas_source,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ,
    );
    let exact_copy = ray.compact(&mut encoder, &tlas_ticket).unwrap();
    transition_buffer(
        &mut encoder,
        &tlas_scratch,
        tlas_bounds.scratch_bytes,
        accel_write,
        accel_write,
    );
    transition_acceleration(
        &mut encoder,
        &exact_copy,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
    );
    let refitted_copy = ray
        .update_for_compaction(&mut encoder, &exact_copy, &tlas_scratch, &tlas_desc)
        .unwrap();
    block(device.wait_completion(&submit(&device, lane, encoder, 892_003))).unwrap();
    let copy_refit_size = ray.compacted_size(&refitted_copy).unwrap().unwrap();
    assert!((1..=tlas_size).contains(&copy_refit_size));
    eprintln!(
        "Vulkan compact sizes: BLAS {blas_size}/{}, TLAS {tlas_size}/{}, BLAS refit {refit_size}, TLAS copy refit {copy_refit_size}",
        bounds.storage_bytes, tlas_bounds.storage_bytes
    );

    // A rebuild between recording and submission invalidates a recorded copy.
    let mut stale_copy = device.encoder(lane).unwrap();
    ray.compact(&mut stale_copy, &tlas_ticket).unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    transition_buffer(
        &mut encoder,
        &tlas_scratch,
        tlas_bounds.scratch_bytes,
        accel_write,
        accel_write,
    );
    transition_acceleration(
        &mut encoder,
        &tlas_source,
        AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_WRITE,
    );
    ray.build(&mut encoder, &tlas_source, &tlas_scratch, &tlas_desc)
        .unwrap();
    let rebuild_point = submit(&device, lane, encoder, 892_005);
    block(device.wait_completion(&rebuild_point)).unwrap();
    assert!(matches!(
        submit_outcome(&device, lane, stale_copy, 892_007),
        SubmitOutcome::Rejected {
            error: Error::InvalidState,
            ..
        }
    ));
    let mut encoder = device.encoder(lane).unwrap();
    assert!(matches!(
        ray.compact(&mut encoder, &tlas_ticket),
        Err(Error::InvalidState)
    ));
    drop((
        blas_ticket,
        refit_ticket,
        refitted_copy,
        tlas_ticket,
        tlas_desc,
        tlas_source,
        blas_desc,
        source,
    ));

    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &exact_copy,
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
    traversal::query_and_readback(&device, lane, encoder, exact_copy, None, 892_006);
}

fn triangle() -> Vec<u8> {
    [-1.0f32, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect()
}

fn submit(
    device: &Device<Vulkan>,
    lane: LaneId,
    encoder: CommandEncoder<Vulkan>,
    ordinal: u64,
) -> CompletionPoint<Vulkan> {
    match submit_outcome(device, lane, encoder, ordinal) {
        SubmitOutcome::Accepted(mut receipt) => receipt.checkpoints.remove(0).point,
        SubmitOutcome::Rejected { error, .. } => {
            panic!("compaction submission rejected: {error:?}")
        }
        SubmitOutcome::PartiallyAccepted { .. } | SubmitOutcome::Indeterminate { .. } => {
            panic!("compaction submission lacked a completion fact")
        }
    }
}

fn submit_outcome(
    device: &Device<Vulkan>,
    lane: LaneId,
    encoder: CommandEncoder<Vulkan>,
    ordinal: u64,
) -> SubmitOutcome<Vulkan> {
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
    unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::Steps(Arc::from([step])),
        })
    }
}
