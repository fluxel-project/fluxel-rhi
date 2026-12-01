//! Real Vulkan clone coverage for BLAS/TLAS ownership and traversal.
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
fn blas_then_tlas_clone_remains_traversable_after_sources_drop() {
    verify_clone_chain(LaneClass::Graphics);
}

#[test]
fn clone_chain_runs_on_the_compute_lane() {
    verify_clone_chain(LaneClass::Compute);
}

fn verify_clone_chain(class: LaneClass) {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let Some(ray) = clone_domain(&device) else {
        return;
    };
    let Some(lane) = device.lanes().iter().find(|lane| lane.class == class) else {
        eprintln!("SKIP: Vulkan {class:?} lane unavailable");
        return;
    };
    let lane = lane.id;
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
    let blas_desc = blas_desc(&vertices, 3);
    let source_blas = ray.create_acceleration(&blas_desc).unwrap();
    let cloned_blas = ray.create_acceleration(&blas_desc).unwrap();
    let blas_sizes = ray.sizes(&blas_desc).unwrap();
    let blas_scratch = buffer(blas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let tlas_desc = tlas_desc(&cloned_blas);
    let source_tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let cloned_tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let retained_tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let tlas_sizes = ray.sizes(&tlas_desc).unwrap();
    let tlas_scratch = buffer(tlas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);

    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&vertices, 0, &triangle()).unwrap();
    transition_buffer(&mut encoder, &vertices, 36, empty(), accel_read());
    transition_buffer(
        &mut encoder,
        &blas_scratch,
        blas_sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    ray.build(&mut encoder, &source_blas, &blas_scratch, &blas_desc)
        .unwrap();
    transition_acceleration(
        &mut encoder,
        &source_blas,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ,
    );
    ray.clone_acceleration(&mut encoder, &cloned_blas, &source_blas)
        .unwrap();
    transition_acceleration(
        &mut encoder,
        &cloned_blas,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ,
    );
    transition_buffer(
        &mut encoder,
        &tlas_scratch,
        tlas_sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    ray.build(&mut encoder, &source_tlas, &tlas_scratch, &tlas_desc)
        .unwrap();
    transition_acceleration(
        &mut encoder,
        &source_tlas,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ,
    );
    ray.clone_acceleration(&mut encoder, &cloned_tlas, &source_tlas)
        .unwrap();
    transition_acceleration(
        &mut encoder,
        &cloned_tlas,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
    );
    transition_buffer(
        &mut encoder,
        &tlas_scratch,
        tlas_sizes.scratch_bytes,
        accel_write(),
        accel_write(),
    );
    ray.update(&mut encoder, &cloned_tlas, &tlas_scratch, &tlas_desc)
        .unwrap();
    transition_acceleration(
        &mut encoder,
        &cloned_tlas,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_WRITE,
    );
    let point = submit(&device, lane, encoder, 893_001);
    block(device.wait_completion(&point)).unwrap();

    let mut clone_encoder = device.encoder(lane).unwrap();
    transition_acceleration(
        &mut clone_encoder,
        &cloned_tlas,
        AccessMask::ACCEL_WRITE,
        AccessMask::ACCEL_READ,
    );
    ray.clone_acceleration(&mut clone_encoder, &retained_tlas, &cloned_tlas)
        .unwrap();
    let point = submit(&device, lane, clone_encoder, 893_002);
    block(device.wait_completion(&point)).unwrap();

    // The second clone must retain the copied TLAS's BLAS owner, independently
    // of the original build descriptors and every preceding source handle.
    drop((
        source_blas,
        cloned_blas,
        source_tlas,
        cloned_tlas,
        blas_desc,
        tlas_desc,
        vertices,
        blas_scratch,
        tlas_scratch,
    ));
    let mut query = device.encoder(lane).unwrap();
    query
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &retained_tlas,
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
    traversal::query_and_readback(&device, lane, query, retained_tlas, None, 893_003);
}

#[test]
fn clone_of_unbuilt_source_rejects_before_native_handoff() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let Some(ray) = clone_domain(&device) else {
        return;
    };
    let lane = graphics_lane(&device);
    let vertices = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 36,
            usage: BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let desc = blas_desc(&vertices, 3);
    let source = ray.create_acceleration(&desc).unwrap();
    let destination = ray.create_acceleration(&desc).unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    ray.clone_acceleration(&mut encoder, &destination, &source)
        .unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 893_003,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            steps: vec![BoundStep {
                step: plan.step(0),
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            plan,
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

#[test]
fn clone_rejects_alias_kind_and_capacity_mismatches_while_recording() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let Some(ray) = clone_domain(&device) else {
        return;
    };
    let lane = graphics_lane(&device);
    let vertices = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 96 * 12,
            usage: BufferUsage::ACCEL_BUILD_INPUT,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let small = blas_desc(&vertices, 3);
    let large = blas_desc(&vertices, 96);
    assert!(ray.sizes(&large).unwrap().storage_bytes > ray.sizes(&small).unwrap().storage_bytes);
    let source = ray.create_acceleration(&large).unwrap();
    let small_target = ray.create_acceleration(&small).unwrap();
    let other_kind = ray.create_acceleration(&tlas_desc(&source)).unwrap();
    for (target, expected) in [
        (&source, Error::InvalidRange),
        (&small_target, Error::InvalidRange),
        (&other_kind, Error::InvalidState),
    ] {
        let mut encoder = device.encoder(lane).unwrap();
        assert_eq!(
            ray.clone_acceleration(&mut encoder, target, &source),
            Err(expected)
        );
    }
}

fn clone_domain<'a>(device: &'a Device<Vulkan>) -> Option<RayDomain<'a, Vulkan>> {
    if !device.capabilities().ray_query {
        eprintln!("SKIP: Vulkan ray query unavailable");
        return None;
    }
    let ray = device
        .ray()
        .expect("ray-query capability requires ray domain");
    if !ray.supports_acceleration_clone() {
        eprintln!("SKIP: Vulkan acceleration cloning unavailable");
        return None;
    }
    Some(ray)
}

fn graphics_lane(device: &Device<Vulkan>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("Vulkan graphics lane")
        .id
}

fn blas_desc(vertices: &Buffer<Vulkan>, vertex_count: u32) -> AccelerationDesc<Vulkan> {
    AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: None,
            opaque: true,
        }]),
        fast_trace: true,
        allow_update: false,
    }
}

fn tlas_desc(blas: &AccelerationStructure<Vulkan>) -> AccelerationDesc<Vulkan> {
    AccelerationDesc {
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
        allow_update: true,
    }
}

fn triangle() -> Vec<u8> {
    [-1.0f32, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect()
}

fn empty() -> BufferUses {
    BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    }
}

fn accel_read() -> BufferUses {
    BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    }
}

fn accel_write() -> BufferUses {
    BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    }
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

fn transition_acceleration(
    encoder: &mut CommandEncoder<Vulkan>,
    target: &AccelerationStructure<Vulkan>,
    before: AccessMask,
    after: AccessMask,
) {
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
}

fn submit(
    device: &Device<Vulkan>,
    lane: LaneId,
    encoder: CommandEncoder<Vulkan>,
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
    match unsafe {
        device.queue().submit(SubmitPacket {
            steps: vec![BoundStep {
                step: plan.step(0),
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            plan,
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(mut receipt) => receipt.checkpoints.remove(0).point,
        SubmitOutcome::Rejected { error, .. } => panic!("clone submission rejected: {error:?}"),
        SubmitOutcome::PartiallyAccepted { .. } | SubmitOutcome::Indeterminate { .. } => {
            panic!("clone submission lacked a completion fact")
        }
    }
}
