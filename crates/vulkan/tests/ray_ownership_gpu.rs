//! Real Vulkan queue-family ownership transfer for acceleration structures.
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
fn tlas_and_referenced_blas_transfer_in_both_directions() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query || !device.capabilities().acceleration_queue_ownership {
        eprintln!("SKIP: Vulkan ray-query or acceleration queue ownership unavailable");
        return;
    }
    let (graphics, compute) =
        ownership_lanes(&device).expect("ownership requires both queue lanes");
    transfer_and_trace(&device, graphics, compute, 893_501);
    transfer_and_trace(&device, compute, graphics, 893_502);
}

fn transfer_and_trace(
    device: &Device<Vulkan>,
    producer_lane: LaneId,
    consumer_lane: LaneId,
    ordinal: u64,
) {
    let ray = device
        .ray()
        .expect("ray-query capability requires ray domain");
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
    let vertices_a = buffer(36, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let vertices_b = buffer(36, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let blas_a_desc = blas_desc(&vertices_a);
    let blas_b_desc = blas_desc(&vertices_b);
    let blas_a = ray.create_acceleration(&blas_a_desc).unwrap();
    let blas_b = ray.create_acceleration(&blas_b_desc).unwrap();
    let blas_a_sizes = ray.sizes(&blas_a_desc).unwrap();
    let blas_b_sizes = ray.sizes(&blas_b_desc).unwrap();
    let blas_a_scratch = buffer(blas_a_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let blas_b_scratch = buffer(blas_b_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let tlas_desc = tlas_desc(&blas_a, &blas_b, producer_lane.ordinal == 0);
    let tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let tlas_sizes = ray.sizes(&tlas_desc).unwrap();
    let tlas_scratch = buffer(tlas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);

    let mut producer = device.encoder(producer_lane).unwrap();
    producer.write_buffer(&vertices_a, 0, &triangle()).unwrap();
    producer.write_buffer(&vertices_b, 0, &triangle()).unwrap();
    transition_buffer(
        &mut producer,
        &vertices_a,
        36,
        empty_buffer(),
        accel_read_buffer(),
    );
    transition_buffer(
        &mut producer,
        &vertices_b,
        36,
        empty_buffer(),
        accel_read_buffer(),
    );
    transition_buffer(
        &mut producer,
        &blas_a_scratch,
        blas_a_sizes.scratch_bytes,
        empty_buffer(),
        accel_write_buffer(),
    );
    transition_buffer(
        &mut producer,
        &blas_b_scratch,
        blas_b_sizes.scratch_bytes,
        empty_buffer(),
        accel_write_buffer(),
    );
    transition_buffer(
        &mut producer,
        &tlas_scratch,
        tlas_sizes.scratch_bytes,
        empty_buffer(),
        accel_write_buffer(),
    );
    ray.build(&mut producer, &blas_a, &blas_a_scratch, &blas_a_desc)
        .unwrap();
    transition_acceleration(
        &mut producer,
        &blas_a,
        accel_write_scope(),
        accel_read_scope(),
    );
    ray.build(&mut producer, &blas_b, &blas_b_scratch, &blas_b_desc)
        .unwrap();
    transition_acceleration(
        &mut producer,
        &blas_b,
        accel_write_scope(),
        accel_read_scope(),
    );
    ray.build(&mut producer, &tlas, &tlas_scratch, &tlas_desc)
        .unwrap();

    // Both BLAS backing allocations and the TLAS allocation move together:
    // compute ray-query traversal may dereference any of them.
    for acceleration in [&blas_a, &blas_b] {
        transfer_acceleration(
            &mut producer,
            acceleration,
            accel_read_write_scope(),
            compute_accel_read_scope(),
            OwnershipTransfer::Release {
                from: producer_lane,
                to: consumer_lane,
            },
        );
    }
    transfer_acceleration(
        &mut producer,
        &tlas,
        accel_write_scope(),
        compute_accel_read_scope(),
        OwnershipTransfer::Release {
            from: producer_lane,
            to: consumer_lane,
        },
    );

    let mut consumer = device.encoder(consumer_lane).unwrap();
    for acceleration in [&blas_a, &blas_b] {
        transfer_acceleration(
            &mut consumer,
            acceleration,
            accel_read_scope(),
            compute_accel_read_scope(),
            OwnershipTransfer::Acquire {
                from: producer_lane,
                to: consumer_lane,
            },
        );
    }
    transfer_acceleration(
        &mut consumer,
        &tlas,
        accel_write_scope(),
        compute_accel_read_scope(),
        OwnershipTransfer::Acquire {
            from: producer_lane,
            to: consumer_lane,
        },
    );
    let producer = producer.finish().unwrap();
    traversal::query_and_readback(
        &device,
        consumer_lane,
        consumer,
        tlas,
        Some((producer_lane, producer, compute_accel_read_scope())),
        ordinal,
    );
    eprintln!(
        "Vulkan AS ownership hit: lane {} to lane {}",
        producer_lane.ordinal, consumer_lane.ordinal
    );
}

#[test]
fn acceleration_ownership_rejects_fragment_scope_on_compute_lane() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().acceleration_queue_ownership {
        eprintln!("SKIP: Vulkan acceleration queue ownership unavailable");
        return;
    }
    let (graphics, compute) =
        ownership_lanes(&device).expect("ownership requires both queue lanes");
    let ray = device
        .ray()
        .expect("acceleration ownership requires a ray domain");
    let vertices = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 36,
            usage: BufferUsage::ACCEL_BUILD_INPUT,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let desc = blas_desc(&vertices);
    let acceleration = ray.create_acceleration(&desc).unwrap();
    let mut encoder = device.encoder(compute).unwrap();
    assert!(matches!(
        encoder.transition_resources(&[ResourceTransition::AccelerationOwnership {
            target: &acceleration,
            before: accel_read_scope(),
            after: AccessScope {
                stages: StageMask::FRAGMENT,
                accesses: AccessMask::ACCEL_READ,
            },
            ownership: OwnershipTransfer::Acquire {
                from: graphics,
                to: compute,
            },
        }]),
        Err(Error::Unsupported(_))
    ));
}

fn ownership_lanes(device: &Device<Vulkan>) -> Option<(LaneId, LaneId)> {
    let graphics = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)?
        .id;
    let compute = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)?
        .id;
    Some((graphics, compute))
}

fn blas_desc(vertices: &Buffer<Vulkan>) -> AccelerationDesc<Vulkan> {
    AccelerationDesc {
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
        allow_update: false,
    }
}

fn tlas_desc(
    blas_a: &AccelerationStructure<Vulkan>,
    blas_b: &AccelerationStructure<Vulkan>,
    first_centered: bool,
) -> AccelerationDesc<Vulkan> {
    let instance = |blas: &AccelerationStructure<Vulkan>, x: f32| AccelerationInstance {
        blas: blas.clone(),
        transform: [
            [1.0, 0.0, 0.0, x],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        mask: 255,
        custom_index: 0,
        shader_table_offset: 0,
        flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
    };
    // Each direction must reach a different BLAS on the central query ray.
    let (x_a, x_b) = if first_centered {
        (0.0, 4.0)
    } else {
        (4.0, 0.0)
    };
    AccelerationDesc {
        input: AccelerationInput::Tlas(vec![instance(blas_a, x_a), instance(blas_b, x_b)]),
        fast_trace: true,
        allow_update: false,
    }
}

fn triangle() -> Vec<u8> {
    [-0.8f32, -0.8, 0.0, 0.8, -0.8, 0.0, 0.0, 0.8, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect()
}

fn empty_buffer() -> BufferUses {
    BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    }
}

fn accel_read_buffer() -> BufferUses {
    BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    }
}

fn accel_write_buffer() -> BufferUses {
    BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    }
}

fn accel_read_scope() -> AccessScope {
    AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    }
}

fn accel_write_scope() -> AccessScope {
    AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    }
}

fn accel_read_write_scope() -> AccessScope {
    AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
    }
}

fn compute_accel_read_scope() -> AccessScope {
    AccessScope {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::ACCEL_READ,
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
    before: AccessScope,
    after: AccessScope,
) {
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target,
            before,
            after,
        }])
        .unwrap();
}

fn transfer_acceleration(
    encoder: &mut CommandEncoder<Vulkan>,
    target: &AccelerationStructure<Vulkan>,
    before: AccessScope,
    after: AccessScope,
    ownership: OwnershipTransfer,
) {
    encoder
        .transition_resources(&[ResourceTransition::AccelerationOwnership {
            target,
            before,
            after,
            ownership,
        }])
        .unwrap();
}
