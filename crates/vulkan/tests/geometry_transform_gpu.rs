//! Vulkan geometry-transform build and refit evidence with explicit copies.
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
fn transformed_nonindexed_and_snapshot_refits_move_the_hit() {
    run_refit(false);
    run_refit(true);
}

#[test]
fn transformed_mutable_index_build_moves_the_hit() {
    let Some((device, lane)) = setup() else {
        return;
    };
    let ray = device.ray().unwrap();
    let (vertices, indices, transform, _, desc) = inputs(&device, true);
    let indices = indices.unwrap();
    let blas = ray.create_acceleration(&desc).unwrap();
    let sizes = ray.sizes(&desc).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&vertices, 0, &triangle(4.0)).unwrap();
    encoder.write_buffer(&indices, 0, &index_bytes()).unwrap();
    encoder
        .write_buffer(&transform, 0, &matrix_block(-4.0))
        .unwrap();
    transition_buffer(&mut encoder, &vertices, 36, empty(), accel_read());
    transition_buffer(&mut encoder, &transform, 64, empty(), accel_read());
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    transition_buffer(&mut encoder, &indices, 12, empty(), accel_read());
    ray.build(&mut encoder, &blas, &scratch, &desc).unwrap();
    trace_blas(&device, lane, encoder, &blas);
}

#[test]
fn transformed_and_plain_refit_descriptors_are_incompatible() {
    let Some((device, lane)) = setup() else {
        return;
    };
    let ray = device.ray().unwrap();
    let (vertices, indices, transform, replacement, desc) = inputs(&device, false);
    let short = buffer(&device, 44, BufferUsage::ACCEL_BUILD_INPUT);
    let missing_usage = buffer(&device, 64, BufferUsage::COPY_DST);
    assert_eq!(
        ray.sizes(&transformed_desc(&vertices, None, short))
            .unwrap_err(),
        Error::InvalidRange
    );
    assert!(
        ray.sizes(&transformed_desc(&vertices, None, missing_usage))
            .is_err()
    );
    let blas = ray.create_acceleration(&desc).unwrap();
    let sizes = ray.sizes(&desc).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let mut encoder = device.encoder(lane).unwrap();
    initialize(
        &mut encoder,
        &vertices,
        indices.as_ref(),
        &transform,
        &replacement,
    );
    transition_buffer(&mut encoder, &vertices, 36, empty(), accel_read());
    transition_buffer(&mut encoder, &transform, 64, empty(), accel_read());
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    if let Some(indices) = &indices {
        transition_buffer(&mut encoder, indices, 12, empty(), accel_read());
    }
    ray.build(&mut encoder, &blas, &scratch, &desc).unwrap();
    let plain = plain_desc(&vertices, indices);
    transition_buffer(&mut encoder, &replacement, 64, empty(), copy_read());
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &blas,
            before: accel_write_scope(),
            after: accel_read_write_scope(),
        }])
        .unwrap();
    ray.update(&mut encoder, &blas, &scratch, &plain).unwrap();
    submit_rejected(&device, lane, encoder.finish().unwrap(), 892_802);
}

fn run_refit(snapshot_indexed: bool) {
    let Some((device, lane)) = setup() else {
        return;
    };
    let ray = device.ray().unwrap();
    let (vertices, indices, transform, replacement, mut desc) = inputs(&device, snapshot_indexed);
    let mut encoder = device.encoder(lane).unwrap();
    initialize(
        &mut encoder,
        &vertices,
        indices.as_ref(),
        &transform,
        &replacement,
    );
    if let Some(indices) = &indices {
        assert!(ray.supports_index_snapshots());
        transition_buffer(&mut encoder, indices, 12, empty(), copy_read());
        let snapshot = ray
            .snapshot_indices(
                &mut encoder,
                &AccelerationIndices {
                    buffer: indices.clone(),
                    offset: 0,
                    count: 3,
                    format: IndexFormat::Uint32,
                },
            )
            .unwrap();
        desc.input = AccelerationInput::Blas(vec![AccelerationGeometry::SnapshotTriangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            opaque: true,
            indices: snapshot,
            transform: Some((transform.clone(), 16)),
        }]);
    }
    let blas = ray.create_acceleration(&desc).unwrap();
    let sizes = ray.sizes(&desc).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition_buffer(&mut encoder, &vertices, 36, empty(), accel_read());
    transition_buffer(&mut encoder, &transform, 64, empty(), accel_read());
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    ray.build(&mut encoder, &blas, &scratch, &desc).unwrap();

    // The matrix starts at byte 16 (not zero) and moves a locally-origin
    // triangle from x=4 to x=0 through an explicit GPU copy before refit.
    transition_buffer(&mut encoder, &transform, 64, accel_read(), copy_write());
    transition_buffer(&mut encoder, &replacement, 64, empty(), copy_read());
    encoder
        .copy_buffer(&replacement, 0, &transform, 0, 64)
        .unwrap();
    transition_buffer(&mut encoder, &transform, 64, copy_write(), accel_read());
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        accel_write(),
        accel_write(),
    );
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &blas,
            before: accel_write_scope(),
            after: accel_read_write_scope(),
        }])
        .unwrap();
    ray.update(&mut encoder, &blas, &scratch, &desc).unwrap();
    trace_blas(&device, lane, encoder, &blas);
    eprintln!(
        "Vulkan geometry transform at offset 16: hit after refit (snapshot indexed = {snapshot_indexed})"
    );
}

fn trace_blas(
    device: &Device<Vulkan>,
    lane: LaneId,
    mut encoder: CommandEncoder<Vulkan>,
    blas: &AccelerationStructure<Vulkan>,
) {
    let ray = device.ray().unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: blas,
            before: accel_write_scope(),
            after: accel_read_scope(),
        }])
        .unwrap();
    let tlas_desc = tlas_desc(blas);
    let tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let tlas_sizes = ray.sizes(&tlas_desc).unwrap();
    let tlas_scratch = buffer(device, tlas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition_buffer(
        &mut encoder,
        &tlas_scratch,
        tlas_sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    ray.build(&mut encoder, &tlas, &tlas_scratch, &tlas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: accel_write_scope(),
            after: AccessScope {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::ACCEL_READ,
            },
        }])
        .unwrap();
    traversal::query_and_readback(device, lane, encoder, tlas, None, 892_801);
}

fn setup() -> Option<(Device<Vulkan>, LaneId)> {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.ray_query
        || !caps.acceleration_structure_update
        || !caps.acceleration_geometry_transform
    {
        eprintln!("SKIP: Vulkan geometry-transform prerequisites unavailable");
        return None;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    Some((device, lane))
}

fn buffer(device: &Device<Vulkan>, size: u64, usage: BufferUsage) -> Buffer<Vulkan> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage,
            memory: MemoryClass::Device,
        })
        .unwrap()
}

fn inputs(
    device: &Device<Vulkan>,
    indexed: bool,
) -> (
    Buffer<Vulkan>,
    Option<Buffer<Vulkan>>,
    Buffer<Vulkan>,
    Buffer<Vulkan>,
    AccelerationDesc<Vulkan>,
) {
    let vertices = buffer(
        device,
        36,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    );
    let indices = indexed.then(|| {
        buffer(
            device,
            12,
            BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        )
    });
    let transform = buffer(
        device,
        64,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    );
    let replacement = buffer(device, 64, BufferUsage::COPY_SRC | BufferUsage::COPY_DST);
    let desc = transformed_desc(&vertices, indices.as_ref(), transform.clone());
    (vertices, indices, transform, replacement, desc)
}

fn initialize(
    encoder: &mut CommandEncoder<Vulkan>,
    vertices: &Buffer<Vulkan>,
    indices: Option<&Buffer<Vulkan>>,
    transform: &Buffer<Vulkan>,
    replacement: &Buffer<Vulkan>,
) {
    encoder.write_buffer(vertices, 0, &triangle(0.0)).unwrap();
    if let Some(indices) = indices {
        encoder.write_buffer(indices, 0, &index_bytes()).unwrap();
    }
    encoder
        .write_buffer(transform, 0, &matrix_block(4.0))
        .unwrap();
    encoder
        .write_buffer(replacement, 0, &matrix_block(0.0))
        .unwrap();
}

fn transformed_desc(
    vertices: &Buffer<Vulkan>,
    indices: Option<&Buffer<Vulkan>>,
    transform: Buffer<Vulkan>,
) -> AccelerationDesc<Vulkan> {
    AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::TransformedTriangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: indices.map(|buffer| AccelerationIndices {
                buffer: buffer.clone(),
                offset: 0,
                count: 3,
                format: IndexFormat::Uint32,
            }),
            opaque: true,
            transform,
            transform_offset: 16,
        }]),
        fast_trace: true,
        allow_update: true,
    }
}

fn plain_desc(
    vertices: &Buffer<Vulkan>,
    indices: Option<Buffer<Vulkan>>,
) -> AccelerationDesc<Vulkan> {
    AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: indices.map(|buffer| AccelerationIndices {
                buffer,
                offset: 0,
                count: 3,
                format: IndexFormat::Uint32,
            }),
            opaque: true,
        }]),
        fast_trace: true,
        allow_update: true,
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
        allow_update: false,
    }
}

fn triangle(x: f32) -> Vec<u8> {
    [x - 1.0, -1.0, 0.0, x + 1.0, -1.0, 0.0, x, 1.0, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect()
}
fn index_bytes() -> Vec<u8> {
    [0u32, 1, 2]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect()
}
fn matrix_block(x: f32) -> Vec<u8> {
    let mut bytes = vec![0; 16];
    bytes.extend(
        [
            [1.0, 0.0, 0.0, x],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
        .into_iter()
        .flatten()
        .flat_map(f32::to_ne_bytes),
    );
    bytes
}

fn empty() -> BufferUses {
    BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    }
}
fn copy_read() -> BufferUses {
    BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    }
}
fn copy_write() -> BufferUses {
    BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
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
fn accel_write_scope() -> AccessScope {
    AccessScope {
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
fn accel_read_write_scope() -> AccessScope {
    AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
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

fn submit_rejected(
    device: &Device<Vulkan>,
    lane: LaneId,
    work: RecordedWork<Vulkan>,
    ordinal: u64,
) {
    // SAFETY: the plan identifies the recording's device and lane.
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
    assert!(matches!(
        // SAFETY: the recording and all resources belong to this live device.
        // Submission preflight rejects the incompatible geometry shape.
        unsafe {
            device.queue().submit(SubmitPacket {
                plan,
                steps: vec![BoundStep {
                    step,
                    payload: StepPayload::Commands(vec![work]),
                }],
                completion: CompletionRequest::End,
            })
        },
        SubmitOutcome::Rejected {
            error: Error::InvalidState,
            ..
        }
    ));
}
