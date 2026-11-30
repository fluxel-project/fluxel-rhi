//! GPU-produced TLAS records preserve table selection, invalid-record masking, and refit.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

#[path = "gpu_tlas_pack_gpu/admission.rs"]
mod admission;
#[path = "gpu_tlas_pack_gpu/clone_blas.rs"]
mod clone_blas;
#[path = "gpu_tlas_pack_gpu/clone_tlas.rs"]
mod clone_tlas;
#[path = "gpu_tlas_pack_gpu/compaction.rs"]
mod compaction;
#[path = "gpu_tlas_pack_gpu/geometry_formats.rs"]
mod geometry_formats;
#[path = "gpu_tlas_pack_gpu/producer.rs"]
mod producer;
#[path = "gpu_tlas_pack_gpu/refit.rs"]
mod refit;
#[path = "gpu_tlas_pack_gpu/size_output.rs"]
mod size_output;
#[path = "gpu_tlas_pack_gpu/submission.rs"]
mod submission;
#[path = "support/mod.rs"]
mod support;
#[path = "gpu_tlas_pack_gpu/traversal.rs"]
mod traversal;

use support::block;

const NO_BUFFER_ACCESS: BufferUses = BufferUses {
    stages: StageMask::EMPTY,
    accesses: AccessMask::EMPTY,
};

#[test]
fn gpu_tlas_pack_selects_blas_masks_invalid_records_and_refits() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query
        || !device.capabilities().acceleration_structure_update
        || !device.ray().unwrap().supports_gpu_tlas()
    {
        eprintln!("SKIP: ray-query GPU TLAS packing or update unavailable");
        return;
    }
    run(&device);
}

#[test]
fn gpu_tlas_pack_empty_blas_table_is_a_null_instance() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query || !device.ray().unwrap().supports_gpu_tlas() {
        eprintln!("SKIP: ray-query GPU TLAS packing unavailable");
        return;
    }
    run_empty(&device);
}

#[test]
fn gpu_tlas_pack_waits_for_compute_producer_before_direct_build() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query || !device.ray().unwrap().supports_gpu_tlas() {
        eprintln!("SKIP: ray-query GPU TLAS packing unavailable");
        return;
    }
    let Some(compute) = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
        .map(|lane| lane.id)
    else {
        eprintln!("SKIP: DX12 compute queue unavailable");
        return;
    };
    let ray = device.ray().unwrap();
    let direct = graphics_lane(&device);
    let mut consumer = device.encoder(direct).unwrap();
    let (blas0, scratch0) = blas(&device, &ray, &mut consumer, 0.);
    let (blas1, scratch1) = blas(&device, &ray, &mut consumer, 1.5);
    let records = producer::records(&device);
    let mut producer_encoder = device.encoder(compute).unwrap();
    to_compute_write(
        &mut producer_encoder,
        &records,
        256,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
    );
    producer::write(
        &device,
        &mut producer_encoder,
        &records,
        producer::Phase::Initial,
    );
    handoff(
        &mut producer_encoder,
        &records,
        OwnershipTransfer::Release {
            from: compute,
            to: direct,
        },
    );
    let producer_work = producer_encoder.finish().unwrap();
    handoff(
        &mut consumer,
        &records,
        OwnershipTransfer::Acquire {
            from: compute,
            to: direct,
        },
    );
    let layout = GpuTlasLayout {
        count: 4,
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_gpu_tlas(layout).unwrap();
    let sizes = ray.gpu_tlas_sizes(layout).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    to_accel_write(
        &mut consumer,
        &scratch,
        sizes.scratch_bytes,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
    );
    let table = [blas0.clone(), blas1.clone()];
    let packed = ray
        .pack_tlas_instances(
            &mut consumer,
            GpuTlasPackDesc {
                records: &records,
                offset: 0,
                count: 4,
                blas: &table,
            },
        )
        .unwrap();
    let desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(packed),
        fast_trace: true,
        allow_update: false,
    };
    ray.build(&mut consumer, &tlas, &scratch, &desc).unwrap();
    consumer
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
    drop((
        blas0, blas1, scratch0, scratch1, scratch, records, table, desc,
    ));
    traversal::query_wait(
        &device,
        direct,
        consumer,
        tlas,
        compute,
        producer_work,
        &[
            [255, 0, 0, 255],
            [0, 0, 255, 255],
            [0, 255, 0, 255],
            [0, 255, 0, 255],
            [0, 255, 0, 255],
            [0, 255, 0, 255],
        ],
    );
}

fn run(device: &Device<Dx12>) {
    let ray = device.ray().unwrap();
    let lane = graphics_lane(device);
    let mut encoder = device.encoder(lane).unwrap();
    let (blas0, scratch0) = blas(device, &ray, &mut encoder, 0.0);
    // The second local triangle is deliberately offset. Its refitted hit at
    // x=3.5 distinguishes table index one from an accidental BLAS-zero use.
    let (blas1, scratch1) = blas(device, &ray, &mut encoder, 1.5);
    let records = producer::records(device);
    to_compute_write(&mut encoder, &records, 256, NO_BUFFER_ACCESS);
    producer::write(device, &mut encoder, &records, producer::Phase::Initial);
    to_compute_read(
        &mut encoder,
        &records,
        256,
        BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_WRITE,
        },
    );
    let layout = GpuTlasLayout {
        count: 4,
        fast_trace: true,
        allow_update: true,
    };
    let tlas = ray.create_gpu_tlas(layout).unwrap();
    let sizes = ray.gpu_tlas_sizes(layout).unwrap();
    let scratch = buffer(device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    to_accel_write(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
    );
    let table = [blas0.clone(), blas1.clone()];
    let packed = ray
        .pack_tlas_instances(
            &mut encoder,
            GpuTlasPackDesc {
                records: &records,
                offset: 0,
                count: 4,
                blas: &table,
            },
        )
        .unwrap();
    let desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(packed),
        fast_trace: true,
        allow_update: true,
    };
    ray.build(&mut encoder, &tlas, &scratch, &desc).unwrap();
    to_compute_write(
        &mut encoder,
        &records,
        256,
        BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_READ,
        },
    );
    producer::write(device, &mut encoder, &records, producer::Phase::Refit);
    to_compute_read(
        &mut encoder,
        &records,
        256,
        BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_WRITE,
        },
    );
    let packed = ray
        .pack_tlas_instances(
            &mut encoder,
            GpuTlasPackDesc {
                records: &records,
                offset: 0,
                count: 4,
                blas: &table,
            },
        )
        .unwrap();
    let desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(packed),
        fast_trace: true,
        allow_update: true,
    };
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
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
    to_accel_write(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        BufferUses {
            stages: StageMask::ACCELERATION,
            accesses: AccessMask::ACCEL_WRITE,
        },
    );
    ray.update(&mut encoder, &tlas, &scratch, &desc).unwrap();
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
    drop((
        blas0, blas1, scratch0, scratch1, scratch, records, table, desc,
    ));
    traversal::query(
        device,
        lane,
        encoder,
        tlas,
        &[
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 255, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [0, 255, 0, 255],
        ],
    );
}

fn run_empty(device: &Device<Dx12>) {
    let ray = device.ray().unwrap();
    let lane = graphics_lane(device);
    let mut encoder = device.encoder(lane).unwrap();
    let records = producer::records(device);
    to_compute_write(&mut encoder, &records, 256, NO_BUFFER_ACCESS);
    producer::write(device, &mut encoder, &records, producer::Phase::Empty);
    to_compute_read(
        &mut encoder,
        &records,
        256,
        BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_WRITE,
        },
    );
    let layout = GpuTlasLayout {
        count: 1,
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_gpu_tlas(layout).unwrap();
    let sizes = ray.gpu_tlas_sizes(layout).unwrap();
    let scratch = buffer(device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    to_accel_write(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
    );
    let packed = ray
        .pack_tlas_instances(
            &mut encoder,
            GpuTlasPackDesc {
                records: &records,
                offset: 0,
                count: 1,
                blas: &[],
            },
        )
        .unwrap();
    let desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(packed),
        fast_trace: true,
        allow_update: false,
    };
    ray.build(&mut encoder, &tlas, &scratch, &desc).unwrap();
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
    drop((records, scratch, desc));
    traversal::query(device, lane, encoder, tlas, &[[0, 255, 0, 255]; 6]);
}

fn blas(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    x: f32,
) -> (AccelerationStructure<Dx12>, Buffer<Dx12>) {
    let vertices = buffer(
        device,
        36,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    );
    encoder
        .write_buffer(
            &vertices,
            0,
            &[x - 1.0, -1.0, 0.0, x + 1.0, -1.0, 0.0, x, 1.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    to_accel_read(
        encoder,
        &vertices,
        36,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
    );
    let desc = AccelerationDesc {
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
    };
    let blas = ray.create_acceleration(&desc).unwrap();
    let sizes = ray.sizes(&desc).unwrap();
    let scratch = buffer(device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    to_accel_write(
        encoder,
        &scratch,
        sizes.scratch_bytes,
        BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        },
    );
    ray.build(encoder, &blas, &scratch, &desc).unwrap();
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
    drop((vertices, desc));
    (blas, scratch)
}

fn buffer(device: &Device<Dx12>, size: u64, usage: BufferUsage) -> Buffer<Dx12> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage,
            memory: MemoryClass::Device,
        })
        .unwrap()
}
fn graphics_lane(device: &Device<Dx12>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id
}
fn transition(
    encoder: &mut CommandEncoder<Dx12>,
    buffer: &Buffer<Dx12>,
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
fn to_accel_read(e: &mut CommandEncoder<Dx12>, b: &Buffer<Dx12>, n: u64, f: BufferUses) {
    transition(
        e,
        b,
        n,
        f,
        BufferUses {
            stages: StageMask::ACCELERATION,
            accesses: AccessMask::ACCEL_READ,
        },
    );
}
fn to_accel_write(e: &mut CommandEncoder<Dx12>, b: &Buffer<Dx12>, n: u64, f: BufferUses) {
    transition(
        e,
        b,
        n,
        f,
        BufferUses {
            stages: StageMask::ACCELERATION,
            accesses: AccessMask::ACCEL_WRITE,
        },
    );
}
fn to_compute_write(e: &mut CommandEncoder<Dx12>, b: &Buffer<Dx12>, n: u64, f: BufferUses) {
    transition(
        e,
        b,
        n,
        f,
        BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_WRITE,
        },
    );
}
fn to_compute_read(e: &mut CommandEncoder<Dx12>, b: &Buffer<Dx12>, n: u64, f: BufferUses) {
    transition(
        e,
        b,
        n,
        f,
        BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_READ,
        },
    );
}
fn handoff(e: &mut CommandEncoder<Dx12>, b: &Buffer<Dx12>, ownership: OwnershipTransfer) {
    e.transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer: b,
            range: 0..256,
        },
        usage: StateTransition {
            from: BufferUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_WRITE,
            },
            to: BufferUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_READ,
            },
        },
        ownership: Some(ownership),
    })])
    .unwrap();
}
