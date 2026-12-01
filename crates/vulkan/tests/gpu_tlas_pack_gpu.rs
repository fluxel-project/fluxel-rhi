//! Real Vulkan GPU-produced TLAS packing with typed BLAS-table selection.
#![cfg(feature = "hardware-tests")]

#[path = "support/mod.rs"]
mod support;
#[path = "index_snapshot_refit_gpu/traversal.rs"]
mod traversal;

use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::{Vulkan, VulkanInstance};
use std::sync::Arc;
use support::block;

#[path = "gpu_tlas_pack_gpu/fixture.rs"]
mod fixture;
use fixture::*;

#[test]
fn gpu_tlas_pack_output_crosses_to_the_build_queue() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let Some(ray) = ray_domain(&device, true) else {
        return;
    };
    if !device.capabilities().acceleration_queue_ownership {
        eprintln!("SKIP: Vulkan GPU packing on distinct queue families unavailable");
        return;
    }
    let graphics = graphics_lane(&device);
    let compute = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
        .expect("an independent compute queue")
        .id;
    let mut consumer = device.encoder(graphics).unwrap();
    let (blas, blas_scratch) = blas(&device, &ray, &mut consumer, 0.0);
    let records = buffer(&device, RECORD_BYTES, BufferUsage::STORAGE);
    let mut producer = device.encoder(compute).unwrap();
    write_records(&device, &mut producer, &records);
    transition_buffer(
        &mut producer,
        &records,
        RECORD_BYTES,
        compute_write(),
        compute_read(),
    );
    let table = [blas.clone(), blas.clone()];
    assert_eq!(
        ray.gpu_tlas_pack_cost(1, 2).unwrap(),
        GpuTlasPackCost {
            packed_bytes: 64,
            address_upload_bytes: 16,
            workgroups: [1, 1, 1]
        }
    );
    let packed = ray
        .pack_tlas_instances(
            &mut producer,
            GpuTlasPackDesc {
                records: &records,
                offset: RECORD_PREFIX,
                count: 1,
                blas: &table,
            },
        )
        .unwrap();
    let layout = GpuTlasLayout {
        count: 1,
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_gpu_tlas(layout).unwrap();
    let sizes = ray.gpu_tlas_sizes(layout).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition_buffer(
        &mut consumer,
        &scratch,
        sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    let desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(packed),
        fast_trace: true,
        allow_update: false,
    };
    ray.build(&mut consumer, &tlas, &scratch, &desc).unwrap();
    consumer
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: accel_write_scope(),
            after: compute_read_scope(),
        }])
        .unwrap();
    let producer = producer.finish().unwrap();
    drop((blas, blas_scratch, records, table, desc, scratch));
    traversal::query_and_readback(
        &device,
        graphics,
        consumer,
        tlas,
        Some((
            compute,
            producer,
            AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_READ,
            },
        )),
        894_100,
    );
}

#[test]
fn gpu_tlas_pack_selects_the_typed_blas_and_excludes_invalid_gpu_records() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let Some(ray) = ray_domain(&device, true) else {
        return;
    };
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let (blas0, scratch0) = blas(&device, &ray, &mut encoder, 5.0);
    let (blas1, scratch1) = blas(&device, &ray, &mut encoder, 0.0);
    let records = buffer(&device, RECORD_BYTES, BufferUsage::STORAGE);
    write_records(&device, &mut encoder, &records);
    transition_buffer(
        &mut encoder,
        &records,
        RECORD_BYTES,
        compute_write(),
        compute_read(),
    );
    let table = [blas0.clone(), blas1.clone()];
    let centered_table = [blas1.clone(), blas1.clone()];
    let mut tlases = Vec::new();
    for index in 0..RECORD_COUNT {
        let layout = GpuTlasLayout {
            count: 1,
            fast_trace: true,
            allow_update: false,
        };
        let tlas = ray.create_gpu_tlas(layout).unwrap();
        let sizes = ray.gpu_tlas_sizes(layout).unwrap();
        let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
        transition_buffer(
            &mut encoder,
            &scratch,
            sizes.scratch_bytes,
            empty(),
            accel_write(),
        );
        let packed = ray
            .pack_tlas_instances(
                &mut encoder,
                GpuTlasPackDesc {
                    records: &records,
                    offset: RECORD_PREFIX + index * GPU_TLAS_INSTANCE_BYTES,
                    count: 1,
                    blas: if index == 0 { &table } else { &centered_table },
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
                before: accel_write_scope(),
                after: compute_read_scope(),
            }])
            .unwrap();
        tlases.push((tlas, scratch, desc));
    }
    let point = submit(&device, lane, encoder, 894_001);
    block(device.wait_completion(&point)).unwrap();
    drop((
        blas0,
        blas1,
        scratch0,
        scratch1,
        records,
        table,
        centered_table,
    ));
    // Only record zero selects a traversable instance. Every other record's
    // table contains a central triangle, so it cannot miss by choosing slot 0.
    for (index, (tlas, scratch, desc)) in tlases.into_iter().enumerate() {
        drop((scratch, desc));
        let expected = if index == 0 {
            [255, 0, 0, 255]
        } else {
            [0, 255, 0, 255]
        };
        query(&device, lane, tlas, 894_002 + index as u64, expected);
    }
}

#[test]
fn gpu_tlas_pack_refit_reuses_an_accepted_nonempty_table() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    let Some(ray) = ray_domain(&device, true) else {
        return;
    };
    if !caps.acceleration_structure_update {
        eprintln!("SKIP: Vulkan acceleration structure update unavailable");
        return;
    }
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let (blas, blas_scratch) = blas(&device, &ray, &mut encoder, 0.0);
    let records = buffer(&device, RECORD_BYTES, BufferUsage::STORAGE);
    write_records(&device, &mut encoder, &records);
    transition_buffer(
        &mut encoder,
        &records,
        RECORD_BYTES,
        compute_write(),
        compute_read(),
    );
    let table = [blas.clone(), blas.clone()];
    let layout = GpuTlasLayout {
        count: 1,
        fast_trace: true,
        allow_update: true,
    };
    let tlas = ray.create_gpu_tlas(layout).unwrap();
    let sizes = ray.gpu_tlas_sizes(layout).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    let pack = |encoder: &mut CommandEncoder<Vulkan>, index| {
        ray.pack_tlas_instances(
            encoder,
            GpuTlasPackDesc {
                records: &records,
                offset: RECORD_PREFIX + index * GPU_TLAS_INSTANCE_BYTES,
                count: 1,
                blas: &table,
            },
        )
        .unwrap()
    };
    let desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(pack(&mut encoder, 1)),
        fast_trace: true,
        allow_update: true,
    };
    ray.build(&mut encoder, &tlas, &scratch, &desc).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: accel_write_scope(),
            after: compute_read_scope(),
        }])
        .unwrap();
    let point = submit(&device, lane, encoder, 894_010);
    block(device.wait_completion(&point)).unwrap();
    query(&device, lane, tlas.clone(), 894_011, [0, 255, 0, 255]);

    let mut pack_encoder = device.encoder(lane).unwrap();
    let repacked = pack(&mut pack_encoder, 0);
    let point = submit(&device, lane, pack_encoder, 894_014);
    block(device.wait_completion(&point)).unwrap();
    let prepare_refit = || {
        let mut encoder = device.encoder(lane).unwrap();
        encoder
            .transition_resources(&[ResourceTransition::Acceleration {
                target: &tlas,
                before: compute_read_scope(),
                after: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
                },
            }])
            .unwrap();
        transition_buffer(
            &mut encoder,
            &scratch,
            sizes.scratch_bytes,
            accel_write(),
            accel_write(),
        );
        encoder
    };
    let mut encoder = prepare_refit();
    let update_desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(repacked),
        fast_trace: true,
        allow_update: true,
    };
    ray.update(&mut encoder, &tlas, &scratch, &update_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: accel_write_scope(),
            after: compute_read_scope(),
        }])
        .unwrap();
    let point = submit(&device, lane, encoder, 894_012);
    block(device.wait_completion(&point)).unwrap();
    query(&device, lane, tlas.clone(), 894_013, [255, 0, 0, 255]);

    let mut encoder = prepare_refit();
    let cpu_desc = AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            transform: [
                [1.0, 0.0, 0.0, 4.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            mask: 255,
            custom_index: 0,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::NONE,
        }]),
        fast_trace: true,
        allow_update: true,
    };
    ray.update(&mut encoder, &tlas, &scratch, &cpu_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: accel_write_scope(),
            after: compute_read_scope(),
        }])
        .unwrap();
    let point = submit(&device, lane, encoder, 894_015);
    block(device.wait_completion(&point)).unwrap();
    drop((
        blas,
        blas_scratch,
        records,
        table,
        scratch,
        desc,
        update_desc,
        cpu_desc,
    ));
    query(&device, lane, tlas, 894_016, [0, 255, 0, 255]);
}

#[test]
fn build_rejects_a_pack_from_a_dropped_recording() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let Some(ray) = ray_domain(&device, false) else {
        return;
    };
    let lane = graphics_lane(&device);
    let records = buffer(&device, GPU_TLAS_INSTANCE_BYTES, BufferUsage::STORAGE);
    let layout = GpuTlasLayout {
        count: 1,
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_gpu_tlas(layout).unwrap();
    let sizes = ray.gpu_tlas_sizes(layout).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let packed = {
        let mut abandoned = device.encoder(lane).unwrap();
        transition_buffer(&mut abandoned, &records, 64, empty(), compute_read());
        ray.pack_tlas_instances(
            &mut abandoned,
            GpuTlasPackDesc {
                records: &records,
                offset: 0,
                count: 1,
                blas: &[],
            },
        )
        .unwrap()
    };
    let desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(packed),
        fast_trace: true,
        allow_update: false,
    };
    let mut encoder = device.encoder(lane).unwrap();
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    ray.build(&mut encoder, &tlas, &scratch, &desc).unwrap();
    assert!(matches!(
        submit_outcome(&device, lane, encoder, 894_020),
        SubmitOutcome::Rejected {
            error: Error::InvalidState,
            ..
        }
    ));
}

#[test]
fn build_rejects_an_unbuilt_blas_in_the_packed_table() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let Some(ray) = ray_domain(&device, false) else {
        return;
    };
    let lane = graphics_lane(&device);
    let records = buffer(
        &device,
        GPU_TLAS_INSTANCE_BYTES,
        BufferUsage::STORAGE | BufferUsage::ACCEL_BUILD_INPUT,
    );
    let unbuilt = ray
        .create_acceleration(&AccelerationDesc {
            input: AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
                vertices: records.clone(),
                vertex_offset: 0,
                vertex_count: 3,
                vertex_format: VertexFormat::Float32(3),
                stride: 12,
                indices: None,
                opaque: true,
            }]),
            fast_trace: true,
            allow_update: false,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let packed = ray
        .pack_tlas_instances(
            &mut encoder,
            GpuTlasPackDesc {
                records: &records,
                offset: 0,
                count: 1,
                blas: &[unbuilt],
            },
        )
        .unwrap();
    let desc = AccelerationDesc {
        input: AccelerationInput::PackedTlas(packed),
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_acceleration(&desc).unwrap();
    let sizes = ray.sizes(&desc).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    ray.build(&mut encoder, &tlas, &scratch, &desc).unwrap();
    assert!(matches!(
        submit_outcome(&device, lane, encoder, 894_021),
        SubmitOutcome::Rejected {
            error: Error::InvalidState,
            ..
        }
    ));
}

#[test]
fn gpu_tlas_pack_empty_table_builds_a_null_instance() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let Some(ray) = ray_domain(&device, true) else {
        return;
    };
    let lane = graphics_lane(&device);
    let records = buffer(&device, GPU_TLAS_INSTANCE_BYTES, BufferUsage::STORAGE);
    let layout = GpuTlasLayout {
        count: 1,
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_gpu_tlas(layout).unwrap();
    let sizes = ray.gpu_tlas_sizes(layout).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let mut encoder = device.encoder(lane).unwrap();
    transition_buffer(&mut encoder, &records, 64, empty(), compute_read());
    transition_buffer(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        empty(),
        accel_write(),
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
            before: accel_write_scope(),
            after: compute_read_scope(),
        }])
        .unwrap();
    let point = submit(&device, lane, encoder, 894_030);
    block(device.wait_completion(&point)).unwrap();
    drop((records, scratch, desc));
    query(&device, lane, tlas, 894_031, [0, 255, 0, 255]);
}
