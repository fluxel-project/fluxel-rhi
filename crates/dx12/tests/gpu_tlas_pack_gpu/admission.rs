//! R19 descriptor and ordered submission admission for GPU-packed TLAS input.

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

use super::support::block;

fn device() -> Option<Device<Dx12>> {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.ray().is_some_and(|ray| ray.supports_gpu_tlas()) {
        eprintln!("SKIP: GPU TLAS records unavailable");
        return None;
    }
    Some(device)
}

fn direct(device: &Device<Dx12>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id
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

fn prepare_inputs(encoder: &mut CommandEncoder<Dx12>, records: &Buffer<Dx12>) {
    encoder.write_buffer(records, 0, &[0; 128]).unwrap();
    transition(
        encoder,
        records,
        128,
        StageMask::COMPUTE,
        AccessMask::SHADER_READ,
    );
}

fn transition(
    encoder: &mut CommandEncoder<Dx12>,
    buffer: &Buffer<Dx12>,
    size: u64,
    stages: StageMask,
    accesses: AccessMask,
) {
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses { stages, accesses },
            },
            ownership: None,
        })])
        .unwrap();
}

pub(super) fn assert_rejected(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) {
    // SAFETY: the plan's only step describes work recorded on this lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 190_802,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: work is bound exactly once to the step for its recording lane.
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

fn blas_input(vertices: &Buffer<Dx12>) -> AccelerationDesc<Dx12> {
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

#[test]
fn pack_rejects_foreign_and_top_level_table_entries_and_reports_cost() {
    let Some(device) = device() else { return };
    let ray = device.ray().unwrap();
    assert_eq!(
        ray.gpu_tlas_pack_cost(65, 2).unwrap(),
        GpuTlasPackCost {
            packed_bytes: 65 * GPU_TLAS_INSTANCE_BYTES,
            address_upload_bytes: 16,
            workgroups: [2, 1, 1],
        }
    );
    assert!(matches!(
        ray.gpu_tlas_pack_cost(0, 2),
        Err(Error::InvalidRange)
    ));
    assert_eq!(
        ray.gpu_tlas_pack_cost(1, 0).unwrap(),
        GpuTlasPackCost {
            packed_bytes: GPU_TLAS_INSTANCE_BYTES,
            address_upload_bytes: 0,
            workgroups: [1, 1, 1],
        }
    );

    let records = buffer(&device, 128, BufferUsage::STORAGE);
    let non_storage = buffer(&device, 128, BufferUsage::COPY_DST);
    for (records, offset, count, error) in [
        (&records, 4, 1, Error::InvalidRange),
        (&records, 16, 2, Error::InvalidRange),
        (
            &non_storage,
            0,
            1,
            Error::Unsupported("DX12 GPU TLAS records require STORAGE usage"),
        ),
    ] {
        let mut encoder = device.encoder(direct(&device)).unwrap();
        assert_eq!(
            ray.pack_tlas_instances(
                &mut encoder,
                GpuTlasPackDesc {
                    records,
                    offset,
                    count,
                    blas: &[],
                }
            )
            .err(),
            Some(error)
        );
    }
    let other = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let vertices = buffer(&other, 36, BufferUsage::ACCEL_BUILD_INPUT);
    let foreign = other
        .ray()
        .unwrap()
        .create_acceleration(&blas_input(&vertices))
        .unwrap();
    let tlas = ray
        .create_gpu_tlas(GpuTlasLayout {
            count: 1,
            fast_trace: true,
            allow_update: false,
        })
        .unwrap();
    for (entry, error) in [(foreign, Error::WrongDevice), (tlas, Error::InvalidState)] {
        let mut encoder = device.encoder(direct(&device)).unwrap();
        assert_eq!(
            ray.pack_tlas_instances(
                &mut encoder,
                GpuTlasPackDesc {
                    records: &records,
                    offset: 0,
                    count: 1,
                    blas: &[entry],
                }
            )
            .err(),
            Some(error)
        );
    }
}

#[test]
fn submit_rejects_an_unbuilt_blas_in_the_pack_table() {
    let Some(device) = device() else { return };
    let ray = device.ray().unwrap();
    let lane = direct(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let records = buffer(&device, 128, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    prepare_inputs(&mut encoder, &records);
    let vertices = buffer(&device, 36, BufferUsage::ACCEL_BUILD_INPUT);
    let unbuilt = ray.create_acceleration(&blas_input(&vertices)).unwrap();
    let layout = GpuTlasLayout {
        count: 1,
        fast_trace: true,
        allow_update: false,
    };
    let sizes = ray.gpu_tlas_sizes(layout).unwrap();
    let tlas = ray.create_gpu_tlas(layout).unwrap();
    let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition(
        &mut encoder,
        &scratch,
        sizes.scratch_bytes,
        StageMask::ACCELERATION,
        AccessMask::ACCEL_WRITE,
    );
    let packed = ray
        .pack_tlas_instances(
            &mut encoder,
            GpuTlasPackDesc {
                records: &records,
                offset: 0,
                count: layout.count,
                blas: &[unbuilt],
            },
        )
        .unwrap();
    ray.build(
        &mut encoder,
        &tlas,
        &scratch,
        &AccelerationDesc {
            input: AccelerationInput::PackedTlas(packed),
            fast_trace: layout.fast_trace,
            allow_update: layout.allow_update,
        },
    )
    .unwrap();
    assert_rejected(&device, lane, encoder.finish().unwrap());
}

#[test]
fn submit_rejects_refits_that_change_packed_count_or_table_nullness() {
    for change_table in [false, true] {
        let Some(device) = device() else { return };
        if !device.capabilities().acceleration_structure_update {
            eprintln!("SKIP: acceleration structure update unavailable");
            return;
        }
        let ray = device.ray().unwrap();
        let lane = direct(&device);
        let mut encoder = device.encoder(lane).unwrap();
        let records = buffer(&device, 128, BufferUsage::STORAGE | BufferUsage::COPY_DST);
        prepare_inputs(&mut encoder, &records);
        let mut replacement_table = Vec::new();
        if change_table {
            let vertices = buffer(
                &device,
                36,
                BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
            );
            let triangle = [-1.0f32, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0];
            let bytes: Vec<_> = triangle.into_iter().flat_map(f32::to_ne_bytes).collect();
            encoder.write_buffer(&vertices, 0, &bytes).unwrap();
            transition(
                &mut encoder,
                &vertices,
                36,
                StageMask::ACCELERATION,
                AccessMask::ACCEL_READ,
            );
            let desc = blas_input(&vertices);
            let blas = ray.create_acceleration(&desc).unwrap();
            let sizes = ray.sizes(&desc).unwrap();
            let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
            transition(
                &mut encoder,
                &scratch,
                sizes.scratch_bytes,
                StageMask::ACCELERATION,
                AccessMask::ACCEL_WRITE,
            );
            ray.build(&mut encoder, &blas, &scratch, &desc).unwrap();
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
            replacement_table.push(blas);
        }
        let layout = GpuTlasLayout {
            count: 2,
            fast_trace: true,
            allow_update: true,
        };
        let sizes = ray.gpu_tlas_sizes(layout).unwrap();
        let tlas = ray.create_gpu_tlas(layout).unwrap();
        let scratch = buffer(&device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
        transition(
            &mut encoder,
            &scratch,
            sizes.scratch_bytes,
            StageMask::ACCELERATION,
            AccessMask::ACCEL_WRITE,
        );
        let mut pack = |count, blas: &[AccelerationStructure<Dx12>]| {
            let packed = ray
                .pack_tlas_instances(
                    &mut encoder,
                    GpuTlasPackDesc {
                        records: &records,
                        offset: 0,
                        count,
                        blas,
                    },
                )
                .unwrap();
            AccelerationDesc {
                input: AccelerationInput::PackedTlas(packed),
                fast_trace: true,
                allow_update: true,
            }
        };
        let initial = pack(2, &[]);
        let replacement = pack(if change_table { 2 } else { 1 }, &replacement_table);
        ray.build(&mut encoder, &tlas, &scratch, &initial).unwrap();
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
        ray.update(&mut encoder, &tlas, &scratch, &replacement)
            .unwrap();
        assert_rejected(&device, lane, encoder.finish().unwrap());
    }
}
