//! Compaction tickets require a successful terminal completion marker.

use super::*;

fn compactable_blas(
    device: &Device<Vulkan>,
    ray: &RayDomain<'_, Vulkan>,
) -> (
    Buffer<Vulkan>,
    AccelerationDesc<Vulkan>,
    AccelerationStructure<Vulkan>,
    Buffer<Vulkan>,
) {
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
    let source = ray.create_compactable_acceleration(&desc).unwrap();
    let bounds = ray.compactable_sizes(&desc).unwrap();
    let scratch = buffer(bounds.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    (vertices, desc, source, scratch)
}

fn record_compactable_blas(
    device: &Device<Vulkan>,
    ray: &RayDomain<'_, Vulkan>,
    lane: LaneId,
) -> (CommandEncoder<Vulkan>, AccelerationCompactionTicket<Vulkan>) {
    let (vertices, desc, source, scratch) = compactable_blas(device, ray);
    let scratch_size = ray.compactable_sizes(&desc).unwrap().scratch_bytes;
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(
            &vertices,
            0,
            &[-1.0f32, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    encoder
        .transition_resources(&[
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &vertices,
                    range: 0..36,
                },
                usage: StateTransition {
                    from: empty,
                    to: BufferUses {
                        stages: StageMask::ACCELERATION,
                        accesses: AccessMask::ACCEL_READ,
                    },
                },
                ownership: None,
            }),
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &scratch,
                    range: 0..scratch_size,
                },
                usage: StateTransition {
                    from: empty,
                    to: BufferUses {
                        stages: StageMask::ACCELERATION,
                        accesses: AccessMask::ACCEL_WRITE,
                    },
                },
                ownership: None,
            }),
        ])
        .unwrap();
    let ticket = ray
        .build_for_compaction(&mut encoder, &source, &scratch, &desc)
        .unwrap();
    (encoder, ticket)
}

fn submit_single(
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
    let step = plan.step(0);
    // SAFETY: the completed recording belongs to the plan's graphics lane.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    match outcome {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        SubmitOutcome::Rejected { error, .. }
        | SubmitOutcome::PartiallyAccepted { error, .. }
        | SubmitOutcome::Indeterminate { error, .. } => {
            panic!("recovery compaction submission was not accepted: {error:?}")
        }
    }
}

#[test]
fn terminal_marker_failure_cannot_publish_compaction_size_and_later_build_recovers() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.acceleration_compaction || !caps.acceleration_compaction_size {
        eprintln!("SKIP: Vulkan acceleration compaction unavailable");
        return;
    }
    let Some(mut gate) = hold_compute_queue(&device) else {
        eprintln!("SKIP: Vulkan independent timeline compute queue unavailable");
        return;
    };
    let graphics = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let Some(compute) = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
        .map(|lane| lane.id)
    else {
        eprintln!("SKIP: Vulkan exposes no independent compute lane");
        return;
    };
    let ray = device.ray().expect("compaction capability has ray domain");
    let (encoder, ticket) = record_compactable_blas(&device, &ray, graphics);
    assert_eq!(ray.compacted_size(&ticket).unwrap(), None);
    let compute_work = device.encoder(compute).unwrap().finish().unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 74_104,
            },
            Arc::from([
                StepDesc {
                    lane: graphics,
                    kind: StepKind::Commands,
                    waits: vec![],
                },
                StepDesc {
                    lane: compute,
                    kind: StepKind::Commands,
                    waits: vec![],
                },
            ]),
        )
    };
    super::inject_terminal_submit_failure();
    // SAFETY: both finished recordings belong to their matching packet lanes.
    let outcome = unsafe {
        device.multi_queue().unwrap().submit(MultiQueuePacket {
            work: SubmitPacket {
                plan: plan.clone(),
                steps: vec![
                    BoundStep {
                        step: plan.step(0),
                        payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
                    },
                    BoundStep {
                        step: plan.step(1),
                        payload: StepPayload::Commands(vec![compute_work]),
                    },
                ],
                completion: CompletionRequest::None,
            },
            signals: vec![],
            waits: vec![],
        })
    };
    assert!(matches!(
        outcome,
        MultiQueueSubmitOutcome::Indeterminate { .. }
    ));
    // The graphics build was handed to Vulkan before the injected terminal
    // marker failure, but no marker sealed the measurement's completion proof.
    assert_eq!(ray.compacted_size(&ticket).unwrap(), None);
    drop(outcome);
    gate.release();
    block(device.wait_idle()).unwrap();

    let (encoder, recovered) = record_compactable_blas(&device, &ray, graphics);
    let point = submit_single(&device, graphics, encoder, 74_105);
    block(device.wait_completion(&point)).unwrap();
    let size = ray
        .compacted_size(&recovered)
        .unwrap()
        .expect("successful terminal marker publishes recovery size");
    assert!(size > 0);
}
