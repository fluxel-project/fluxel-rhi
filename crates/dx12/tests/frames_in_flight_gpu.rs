//! Bounded cached-plan execution with three live DX12 frames.
//!
//! This is deliberately an RHI-level RenderGraph-shaped workload.  It keeps
//! one compiled topology, submits three independently recorded frames before
//! observing completion, and retains each frame's recyclable resources until
//! the precise completion point that covers its readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::{sync::Arc, time::Instant};

#[path = "support/mod.rs"]
mod support;
use support::block;

const FRAMES: usize = 3;

/// Renderer-owned retirement record.  The ticket may only be mapped with the
/// completion point stored beside the resource that produced it.
struct RetiredFrame {
    value: u32,
    resource: Buffer<Dx12>,
    value_ticket: ReadbackTicket<Dx12>,
    timestamp_ticket: ReadbackTicket<Dx12>,
    completion: CompletionPoint<Dx12>,
    cpu_submit_ns: u128,
}

fn cached_plan(device: DeviceId, lane: LaneId) -> SubmissionPlan<Dx12> {
    // SAFETY: every cloned execution binds one freshly recorded command list
    // for this sole graphics-lane command step.  The topology has no external
    // dependencies and remains valid for all frames on this device.
    unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device,
                ordinal: 998_410,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    }
}

#[test]
fn cached_plan_keeps_three_frames_live_until_their_own_completion() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    let queries = device
        .queries(QueryKind::Timestamp)
        .expect("DX12 timestamp domain");
    let frequency = queries
        .timestamp_frequency(lane)
        .expect("DX12 graphics timestamp frequency");
    let timestamps = queries
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: (FRAMES * 2) as u32,
        })
        .unwrap();
    let plan = cached_plan(device.id(), lane);
    let mut retired = Vec::with_capacity(FRAMES);

    for frame in 0..FRAMES {
        let resource = device
            .create_buffer(&BufferDesc {
                label: Some(format!("frames-in-flight value {frame}")),
                size: 4,
                usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                memory: MemoryClass::Device,
            })
            .unwrap();
        let timestamps_dst = device
            .create_buffer(&BufferDesc {
                label: Some(format!("frames-in-flight timestamps {frame}")),
                size: 16,
                usage: BufferUsage::QUERY_RESOLVE | BufferUsage::MAP_READ,
                memory: MemoryClass::Readback,
            })
            .unwrap();
        let value = 0xC0DE_0000 | frame as u32;
        let mut encoder = device.encoder(lane).unwrap();
        let slots = (frame as u32 * 2)..(frame as u32 * 2 + 2);
        queries
            .timestamp(&mut encoder, &timestamps, slots.start)
            .unwrap();
        encoder
            .write_buffer(&resource, 0, &value.to_le_bytes())
            .unwrap();
        queries
            .timestamp(&mut encoder, &timestamps, slots.start + 1)
            .unwrap();
        queries
            .resolve(&mut encoder, &timestamps, slots, &timestamps_dst, 0)
            .unwrap();
        // `write_buffer` returns the resource to COMMON.  The readback copy is
        // an explicit later use, so make its COPY_SRC state visible instead of
        // relying on the upload helper's private transition sequence.
        encoder
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &resource,
                    range: 0..4,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: BufferUses {
                        stages: StageMask::COPY,
                        accesses: AccessMask::COPY_READ,
                    },
                },
                ownership: None,
            })])
            .unwrap();
        let value_ticket = encoder.readback_buffer(&resource, 0..4).unwrap();
        let timestamp_ticket = encoder.readback_buffer(&timestamps_dst, 0..16).unwrap();
        let work = encoder.finish().unwrap();

        // Clone shares the immutable compiled topology.  Each packet owns its
        // one-shot work and returns a distinct submission completion boundary.
        let execution = plan.clone();
        let step = execution.step(0);
        let submit_started = Instant::now();
        let outcome = unsafe {
            device.queue().submit(SubmitPacket {
                plan: execution,
                steps: vec![BoundStep {
                    step,
                    payload: StepPayload::Commands(vec![work]),
                }],
                completion: CompletionRequest::End,
            })
        };
        let cpu_submit_ns = submit_started.elapsed().as_nanos();
        let receipt = match outcome {
            SubmitOutcome::Accepted(receipt) => receipt,
            _ => panic!("frame {frame} submission rejected"),
        };
        assert_eq!(receipt.device, device.id());
        assert_eq!(receipt.accepted, vec![step]);
        let checkpoint = receipt
            .checkpoints
            .into_iter()
            .find(|checkpoint| checkpoint.covers.lane_frontiers == vec![(lane, step)])
            .expect("frame completion covers its command step");
        assert_eq!(checkpoint.point.device(), device.id());
        retired.push(RetiredFrame {
            value,
            resource,
            value_ticket,
            timestamp_ticket,
            completion: checkpoint.point,
            cpu_submit_ns,
        });
    }

    // All three submissions occurred before the first wait.  Retirement is
    // then performed in submission order, each time using only its covering
    // checkpoint.  An unrelated later point is never used to recycle a frame.
    let mut gpu_ns = Vec::with_capacity(FRAMES);
    for (frame, retired_frame) in retired.into_iter().enumerate() {
        assert!(matches!(
            device.completion_status(&retired_frame.completion).unwrap(),
            CompletionState::Pending | CompletionState::Complete
        ));
        block(device.wait_completion(&retired_frame.completion)).unwrap();
        assert!(matches!(
            device.completion_status(&retired_frame.completion).unwrap(),
            CompletionState::Complete
        ));
        let value = unsafe {
            block(device.read_after(retired_frame.value_ticket, &retired_frame.completion))
                .unwrap()
                .bytes
        };
        assert_eq!(
            u32::from_le_bytes(value[..4].try_into().unwrap()),
            retired_frame.value
        );
        let ticks = unsafe {
            block(device.read_after(retired_frame.timestamp_ticket, &retired_frame.completion))
                .unwrap()
                .bytes
        };
        let start = u64::from_ne_bytes(ticks[..8].try_into().unwrap());
        let end = u64::from_ne_bytes(ticks[8..16].try_into().unwrap());
        assert!(start > 0 && end >= start, "frame {frame} timestamp range");
        let elapsed_ns = (end - start).saturating_mul(1_000_000_000) / frequency;
        println!(
            "frames_in_flight frame={frame} cpu_submit_ns={} gpu_ns={elapsed_ns}",
            retired_frame.cpu_submit_ns
        );
        gpu_ns.push(elapsed_ns);

        // Reuse this exact resource only after its own point was observed and
        // both first-frame readbacks were consumed.  Other frames may still
        // be live; this does not substitute a later global/idle completion.
        let reuse_value = retired_frame.value ^ 0x00FF_0000;
        let empty = BufferUses {
            stages: StageMask::EMPTY,
            accesses: AccessMask::EMPTY,
        };
        let copy_read = BufferUses {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        };
        let mut reuse_encoder = device.encoder(lane).unwrap();
        reuse_encoder
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &retired_frame.resource,
                    range: 0..4,
                },
                usage: StateTransition {
                    from: copy_read,
                    to: empty,
                },
                ownership: None,
            })])
            .unwrap();
        reuse_encoder
            .write_buffer(&retired_frame.resource, 0, &reuse_value.to_le_bytes())
            .unwrap();
        reuse_encoder
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &retired_frame.resource,
                    range: 0..4,
                },
                usage: StateTransition {
                    from: empty,
                    to: copy_read,
                },
                ownership: None,
            })])
            .unwrap();
        let reuse_ticket = reuse_encoder
            .readback_buffer(&retired_frame.resource, 0..4)
            .unwrap();
        let reuse_work = reuse_encoder.finish().unwrap();
        let reuse_execution = plan.clone();
        let reuse_step = reuse_execution.step(0);
        let reuse_receipt = match unsafe {
            device.queue().submit(SubmitPacket {
                plan: reuse_execution,
                steps: vec![BoundStep {
                    step: reuse_step,
                    payload: StepPayload::Commands(vec![reuse_work]),
                }],
                completion: CompletionRequest::End,
            })
        } {
            SubmitOutcome::Accepted(receipt) => receipt,
            _ => panic!("frame {frame} reuse submission rejected"),
        };
        assert_eq!(reuse_receipt.device, device.id());
        assert_eq!(reuse_receipt.accepted, vec![reuse_step]);
        let reuse_checkpoint = reuse_receipt
            .checkpoints
            .into_iter()
            .find(|checkpoint| checkpoint.covers.lane_frontiers == vec![(lane, reuse_step)])
            .expect("reuse completion covers its command step");
        assert!(matches!(
            device.completion_status(&reuse_checkpoint.point).unwrap(),
            CompletionState::Pending | CompletionState::Complete
        ));
        block(device.wait_completion(&reuse_checkpoint.point)).unwrap();
        assert!(matches!(
            device.completion_status(&reuse_checkpoint.point).unwrap(),
            CompletionState::Complete
        ));
        let reused = unsafe {
            block(device.read_after(reuse_ticket, &reuse_checkpoint.point))
                .unwrap()
                .bytes
        };
        assert_eq!(
            u32::from_le_bytes(reused[..4].try_into().unwrap()),
            reuse_value,
            "frame {frame} reused resource oracle"
        );

        // Dropping `retired_frame` is the resource retirement action. Its
        // Buffer is not retired until its own completion and one explicit
        // completed reuse prove that no in-flight owner remains.
        drop(retired_frame.resource);
    }
    assert_eq!(gpu_ns.len(), FRAMES);
    block(device.wait_idle()).unwrap();
}
