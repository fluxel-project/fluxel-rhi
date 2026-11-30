//! Clean partial submission frontiers and suffix-only resume on real DX12 queues.

use crate::backend::{Dx12, Dx12Instance};
use fluxel_rhi_core::api::*;
use std::{
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

#[path = "../support.rs"]
mod support;
use support::block;

const TIMEOUT: Duration = Duration::from_secs(3);

#[test]
fn two_lane_partial_frontier_rejects_missing_wrong_native_and_pending_proofs() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let (direct, compute) = lanes(&device);
    let (compute_work, compute_ticket) = record_marker(&device, compute, 0x31);
    let (direct_work, direct_ticket) = record_marker(&device, direct, 0x62);
    let suffix = device.encoder(compute).unwrap().finish().unwrap();
    let gate = super::QueueGate::install(&device, compute);
    let id = PlanId {
        device: device.id(),
        ordinal: 99_970,
    };
    let plan = unsafe {
        // SAFETY: this fixture supplies an ordered two-lane plan with only
        // explicit cross-lane dependencies.
        SubmissionPlan::from_compiled(
            id,
            Arc::from([
                StepDesc {
                    lane: compute,
                    kind: StepKind::Commands,
                    waits: vec![],
                },
                StepDesc {
                    lane: direct,
                    kind: StepKind::Commands,
                    waits: vec![wait_for(StepId { plan: id, index: 0 })],
                },
                StepDesc {
                    lane: compute,
                    kind: StepKind::Commands,
                    waits: vec![wait_for(StepId { plan: id, index: 1 })],
                },
            ]),
        )
    };
    let first = plan.step(0);
    let second = plan.step(1);
    let third = plan.step(2);
    // The first Compute step must signal for Direct. Giving it the last
    // reservable value leaves the later Compute step at a clean capacity stop.
    // SAFETY: this fixture owns the freshly opened device and restores no
    // counter below a value it has issued.
    let native = unsafe { device.native_ref() };
    let next_compute = &native.0.multi_queue.next_fence;
    next_compute.store(u64::MAX - 1, Ordering::Relaxed);
    let outcome = unsafe {
        // SAFETY: all recordings and explicit edges belong to this fixture.
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![
                BoundStep {
                    step: first,
                    payload: StepPayload::Commands(vec![compute_work]),
                },
                BoundStep {
                    step: second,
                    payload: StepPayload::Commands(vec![direct_work]),
                },
                BoundStep {
                    step: third,
                    payload: StepPayload::Commands(vec![suffix]),
                },
            ],
            completion: CompletionRequest::None,
        })
    };
    assert_eq!(next_compute.load(Ordering::Relaxed), u64::MAX);
    let SubmitOutcome::PartiallyAccepted {
        error: Error::InvalidRange,
        accepted,
        mut tail,
    } = outcome
    else {
        panic!("Compute capacity stop must preserve the two-lane prefix");
    };
    assert_eq!(accepted.accepted, [first, second]);
    assert_eq!(tail.next_step, third.index);
    assert_eq!(tail.pending.len(), 1);
    assert_eq!(tail.pending[0].step, third);
    assert_eq!(tail.accepted_frontier.len(), 2);

    // This uses the backend-internal checker rather than public resume: the
    // latter requires caller-observed completion, which pending proof lacks.
    // SAFETY: validation only borrows the live private device state.
    assert!(matches!(
        super::super::tail::validate_frontier_for_test(unsafe { device.native_ref() }, &tail),
        Err(Error::InvalidState)
    ));
    drop(gate);
    for checkpoint in &tail.accepted_frontier {
        block(device.wait_completion_timeout(&checkpoint.point, TIMEOUT)).unwrap();
    }
    // SAFETY: validation only borrows the live private device state.
    assert!(
        super::super::tail::validate_frontier_for_test(unsafe { device.native_ref() }, &tail)
            .is_ok()
    );
    assert_eq!(
        block(device.read_private(compute_ticket)).unwrap().bytes,
        [0x31; 4]
    );
    assert_eq!(
        block(device.read_private(direct_ticket)).unwrap().bytes,
        [0x62; 4]
    );

    let missing = tail.accepted_frontier.pop().unwrap();
    // SAFETY: validation only borrows the live private device state.
    assert!(matches!(
        super::super::tail::validate_frontier_for_test(unsafe { device.native_ref() }, &tail),
        Err(Error::InvalidState)
    ));
    tail.accepted_frontier.push(missing);

    let direct_point = tail
        .accepted_frontier
        .iter()
        .find(|checkpoint| checkpoint.covers.lane_frontiers[0].0 == direct)
        .unwrap()
        .point
        .clone();
    let compute_checkpoint = tail
        .accepted_frontier
        .iter_mut()
        .find(|checkpoint| checkpoint.covers.lane_frontiers[0].0 == compute)
        .unwrap();
    let compute_point = std::mem::replace(&mut compute_checkpoint.point, direct_point);
    // SAFETY: validation only borrows the live private device state.
    assert!(matches!(
        super::super::tail::validate_frontier_for_test(unsafe { device.native_ref() }, &tail),
        Err(Error::InvalidState)
    ));
    let compute_checkpoint = tail
        .accepted_frontier
        .iter_mut()
        .find(|checkpoint| checkpoint.covers.lane_frontiers[0].0 == compute)
        .unwrap();
    compute_checkpoint.point = compute_point;
    // SAFETY: validation only borrows the live private device state.
    assert!(
        super::super::tail::validate_frontier_for_test(unsafe { device.native_ref() }, &tail)
            .is_ok()
    );

    // Do not rewind this counter below the real `u64::MAX - 1` signal. This
    // subcase establishes emergency evidence only; the next test resumes on
    // a fresh untouched Compute timeline.
    assert_eq!(next_compute.load(Ordering::Relaxed), u64::MAX);
}

#[test]
fn completed_direct_prefix_resumes_only_the_compute_suffix_and_reads_exact_bytes() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let (direct, compute) = lanes(&device);
    let id = PlanId {
        device: device.id(),
        ordinal: 99_971,
    };
    let plan = unsafe {
        // SAFETY: the two recorded steps and their Direct-to-Compute edge are
        // fixture-owned and have no external resource dependencies.
        SubmissionPlan::from_compiled(
            id,
            Arc::from([
                StepDesc {
                    lane: direct,
                    kind: StepKind::Commands,
                    waits: vec![],
                },
                StepDesc {
                    lane: compute,
                    kind: StepKind::Commands,
                    waits: vec![wait_for(StepId { plan: id, index: 0 })],
                },
            ]),
        )
    };
    let first = plan.step(0);
    let second = plan.step(1);
    for marker in [0x9a, 0x4d] {
        let (prefix, suffix, ticket) = record_cross_lane_marker(&device, direct, compute, marker);
        // Compute has not issued a signal for this iteration yet, so temporary
        // exhaustion is reversible before its suffix reaches native handoff.
        // SAFETY: this private device exposes its own Compute counter.
        let native = unsafe { device.native_ref() };
        let next_compute = &native.0.multi_queue.next_fence;
        let original = next_compute.swap(u64::MAX, Ordering::Relaxed);
        let outcome = unsafe {
            // SAFETY: the fixture owns both recordings and its explicit edge.
            device.queue().submit(SubmitPacket {
                plan: plan.clone(),
                steps: vec![
                    BoundStep {
                        step: first,
                        payload: StepPayload::Commands(vec![prefix]),
                    },
                    BoundStep {
                        step: second,
                        payload: StepPayload::Commands(vec![suffix]),
                    },
                ],
                completion: CompletionRequest::End,
            })
        };
        assert_eq!(next_compute.swap(original, Ordering::Relaxed), u64::MAX);
        let SubmitOutcome::PartiallyAccepted {
            error: Error::InvalidRange,
            accepted,
            tail,
        } = outcome
        else {
            panic!("Compute capacity must stop before its first native handoff");
        };
        assert_eq!(accepted.accepted, [first]);
        assert_eq!(tail.next_step, second.index);
        assert_eq!(tail.pending.len(), 1);
        assert_eq!(tail.pending[0].step, second);
        assert_eq!(tail.accepted_frontier.len(), 1);
        let prefix_point = &tail.accepted_frontier[0].point;
        block(device.wait_completion_timeout(prefix_point, TIMEOUT)).unwrap();

        let resumed = unsafe {
            // SAFETY: the accepted Direct frontier above was observed complete;
            // the tail retains the original plan and only unissued Compute work.
            device.queue().resume(tail)
        };
        let SubmitOutcome::Accepted(receipt) = resumed else {
            panic!("completed prefix must permit suffix-only resume");
        };
        assert_eq!(receipt.accepted, [second]);
        let completion = receipt
            .checkpoints
            .iter()
            .find(|checkpoint| checkpoint.covers.lane_frontiers.as_slice() == [(compute, second)])
            .expect("resumed Compute suffix has an End completion checkpoint");
        block(device.wait_completion_timeout(&completion.point, TIMEOUT)).unwrap();
        assert_eq!(
            block(device.read_private(ticket)).unwrap().bytes,
            [marker; 4]
        );
    }
    println!("reusable plan resumed only each dependent Compute suffix");
}

fn lanes(device: &Device<Dx12>) -> (LaneId, LaneId) {
    let direct = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 publishes a direct lane")
        .id;
    let compute = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
        .expect("DX12 publishes a compute lane")
        .id;
    (direct, compute)
}

fn record_marker(
    device: &Device<Dx12>,
    lane: LaneId,
    marker: u8,
) -> (RecordedWork<Dx12>, ReadbackTicket<Dx12>) {
    let buffer = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&buffer, 0, &[marker; 4]).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &buffer,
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
    let ticket = encoder.readback_buffer(&buffer, 0..4).unwrap();
    (encoder.finish().unwrap(), ticket)
}

fn record_cross_lane_marker(
    device: &Device<Dx12>,
    direct: LaneId,
    compute: LaneId,
    marker: u8,
) -> (RecordedWork<Dx12>, RecordedWork<Dx12>, ReadbackTicket<Dx12>) {
    let shared = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let handoff = |from, to, ownership| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &shared,
                range: 0..4,
            },
            usage: StateTransition { from, to },
            ownership: Some(ownership),
        })
    };
    let mut producer = device.encoder(direct).unwrap();
    // `write_buffer` owns its upload copy and leaves its target in COMMON.
    // The explicit ownership pair then describes that COMMON first use to the
    // consumer without pre-transitioning behind the upload helper.
    producer.write_buffer(&shared, 0, &[marker; 4]).unwrap();
    producer
        .transition_resources(&[handoff(
            empty,
            copy_read,
            OwnershipTransfer::Release {
                from: direct,
                to: compute,
            },
        )])
        .unwrap();

    let mut consumer = device.encoder(compute).unwrap();
    consumer
        .transition_resources(&[handoff(
            empty,
            copy_read,
            OwnershipTransfer::Acquire {
                from: direct,
                to: compute,
            },
        )])
        .unwrap();
    // The encoder owns private staging for this ticket, avoiding a separate
    // caller-created readback allocation and preserving the exact shared data.
    let ticket = consumer.readback_buffer(&shared, 0..4).unwrap();
    (
        producer.finish().unwrap(),
        consumer.finish().unwrap(),
        ticket,
    )
}

fn wait_for(previous: StepId) -> StepWait {
    StepWait {
        previous,
        destination: AccessScope {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        },
    }
}
