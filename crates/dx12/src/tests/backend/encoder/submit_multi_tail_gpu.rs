//! One-shot GPU waits remain owned by a multi-queue tail before handoff.

use super::super::{Dx12, Dx12SubmissionOperation, PostNativeHandoff, inject_post_native_handoff};
use super::QueueGate;
use crate::Dx12Instance;
use fluxel_rhi_core::api::*;
use std::{
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

#[path = "../support.rs"]
mod support;
use support::block;

const TIMEOUT: Duration = Duration::from_secs(5);
const COPY_ACCESS: AccessScope = AccessScope {
    stages: StageMask::COPY,
    accesses: AccessMask::COPY_READ,
};

fn independent_plan(device: DeviceId, ordinal: u64, lanes: &[LaneId]) -> SubmissionPlan<Dx12> {
    let steps = lanes
        .iter()
        .map(|&lane| StepDesc {
            lane,
            kind: StepKind::Commands,
            waits: vec![],
        })
        .collect::<Vec<_>>();
    // SAFETY: all steps contain private work and need no intra-plan dependencies.
    unsafe { SubmissionPlan::from_compiled(PlanId { device, ordinal }, Arc::from(steps)) }
}

fn empty_work(device: &Device<Dx12>, plan: &SubmissionPlan<Dx12>, index: usize) -> BoundStep<Dx12> {
    let recorded = device
        .encoder(plan.steps()[index].lane)
        .unwrap()
        .finish()
        .unwrap();
    BoundStep {
        step: plan.step(index),
        payload: StepPayload::Commands(vec![recorded]),
    }
}

fn issue_waits(
    device: &Device<Dx12>,
    producer: SubmissionPlan<Dx12>,
    consumers: &[(StepId, LaneId)],
) -> Vec<GpuWait<Dx12>> {
    let producer_step = producer.step(0);
    // SAFETY: every signal names the sole matching consumer execution and the
    // lists in these fixtures share no resources.
    let produced = unsafe {
        device.multi_queue().unwrap().submit(MultiQueuePacket {
            work: SubmitPacket {
                steps: vec![empty_work(device, &producer, 0)],
                plan: producer,
                completion: CompletionRequest::None,
            },
            signals: consumers
                .iter()
                .map(|&(consumer, consumer_lane)| GpuSignalRequest {
                    producer: producer_step,
                    consumer,
                    consumer_lane,
                })
                .collect(),
            waits: vec![],
        })
    };
    let MultiQueueSubmitOutcome::Accepted(produced) = produced else {
        panic!("signal producer was not accepted");
    };
    assert_eq!(produced.signals.len(), consumers.len());
    produced
        .signals
        .into_iter()
        .map(|signal| GpuWait {
            signal,
            destination: COPY_ACCESS,
        })
        .collect()
}

#[test]
fn stop_before_consumer_preserves_only_its_uninstalled_gpu_wait() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let direct = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let compute = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
        .unwrap()
        .id;
    let queue = device.multi_queue().unwrap();
    let producer = independent_plan(device.id(), 1, &[direct]);
    let consumer = independent_plan(device.id(), 2, &[direct, compute]);
    let after_consumer = independent_plan(device.id(), 3, &[direct]);
    let producer_step = producer.step(0);
    let prefix = consumer.step(0);
    let refused = consumer.step(1);
    let later = after_consumer.step(0);
    let direct_gate = QueueGate::install(&device, direct);

    let waits = issue_waits(&device, producer, &[(prefix, direct), (refused, compute)]);
    let to_refused = waits
        .iter()
        .find(|wait| wait.signal.consumer() == refused)
        .unwrap();
    // SAFETY: copy only the identity and fence value of the live borrowed token.
    let original_token = unsafe { to_refused.signal.native_ref() };
    let expected_value = original_token.value;
    let expected_fence = original_token.fence.clone();
    let packet = MultiQueuePacket {
        work: SubmitPacket {
            steps: vec![
                empty_work(&device, &consumer, 0),
                empty_work(&device, &consumer, 1),
            ],
            plan: consumer,
            completion: CompletionRequest::None,
        },
        signals: vec![
            GpuSignalRequest {
                producer: prefix,
                consumer: refused,
                consumer_lane: compute,
            },
            GpuSignalRequest {
                producer: refused,
                consumer: later,
                consumer_lane: direct,
            },
        ],
        waits,
    };

    // SAFETY: exhaust only the untouched Compute timeline of this private test device.
    let native = unsafe { device.native_ref() };
    let next_compute = &native.0.multi_queue.next_fence;
    let original = next_compute.swap(u64::MAX, Ordering::Relaxed);
    // SAFETY: tokens are moved to their original consumers and the test has
    // no cross-queue hazards beyond the explicitly placed signal/wait pairs.
    let outcome = unsafe { queue.submit(packet) };
    assert_eq!(next_compute.swap(original, Ordering::Relaxed), u64::MAX);
    let MultiQueueSubmitOutcome::PartiallyAccepted {
        error: Error::InvalidRange,
        accepted,
        unaccepted,
    } = outcome
    else {
        panic!("expected Compute pre-handoff refusal after accepted Direct work");
    };
    assert_eq!(accepted.work.accepted, [prefix]);
    assert_eq!(accepted.work.checkpoints.len(), 1);
    let checkpoint = &accepted.work.checkpoints[0];
    assert_eq!(checkpoint.covers.lane_frontiers, [(direct, prefix)]);
    assert!(matches!(
        device.completion_status(&checkpoint.point),
        Ok(CompletionState::Pending)
    ));

    // A separately submitted Compute sentinel must finish while Direct is
    // blocked. A wait accidentally installed for the refused step would
    // leave the sentinel behind the same unsignaled Direct producer.
    let sentinel = independent_plan(device.id(), 4, &[compute]);
    // SAFETY: the independent empty list has no resource or wait dependency.
    let sentinel = unsafe {
        device.queue().submit(SubmitPacket {
            steps: vec![empty_work(&device, &sentinel, 0)],
            plan: sentinel,
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(sentinel) = sentinel else {
        panic!("independent Compute sentinel rejected");
    };
    let sentinel_point = &sentinel.checkpoints[0].point;
    let sentinel_completed = block(device.wait_completion_timeout(sentinel_point, TIMEOUT));
    drop(direct_gate);
    block(device.wait_completion_timeout(&checkpoint.point, TIMEOUT)).unwrap();
    sentinel_completed.expect("refused step must not issue its native Queue::Wait");

    assert_eq!(accepted.signals.len(), 1);
    assert_eq!(accepted.signals[0].producer(), prefix);
    assert_eq!(accepted.signals[0].consumer(), refused);
    assert_eq!(unaccepted.plan.id(), refused.plan);
    assert_eq!(unaccepted.pending.len(), 1);
    assert_eq!(unaccepted.pending[0].step, refused);
    assert_eq!(unaccepted.remaining_signals.len(), 1);
    assert_eq!(unaccepted.remaining_signals[0].producer, refused);
    assert_eq!(unaccepted.remaining_signals[0].consumer, later);
    assert!(matches!(unaccepted.completion, CompletionRequest::None));
    assert_eq!(unaccepted.remaining_waits.len(), 1);
    let remaining = &unaccepted.remaining_waits[0];
    assert_eq!(remaining.signal.producer(), producer_step);
    assert_eq!(remaining.signal.producer_lane(), direct);
    assert_eq!(remaining.signal.consumer(), refused);
    assert_eq!(remaining.signal.consumer_lane(), compute);
    assert_eq!(remaining.destination, COPY_ACCESS);
    // SAFETY: read the returned token without installing or consuming it.
    let returned = unsafe { remaining.signal.native_ref() };
    assert_eq!(returned.value, expected_value);
    assert_eq!(returned.fence, expected_fence);
}

#[test]
fn post_native_one_shot_wait_is_indeterminate_without_a_retry_tail() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = |class| {
        device
            .lanes()
            .iter()
            .find(|lane| lane.class == class)
            .unwrap()
            .id
    };
    let direct = lane(LaneClass::Graphics);
    let compute = lane(LaneClass::Compute);
    let producer = independent_plan(device.id(), 1, &[direct]);
    let consumer = independent_plan(device.id(), 2, &[compute]);
    let step = consumer.step(0);
    let waits = issue_waits(&device, producer, &[(step, compute)]);
    let _fault = inject_post_native_handoff(PostNativeHandoff::QueueWait);

    // SAFETY: submit the one-shot wait exactly once at its designated consumer.
    let outcome = unsafe {
        device.multi_queue().unwrap().submit(MultiQueuePacket {
            work: SubmitPacket {
                steps: vec![empty_work(&device, &consumer, 0)],
                plan: consumer,
                completion: CompletionRequest::None,
            },
            signals: vec![],
            waits,
        })
    };
    let MultiQueueSubmitOutcome::Indeterminate { error, uncertain } = outcome else {
        panic!("an installed one-shot wait cannot return retryable work");
    };
    assert!(matches!(error, Error::Backend(message) if message.contains("Queue::Wait")));
    assert_eq!(uncertain.device, device.id());
    assert_eq!(uncertain.native.plan, step.plan);
    assert_eq!(
        uncertain.native.operation,
        Dx12SubmissionOperation::QueueWait
    );
    assert_eq!(uncertain.native.step, Some(step));
    assert_eq!(uncertain.native.lane, compute);
    assert!(uncertain.native.issued_steps.is_empty());
    assert!(uncertain.native.checkpoints.is_empty());
    block(device.wait_idle()).unwrap();
}
