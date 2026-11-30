//! Submits the workload with an optional explicit snapshot producer dependency.

use super::*;

pub(super) fn submit(
    device: &Device<Dx12>,
    consumer: LaneId,
    consumer_work: RecordedWork<Dx12>,
    producer: Option<(LaneId, RecordedWork<Dx12>)>,
) -> (CompletionPoint<Dx12>, CompletionPoint<Dx12>) {
    let id = PlanId {
        device: device.id(),
        ordinal: 181_802,
    };
    let mut descriptors = Vec::new();
    let mut waits = Vec::new();
    if let Some((lane, _)) = &producer {
        descriptors.push(StepDesc {
            lane: *lane,
            kind: StepKind::Commands,
            waits: vec![],
        });
        waits.push(StepWait {
            previous: StepId { plan: id, index: 0 },
            destination: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_READ,
            },
        });
    }
    descriptors.push(StepDesc {
        lane: consumer,
        kind: StepKind::Commands,
        waits,
    });
    // SAFETY: each step uses its recording lane and the only dependency orders the snapshot before consumption.
    let plan = unsafe { SubmissionPlan::from_compiled(id, Arc::from(descriptors)) };
    let capture_step = plan.step(0);
    let trace_step = plan.step(usize::from(producer.is_some()));
    let capture_lane = producer.as_ref().map_or(consumer, |(lane, _)| *lane);
    let mut steps = Vec::new();
    if let Some((_, work)) = producer {
        steps.push(BoundStep {
            step: capture_step,
            payload: StepPayload::Commands(vec![work]),
        });
    }
    steps.push(BoundStep {
        step: trace_step,
        payload: StepPayload::Commands(vec![consumer_work]),
    });
    // SAFETY: each packet binds fresh, one-shot work to its declared step and lane.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps,
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("snapshot-refit submission rejected");
    };
    let point = |lane, step| {
        receipt
            .checkpoints
            .iter()
            .find(|checkpoint| checkpoint.covers.lane_frontiers.as_slice() == [(lane, step)])
            .expect("checkpoint for the recording lane")
            .point
            .clone()
    };
    (
        point(capture_lane, capture_step),
        point(consumer, trace_step),
    )
}
