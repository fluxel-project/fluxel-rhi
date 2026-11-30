//! One-shot submission for the packed TLAS fixture.
use super::*;
use std::sync::Arc;
pub(super) fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_901,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("GPU TLAS pack submission rejected")
    };
    receipt.checkpoints.into_iter().next().unwrap().point
}
pub(super) fn submit_with(
    device: &Device<Dx12>,
    lane: LaneId,
    work: RecordedWork<Dx12>,
    producer: Option<(LaneId, RecordedWork<Dx12>)>,
) -> CompletionPoint<Dx12> {
    if producer.is_none() {
        return submit(device, lane, work);
    }
    let (producer_lane, producer_work) = producer.unwrap();
    let id = PlanId {
        device: device.id(),
        ordinal: 181_902,
    };
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([
                StepDesc {
                    lane: producer_lane,
                    kind: StepKind::Commands,
                    waits: vec![],
                },
                StepDesc {
                    lane,
                    kind: StepKind::Commands,
                    waits: vec![StepWait {
                        previous: StepId { plan: id, index: 0 },
                        destination: AccessScope {
                            stages: StageMask::COMPUTE,
                            accesses: AccessMask::SHADER_READ,
                        },
                    }],
                },
            ]),
        )
    };
    let producer_step = plan.step(0);
    let consumer_step = plan.step(1);
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![
                BoundStep {
                    step: producer_step,
                    payload: StepPayload::Commands(vec![producer_work]),
                },
                BoundStep {
                    step: consumer_step,
                    payload: StepPayload::Commands(vec![work]),
                },
            ],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("GPU TLAS pack cross-queue submission rejected")
    };
    receipt
        .checkpoints
        .into_iter()
        .find(|check| check.covers.lane_frontiers.as_slice() == [(lane, consumer_step)])
        .unwrap()
        .point
}
