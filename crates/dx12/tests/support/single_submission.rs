//! Submit one isolated command step and return its covering completion.

use super::Dx12;
use fluxel_rhi_core::api::*;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub(super) fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    static NEXT_PLAN: AtomicU64 = AtomicU64::new(1);
    // SAFETY: the only step is bound to work recorded on its own lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: NEXT_PLAN.fetch_add(1, Ordering::Relaxed),
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the fixtures use private resources and supply all barriers.
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(mut receipt) => receipt.checkpoints.remove(0).point,
        SubmitOutcome::Rejected { error, .. }
        | SubmitOutcome::PartiallyAccepted { error, .. }
        | SubmitOutcome::Indeterminate { error, .. } => panic!("submit test fixture: {error:?}"),
    }
}
