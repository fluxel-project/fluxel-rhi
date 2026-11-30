//! Real GPU acceptance for residency of locally committed allocations.

#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

#[path = "committed_residency_gpu/buffer.rs"]
mod buffer;
#[path = "support/mod.rs"]
mod support;
#[path = "committed_residency_gpu/texture.rs"]
mod texture;

use support::block;

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    static NEXT_PLAN: AtomicU64 = AtomicU64::new(1);
    // SAFETY: the only plan step executes on its recording lane with no plan edges.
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
    // SAFETY: each fixture coordinates resource accesses, residency, and lane progression.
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
    match outcome {
        SubmitOutcome::Accepted(mut receipt) => receipt.checkpoints.remove(0).point,
        SubmitOutcome::Rejected { error, .. }
        | SubmitOutcome::PartiallyAccepted { error, .. }
        | SubmitOutcome::Indeterminate { error, .. } => {
            panic!("submit residency fixture: {error:?}")
        }
    }
}
