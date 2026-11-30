//! Private readback evidence through discarded work and retryable refusal.

use crate::{Dx12, Dx12Instance};
use fluxel_rhi_core::api::*;
use std::sync::{Arc, atomic::Ordering};
use std::time::Duration;

#[path = "../../../tests/support/single_submission.rs"]
mod single_submission;
#[path = "support.rs"]
mod support;

use single_submission::submit;
use support::block;

#[test]
fn private_ticket_needs_its_own_issued_copy_even_after_rejection() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let pattern = [0xc0, 0x91, 0, 0x47, 0x57, 0xe3, 0x29, 0xff];
    let size = pattern.len() as u64;
    let source = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let record = || {
        let mut encoder = device.encoder(lane).unwrap();
        encoder.write_buffer(&source, 0, &pattern).unwrap();
        encoder
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &source,
                    range: 0..size,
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
        encoder
    };

    let mut discarded = record();
    let abandoned_ticket = discarded.readback_buffer(&source, 0..size).unwrap();
    assert!(matches!(
        device.readback_status(&abandoned_ticket),
        Ok(CompletionState::Pending)
    ));
    drop(discarded.finish().unwrap());
    assert!(matches!(
        device.readback_status(&abandoned_ticket),
        Ok(CompletionState::Failed(Error::InvalidState))
    ));
    assert!(matches!(
        block(device.read_private(abandoned_ticket)),
        Err(Error::InvalidState)
    ));

    let mut encoder = record();
    let ticket = encoder.readback_buffer(&source, 2..6).unwrap();
    let early_access = encoder.readback_buffer(&source, 2..6).unwrap();
    // SAFETY: the one-step plan uses the lane of this recorder and no external dependencies.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 99_000,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let packet = SubmitPacket {
        plan,
        steps: vec![BoundStep {
            step,
            payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
        }],
        completion: CompletionRequest::End,
    };
    // SAFETY: the newly opened device belongs solely to this test. Temporarily
    // exhaust its signal capacity to exercise the clean native admission stop.
    let native = unsafe { device.native_ref() };
    let counter = &native.0.next_fence;
    let original = counter.swap(u64::MAX, Ordering::Relaxed);
    // SAFETY: the work uses only the fixture's resources with explicit state transitions.
    let rejected = unsafe { device.queue().submit(packet) };
    assert_eq!(counter.swap(original, Ordering::Relaxed), u64::MAX);
    let SubmitOutcome::Rejected {
        error: Error::InvalidRange,
        work: RetryableSubmit::Fresh(retry),
    } = rejected
    else {
        panic!("fence exhaustion must reject and return the original packet");
    };
    let unrelated = submit(
        &device,
        lane,
        device.encoder(lane).unwrap().finish().unwrap(),
    );
    block(device.wait_completion_timeout(&unrelated, Duration::from_secs(2))).unwrap();
    assert!(matches!(
        device.readback_status(&ticket),
        Ok(CompletionState::Pending)
    ));
    assert!(matches!(
        block(device.read_private(early_access)),
        Err(Error::InvalidState)
    ));

    // SAFETY: this is the original unissued packet, with native signal capacity restored.
    let SubmitOutcome::Accepted(receipt) = (unsafe { device.queue().submit(retry) }) else {
        panic!("the original rejected work should be retryable");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion_timeout(point, Duration::from_secs(2))).unwrap();
    assert!(matches!(
        device.readback_status(&ticket),
        Ok(CompletionState::Complete)
    ));
    let data = block(device.read_private(ticket)).unwrap();
    assert_eq!(data.bytes, pattern[2..6]);
    assert_eq!(data.row_pitch, 4);
    assert_eq!(data.slice_pitch, 4);
    println!(
        "discarded tickets failed, unrelated completion left retry tickets pending, and retry read exact bytes"
    );
}
