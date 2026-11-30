//! Exact diagnostics and observable work after retirement-registration failure.

use super::*;
use crate::backend::encoder::submit::Dx12SubmissionOperation;
use windows::core::Interface;

#[test]
fn failed_retirement_registration_reports_the_signaled_lane_prefix() {
    for class in [LaneClass::Graphics, LaneClass::Compute] {
        check_signaled_prefix(class);
    }
}

fn check_signaled_prefix(class: LaneClass) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == class)
        .expect("DX12 fixture lane")
        .id;
    // Keep the successful native signal pending until the fixture has checked
    // the returned facts. Drop releases this private queue wait on unwind.
    let compute = class == LaneClass::Compute;
    let mut gate = hold_native_queue(&device, compute);
    let buffer = device
        .create_buffer(&BufferDesc {
            label: Some("retirement registration diagnostic readback".into()),
            size: 4,
            usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let retained = Arc::downgrade(&unsafe { buffer.native_ref() }.mapped);
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&buffer, 0, &[0x51, 0x52, 0x53, 0x54])
        .unwrap();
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
    let id = PlanId {
        device: device.id(),
        ordinal: 99_948,
    };
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // This failure occurs only after the terminal native Queue::Signal and
    // after the owner entered its normal per-lane in-flight store.
    super::super::inject_failure(super::super::FailureStage::Event);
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
    let SubmitOutcome::Indeterminate { error, uncertain } = outcome else {
        panic!("retirement registration failure must be indeterminate");
    };
    assert!(matches!(error, Error::Backend(message) if message.contains("CreateEventW")));
    assert_eq!(uncertain.device, device.id());
    assert_eq!(uncertain.native.plan, id);
    assert_eq!(
        uncertain.native.operation,
        Dx12SubmissionOperation::RetirementRegistration
    );
    assert_eq!(uncertain.native.step, None);
    assert_eq!(uncertain.native.lane, lane);
    assert_eq!(uncertain.native.issued_steps, vec![step]);
    assert_eq!(uncertain.native.checkpoints.len(), 1);
    let checkpoint = uncertain.native.checkpoints.into_iter().next().unwrap();
    assert_eq!(checkpoint.point.device(), device.id());
    assert_eq!(checkpoint.covers.lane_frontiers, vec![(lane, step)]);
    // SAFETY: this fixture owns the checkpoint returned for its own device.
    let native_checkpoint = unsafe { checkpoint.point.native_ref() };
    assert!(native_checkpoint.value > 0);
    // SAFETY: the test inspects only fence identities on its own live device.
    let native = unsafe { device.native_ref() };
    let expected_fence = if compute {
        &native.0.multi_queue.fence
    } else {
        &native.0.fence
    };
    assert_eq!(native_checkpoint.fence.as_raw(), expected_fence.as_raw());
    assert!(matches!(
        device.readback_status(&ticket),
        Ok(CompletionState::Pending)
    ));
    drop(buffer);
    assert!(
        retained.upgrade().is_some(),
        "the normal in-flight store retains accepted work after registration failure"
    );

    gate.release();
    block(device.wait_completion_timeout(&checkpoint.point, Duration::from_secs(3))).unwrap();
    let bytes = block(device.read_private(ticket)).unwrap().bytes;
    assert_eq!(bytes, [0x51, 0x52, 0x53, 0x54]);
    block(device.wait_idle()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while retained.upgrade().is_some() {
        assert!(
            Instant::now() < deadline,
            "quarantined registration owner did not retire after explicit recovery"
        );
        thread::sleep(Duration::from_millis(5));
    }
}
