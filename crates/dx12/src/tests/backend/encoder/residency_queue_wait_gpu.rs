//! Deterministically pending residency waits on real DX12 queues.

use super::*;
use fluxel_rhi_core::api::*;
use std::{
    cell::RefCell,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};
use windows::core::IUnknown;

#[path = "../support.rs"]
mod support;
use support::block;

thread_local! {
    // Real EnqueueMakeResident may finish before submission. Substitute only
    // the next recorder input so the native queue must encounter a pending wait.
    static WAIT_OVERRIDE: RefCell<Option<Dx12Completion>> = const { RefCell::new(None) };
}

pub(super) fn take_wait_override() -> Option<Dx12Completion> {
    WAIT_OVERRIDE.with(|point| point.take())
}

const TIMEOUT: Duration = Duration::from_secs(3);

struct Gate(ID3D12Fence);

impl Gate {
    fn new(device: &Device<Dx12>) -> Self {
        // SAFETY: the fixture creates a private fence on this device and owns its signal.
        Self(
            unsafe {
                device
                    .native_ref()
                    .0
                    .native
                    .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
            }
            .unwrap(),
        )
    }

    fn record(&self, encoder: &mut CommandEncoder<Dx12>, point: &ResidencyPoint<Dx12>) {
        WAIT_OVERRIDE.with(|slot| {
            assert!(
                slot.replace(Some(Dx12Completion {
                    fence: self.0.clone(),
                    value: 1
                }))
                .is_none()
            );
        });
        let result = encoder.wait_for_residency(point);
        assert!(
            take_wait_override().is_none(),
            "test fence was not consumed"
        );
        result.unwrap();
    }

    fn signal(&self) {
        // SAFETY: this fixture is the only signaler and signals the recorded value.
        unsafe { self.0.Signal(1) }.unwrap();
    }

    fn unsubmitted_reference_count(&self) -> u32 {
        let identity = self.0.cast::<IUnknown>().unwrap();
        // SAFETY: the fixture holds the controlling IUnknown and balances AddRef.
        // Only call this on a fence that has never reached a native queue.
        unsafe {
            let vtable = identity.vtable();
            (vtable.AddRef)(identity.as_raw());
            (vtable.Release)(identity.as_raw())
        }
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        // SAFETY: do not strand a native queue wait if an assertion unwinds.
        let _ = unsafe { self.0.Signal(1) };
    }
}

fn open() -> Option<Device<Dx12>> {
    let device = block(crate::Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().residency_queue_waits {
        eprintln!("SKIP: DX12 residency queue waits unavailable");
        return None;
    }
    Some(device)
}

fn residency(device: &Device<Dx12>) -> (MemoryHeap<Dx12>, ResidencyPoint<Dx12>) {
    let memory = device.memory().unwrap();
    let heap = memory
        .heap(&HeapDesc {
            size: 64 * 1024,
            native_memory_class: 3,
        })
        .unwrap();
    let point = memory
        .enqueue_heap_residency_for_queue(&heap, ResidencyBudget::AllowOverBudget)
        .unwrap();
    (heap, point)
}

fn shared_marker(device: &Device<Dx12>) -> ExternalMemory<Dx12> {
    device
        .external()
        .unwrap()
        .create_shared_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap()
        .0
}

fn signal_marker(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    marker: &ExternalMemory<Dx12>,
) -> CompletionPoint<Dx12> {
    let sync = device.external().unwrap().release(encoder, marker).unwrap();
    let crate::Dx12ExternalSync::Exported { fence, value, .. } = sync.into_native() else {
        panic!("expected the fence exported by the recorded release");
    };
    // SAFETY: this is the exact native signal recorded on the selected device.
    unsafe { CompletionPoint::from_native(device.id(), Dx12Completion { fence, value }) }
}

fn record_payload(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    byte: u8,
) -> ReadbackTicket<Dx12> {
    let buffer = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    encoder.write_buffer(&buffer, 0, &[byte; 16]).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &buffer,
                range: 0..16,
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
    let staging = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    encoder.copy_buffer(&buffer, 0, &staging, 0, 16).unwrap();
    encoder.readback_buffer(&staging, 0..16).unwrap()
}

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    // SAFETY: one command step on the recording lane, with no plan dependencies.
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
    // SAFETY: each fixture targets private resources and supplies its own queue wait.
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
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("expected accepted command step"),
    }
}

#[test]
fn unsignaled_residency_wait_separates_native_queue_progress() {
    let Some(device) = open() else { return };
    let (_heap, point) = residency(&device);
    for (ordinal, class) in [LaneClass::Graphics, LaneClass::Compute]
        .into_iter()
        .enumerate()
    {
        let lane = device
            .lanes()
            .iter()
            .find(|lane| lane.class == class)
            .unwrap()
            .id;
        let before_memory = shared_marker(&device);
        let after_memory = shared_marker(&device);
        let gate = Gate::new(&device);
        let mut encoder = device.encoder(lane).unwrap();
        let prefix = record_payload(&device, &mut encoder, 0x37);
        let before = signal_marker(&device, &mut encoder, &before_memory);
        gate.record(&mut encoder, &point);
        let suffix = record_payload(&device, &mut encoder, 0xa8);
        let after = signal_marker(&device, &mut encoder, &after_memory);
        let work = encoder.finish().unwrap();
        // SAFETY: inspect this device's closed work without modifying or executing it.
        let native = unsafe { work.native_ref() };
        assert_eq!(native.encoder.closed_segments.len(), 3);
        assert!(matches!(&native.encoder.queue_boundaries[..], [
            external_segment::QueueBoundary::Signal { .. },
            external_segment::QueueBoundary::Wait { fence, value: 1 },
            external_segment::QueueBoundary::Signal { .. },
        ] if *fence == gate.0));

        let done = submit(&device, lane, ordinal as u64 + 1, work);
        block(device.wait_completion_timeout(&before, TIMEOUT)).unwrap();
        // SAFETY: the recorded prefix signal follows the copy to this private ticket.
        let prefix = unsafe { block(device.read_after(prefix, &before)) }.unwrap();
        assert_eq!(prefix.bytes, [0x37; 16]);
        assert!(matches!(
            device.completion_status(&after),
            Ok(CompletionState::Pending)
        ));
        assert!(matches!(
            device.completion_status(&done),
            Ok(CompletionState::Pending)
        ));
        gate.signal();
        block(device.wait_completion_timeout(&after, TIMEOUT)).unwrap();
        // SAFETY: the suffix signal follows its own copy to a different ticket.
        let suffix = unsafe { block(device.read_after(suffix, &after)) }.unwrap();
        assert_eq!(suffix.bytes, [0xa8; 16]);
        block(device.wait_completion_timeout(&done, TIMEOUT)).unwrap();
        println!("{class:?}: prefix passed the native queue while suffix waited for residency");
    }
}

#[test]
fn dropping_unsubmitted_work_releases_its_native_residency_wait() {
    let Some(device) = open() else { return };
    let (_heap, point) = residency(&device);
    let direct = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let gate = Gate::new(&device);
    let baseline = gate.unsubmitted_reference_count();
    let mut encoder = device.encoder(direct).unwrap();
    gate.record(&mut encoder, &point);
    let work = encoder.finish().unwrap();
    assert_eq!(gate.unsubmitted_reference_count(), baseline + 1);
    drop(work);
    assert_eq!(gate.unsubmitted_reference_count(), baseline);
    // SAFETY: the fixture owns the native fence, which has not been signaled.
    assert_eq!(unsafe { gate.0.GetCompletedValue() }, 0);
    println!("dropping unsubmitted work released its sole extra native wait reference");
}

#[test]
fn partial_acceptance_retains_issued_wait_and_unaccepted_tail_independently() {
    let Some(device) = open() else { return };
    let (_heap, point) = residency(&device);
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
    let issued_gate = Gate::new(&device);
    let tail_gate = Gate::new(&device);
    let baseline = tail_gate.unsubmitted_reference_count();
    let mut prefix = device.encoder(direct).unwrap();
    issued_gate.record(&mut prefix, &point);
    let mut suffix = device.encoder(compute).unwrap();
    tail_gate.record(&mut suffix, &point);
    let prefix = prefix.finish().unwrap();
    let suffix = suffix.finish().unwrap();
    drop(point);

    // SAFETY: neither command step uses shared resources or requires plan edges.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 1,
            },
            Arc::from([
                StepDesc {
                    lane: direct,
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
    let first = plan.step(0);
    let second = plan.step(1);
    // SAFETY: the new private device is used only by this fixture. Inspect its
    // Direct owners and temporarily exhaust the untouched Compute timeline.
    let native = unsafe { device.native_ref() };
    let next_compute = &native.0.multi_queue.next_fence;
    let initial = next_compute.swap(u64::MAX, Ordering::Relaxed);
    // SAFETY: both private queues have fixture-owned signals for their waits.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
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
    assert_eq!(next_compute.swap(initial, Ordering::Relaxed), u64::MAX);
    let SubmitOutcome::PartiallyAccepted {
        error: Error::InvalidRange,
        accepted,
        tail,
    } = outcome
    else {
        panic!("expected Direct acceptance and Compute refusal before handoff");
    };
    assert_eq!(accepted.accepted, [first]);
    assert_eq!(tail.next_step, 1);
    assert_eq!(tail.pending.len(), 1);
    assert_eq!(tail.pending[0].step, second);
    assert_eq!(tail_gate.unsubmitted_reference_count(), baseline + 1);
    assert!(native.0.multi_queue.in_flight.lock().unwrap().is_empty());
    let checkpoint = &accepted.checkpoints[0].point;
    assert!(matches!(
        device.completion_status(checkpoint),
        Ok(CompletionState::Pending)
    ));
    // SAFETY: inspect exactly the checkpoint and retained fence for this device.
    let checkpoint_native = unsafe { checkpoint.native_ref() };
    assert_eq!(checkpoint_native.fence, native.0.fence);
    assert!(
        native
            .0
            .in_flight
            .lock()
            .unwrap()
            .iter()
            .any(|(value, works)| {
                *value == checkpoint_native.value
                    && works.iter().any(|work| {
                        matches!(&work.encoder.queue_boundaries[..], [
                external_segment::QueueBoundary::Wait { fence, value: 1 },
            ] if *fence == issued_gate.0)
                    })
            })
    );

    drop(tail);
    assert_eq!(tail_gate.unsubmitted_reference_count(), baseline);
    assert!(matches!(
        device.completion_status(checkpoint),
        Ok(CompletionState::Pending)
    ));
    issued_gate.signal();
    block(device.wait_completion_timeout(checkpoint, TIMEOUT)).unwrap();
    assert!(matches!(
        device.completion_status(checkpoint),
        Ok(CompletionState::Complete)
    ));
    assert!(native.0.in_flight.lock().unwrap().is_empty());
    println!(
        "Direct retained its native wait while cancellation released the unaccepted Compute wait"
    );
}
