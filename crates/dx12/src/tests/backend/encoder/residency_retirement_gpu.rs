//! Real native residency handoff and deterministic private-fence retirement tests.

use super::{FailureStage, inject_failure, register_residency};
use crate::backend::{Dx12, Dx12Instance, encoder::Dx12Completion};
use fluxel_rhi_core::api::*;
use std::{
    future::Future,
    task::{Context, Waker},
};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

#[path = "../support.rs"]
mod support;
use support::block;

#[test]
fn failed_autonomous_registration_keeps_accepted_native_residency_observable() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().async_heap_residency {
        eprintln!("SKIP: asynchronous DX12 residency unavailable");
        return;
    }
    // SAFETY: these handles are borrowed to inspect the owning device and its fences.
    let native = unsafe { device.native_ref() };
    let memory = device.memory().unwrap();
    let desc = HeapDesc {
        size: 64 * 1024,
        native_memory_class: 3,
    };
    let mut previous_fences = Vec::new();

    for (stage, budget) in [
        (FailureStage::Event, ResidencyBudget::AllowOverBudget),
        (FailureStage::Wait, ResidencyBudget::DenyOverBudget),
        (FailureStage::SetEvent, ResidencyBudget::AllowOverBudget),
    ] {
        let heap = memory.heap(&desc).unwrap();
        // SAFETY: the new heap holds its initial reference and has never been used.
        unsafe { memory.evict_heap(&heap) }.unwrap();
        inject_failure(stage);
        let point = memory.enqueue_heap_residency(&heap, budget).unwrap();
        assert!(!super::test_support::registration_failure_is_armed());
        // SAFETY: native introspection leaves the private fence value unchanged.
        let receipt = unsafe { point.native_ref() }.clone();
        assert_ne!(receipt.fence, native.0.fence);
        assert_ne!(receipt.fence, native.0.multi_queue.fence);
        assert!(!previous_fences.contains(&receipt.fence));
        previous_fences.push(receipt.fence.clone());

        drop(heap);
        drop(point);
        let quarantine = native.0.abandoned_fence_events.lock().unwrap();
        if quarantine.is_empty() {
            // SAFETY: the copied receipt retains the real native enqueue fence.
            let completed = unsafe { receipt.fence.GetCompletedValue() };
            assert_ne!(completed, u64::MAX);
            assert!(
                completed >= receipt.value,
                "{stage:?}: pending owner was lost"
            );
        } else {
            assert_retained_pageable(&quarantine, &receipt);
        }
        drop(quarantine);

        // SAFETY: recover observation of the same accepted residency fence and value.
        let observation = unsafe { CompletionPoint::from_native(device.id(), receipt) };
        block(device.wait_completion(&observation)).unwrap();
        assert!(native.0.abandoned_fence_events.lock().unwrap().is_empty());
        println!("{stage:?}: accepted residency survived failed registration and receipt drop");
    }
}

#[test]
fn cancelling_a_pending_private_residency_fence_wait_preserves_observation() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    // SAFETY: private inspection of event ownership does not change the device.
    let native = unsafe { device.native_ref() };
    let (point, pageable) = controlled_pending_residency(native);
    let fence = point.fence.clone();
    register_residency(native, fence.clone(), point.value, pageable);
    // SAFETY: this private fence and its signal belong to this test device.
    let point = unsafe { CompletionPoint::from_native(device.id(), point) };
    {
        let mut wait = std::pin::pin!(device.wait_completion(&point));
        let mut context = Context::from_waker(Waker::noop());
        assert!(wait.as_mut().poll(&mut context).is_pending());
    }
    assert!(matches!(
        device.completion_status(&point),
        Ok(CompletionState::Pending)
    ));
    assert!(
        native
            .0
            .abandoned_fence_events
            .lock()
            .unwrap()
            .iter()
            .any(|entry| entry.fence == fence)
    );
    drop(point);
    // SAFETY: the fixture still owns the private native fence and its sole signal.
    assert_eq!(unsafe { fence.GetCompletedValue() }, 0);
    // SAFETY: the fixture owns the exclusive signal for this private fence.
    unsafe { fence.Signal(1) }.unwrap();
    // SAFETY: observe the same fence and value after dropping the initial receipt.
    let point =
        unsafe { CompletionPoint::from_native(device.id(), Dx12Completion { fence, value: 1 }) };
    block(device.wait_completion(&point)).unwrap();
    assert!(native.0.abandoned_fence_events.lock().unwrap().is_empty());
    println!(
        "controlled private residency fence: dropped pending wait and receipt, re-observed native completion"
    );
}

#[test]
fn failed_registration_quarantines_a_pending_residency_owner() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    // SAFETY: private inspection of event ownership does not change the device.
    let native = unsafe { device.native_ref() };
    for stage in [
        FailureStage::Event,
        FailureStage::Wait,
        FailureStage::SetEvent,
    ] {
        let (point, pageable) = controlled_pending_residency(native);
        inject_failure(stage);
        register_residency(native, point.fence.clone(), point.value, pageable);
        assert!(!super::test_support::registration_failure_is_armed());
        assert_retained_pageable(&native.0.abandoned_fence_events.lock().unwrap(), &point);
        // SAFETY: the only signal belongs to the test and represents completion
        // of this controlled registration; its pageable is still retained.
        unsafe { point.fence.Signal(point.value) }.unwrap();
        // SAFETY: observation owns the same private fixture fence and value.
        let observation = unsafe { CompletionPoint::from_native(device.id(), point) };
        block(device.wait_completion(&observation)).unwrap();
        assert!(native.0.abandoned_fence_events.lock().unwrap().is_empty());
        println!("{stage:?}: pending residency quarantine retained its pageable through recovery");
    }
}

fn assert_retained_pageable(
    events: &[super::super::fence_wait::AbandonedFenceEvent],
    point: &Dx12Completion,
) {
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].fence, point.fence);
    assert_eq!(events[0].value, point.value);
    assert!(events[0].retains_pageable());
}

fn controlled_pending_residency(
    native: &crate::backend::Dx12Device,
) -> (Dx12Completion, ID3D12Pageable) {
    // SAFETY: this test creates its own heap and a private native fence, with
    // an exclusive CPU signal. The controlled fence keeps registration pending.
    let mut heap: Option<ID3D12Heap> = None;
    let (pageable, fence) = unsafe {
        native
            .0
            .native
            .CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        CreationNodeMask: 1,
                        VisibleNodeMask: 1,
                        ..Default::default()
                    },
                    Alignment: u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                },
                &mut heap,
            )
            .unwrap();
        (
            heap.unwrap().cast::<ID3D12Pageable>().unwrap(),
            native
                .0
                .native
                .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                .unwrap(),
        )
    };
    (Dx12Completion { fence, value: 1 }, pageable)
}
