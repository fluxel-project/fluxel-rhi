//! Committed-resource residency keeps native pageables alive past public handles.

use super::{FailureStage, inject_failure, register_residency};
use crate::backend::{Dx12, Dx12Instance, encoder::Dx12Completion};
use fluxel_rhi_core::api::*;
use std::sync::Arc;
use windows::{
    Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Fence, ID3D12Pageable},
    core::Interface,
};

#[path = "../support.rs"]
mod support;
use support::block;

#[test]
fn public_committed_enqueues_remain_observable_after_handle_and_receipt_drop() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().committed_resource_residency
        || !device.capabilities().async_heap_residency
    {
        eprintln!("SKIP: committed asynchronous residency unavailable");
        return;
    }
    let memory = device.memory().expect("DX12 memory domain");
    let buffer = memory
        .committed_buffer(&BufferDesc {
            label: None,
            size: 64,
            usage: BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    memory
        .committed_residency_support(ResidencyResource::Buffer(&buffer))
        .unwrap();
    // SAFETY: the fresh committed buffer has no submitted uses and owns its initial reference.
    unsafe {
        memory
            .evict_committed(ResidencyResource::Buffer(&buffer))
            .unwrap()
    };
    inject_failure(FailureStage::Event);
    let point = memory
        .enqueue_committed_residency(
            ResidencyResource::Buffer(&buffer),
            ResidencyBudget::AllowOverBudget,
        )
        .unwrap();
    assert!(!super::test_support::registration_failure_is_armed());
    // SAFETY: retain only the accepted operation's fence and value for observation.
    let receipt = unsafe { point.native_ref() }.clone();
    drop(buffer);
    drop(point);
    observe_actual_enqueue_after_drop(&device, &receipt, "buffer");

    let texture = memory
        .committed_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    memory
        .committed_residency_support(ResidencyResource::Texture(&texture))
        .unwrap();
    // SAFETY: the fresh committed texture has no submitted uses and owns its initial reference.
    unsafe {
        memory
            .evict_committed(ResidencyResource::Texture(&texture))
            .unwrap()
    };
    inject_failure(FailureStage::Event);
    let point = memory
        .enqueue_committed_residency(
            ResidencyResource::Texture(&texture),
            ResidencyBudget::DenyOverBudget,
        )
        .unwrap();
    assert!(!super::test_support::registration_failure_is_armed());
    // SAFETY: retain only the accepted operation's fence and value for observation.
    let receipt = unsafe { point.native_ref() }.clone();
    drop(texture);
    drop(point);
    observe_actual_enqueue_after_drop(&device, &receipt, "texture");
}

#[test]
fn pending_retirement_quarantine_retains_committed_resource_pageables() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().committed_resource_residency {
        eprintln!("SKIP: committed residency unavailable");
        return;
    }
    let memory = device.memory().expect("DX12 memory domain");
    // SAFETY: inspect the owning device and create a private fence on it.
    let native = unsafe { device.native_ref() };

    let buffer = memory
        .committed_buffer(&BufferDesc {
            label: None,
            size: 64,
            usage: BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    // SAFETY: the public buffer owns this native state while it is borrowed.
    let buffer_native = unsafe { buffer.native_ref() };
    let buffer_dropped = Arc::downgrade(&buffer_native.mapped);
    let buffer_pageable = buffer_native.resource.cast::<ID3D12Pageable>().unwrap();
    let buffer_fence = quarantine_pending_pageable(native, buffer_pageable);
    drop(buffer);
    assert!(buffer_dropped.upgrade().is_none());
    complete_pending_pageable(&device, native, buffer_fence, "buffer");

    let texture = memory
        .committed_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    // SAFETY: the public texture owns this native state while it is borrowed.
    let texture_native = unsafe { texture.native_ref() };
    let texture_dropped = Arc::downgrade(&texture_native.0);
    let texture_pageable = texture_native.0.resource.cast::<ID3D12Pageable>().unwrap();
    let texture_fence = quarantine_pending_pageable(native, texture_pageable);
    drop(texture);
    assert!(texture_dropped.upgrade().is_none());
    complete_pending_pageable(&device, native, texture_fence, "texture");
}

fn observe_actual_enqueue_after_drop(device: &Device<Dx12>, receipt: &Dx12Completion, label: &str) {
    // SAFETY: inspect the device's own queue fences and retirement records.
    let native = unsafe { device.native_ref() };
    assert_ne!(receipt.fence, native.0.fence);
    assert_ne!(receipt.fence, native.0.multi_queue.fence);
    let retained = native
        .0
        .abandoned_fence_events
        .lock()
        .unwrap()
        .iter()
        .any(|entry| {
            entry.fence == receipt.fence && entry.value == receipt.value && entry.retains_pageable()
        });
    if !retained {
        // A real EnqueueMakeResident may complete before its forced observer
        // registration failure runs. It needs no pending owner retention, but
        // its private fence must still remain independently observable.
        // SAFETY: the retained receipt owns this live native fence.
        let completed = unsafe { receipt.fence.GetCompletedValue() };
        assert_ne!(completed, u64::MAX);
        assert!(completed >= receipt.value);
    }
    // SAFETY: the copied point came from a real enqueue on this same device.
    let observation = unsafe { CompletionPoint::from_native(device.id(), receipt.clone()) };
    block(device.wait_completion(&observation)).unwrap();
    assert!(native.0.abandoned_fence_events.lock().unwrap().is_empty());
    println!("committed {label} enqueue remained observable after public handle drop");
}

fn quarantine_pending_pageable(
    native: &crate::backend::Dx12Device,
    pageable: ID3D12Pageable,
) -> ID3D12Fence {
    // SAFETY: the fixture creates and owns a private fence on this device.
    let fence = unsafe {
        native
            .0
            .native
            .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
    }
    .unwrap();
    inject_failure(FailureStage::Event);
    register_residency(native, fence.clone(), 1, pageable);
    assert!(!super::test_support::registration_failure_is_armed());
    fence
}

fn complete_pending_pageable(
    device: &Device<Dx12>,
    native: &crate::backend::Dx12Device,
    fence: ID3D12Fence,
    label: &str,
) {
    assert!(
        native
            .0
            .abandoned_fence_events
            .lock()
            .unwrap()
            .iter()
            .any(|entry| entry.fence == fence && entry.value == 1 && entry.retains_pageable())
    );
    // SAFETY: this fixture owns the only signal for its private pending fence.
    unsafe { fence.Signal(1) }.unwrap();
    // SAFETY: the point observes the fixture's private fence and its exact signal.
    let observation =
        unsafe { CompletionPoint::from_native(device.id(), Dx12Completion { fence, value: 1 }) };
    block(device.wait_completion(&observation)).unwrap();
    assert!(native.0.abandoned_fence_events.lock().unwrap().is_empty());
    println!("pending committed {label} pageable remained retained until its fence completed");
}
