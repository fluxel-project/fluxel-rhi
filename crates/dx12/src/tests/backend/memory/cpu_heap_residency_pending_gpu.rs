//! CPU-visible explicit heaps reject maps while an accepted page-in is pending.

use super::{Dx12, cpu_residency::CpuHeapAccess};
use crate::{Dx12Instance, backend::encoder::Dx12Completion};
use fluxel_rhi_core::api::*;
use std::{
    future::Future,
    task::{Context, Waker},
};
use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Fence};

#[path = "../support.rs"]
mod support;
use support::block;

const SIZE: u64 = 64;

#[test]
fn accepted_upload_page_in_recovers_map_after_receipt_drop() {
    let Some(device) = open() else { return };
    let memory = device.memory().expect("DX12 memory domain");
    let (heap, buffer) = placed_buffer(
        &memory,
        MemoryClass::Upload,
        BufferUsage::MAP_WRITE | BufferUsage::COPY_SRC,
    );
    // SAFETY: the fresh heap owns its initial reference and has no recorded uses.
    unsafe { memory.evict_heap(&heap).unwrap() };
    let point = memory
        .enqueue_heap_residency(&heap, ResidencyBudget::AllowOverBudget)
        .unwrap();
    // SAFETY: keep observation of the real operation's original fence and value.
    let receipt = unsafe { point.native_ref() }.clone();
    drop(point);

    // SAFETY: there are no recorded GPU accesses. Mapping still requires page-in.
    let first_map = unsafe { block(device.map_buffer(&buffer, 0..SIZE, MapMode::Write)) };
    match first_map {
        Ok(map) => drop(map),
        Err(Error::InvalidState) => {
            // The state retains its native fence even when public observation
            // is cancelled, so completion recovers later mapping admission.
            // SAFETY: the copied point names the accepted operation on this device.
            let observation = unsafe { CompletionPoint::from_native(device.id(), receipt) };
            block(device.wait_completion(&observation)).unwrap();
            assert_mappable(&device, &buffer, MapMode::Write);
        }
        Err(error) => panic!("accepted Upload residency rejected mapping: {error:?}"),
    }
    // SAFETY: no map or GPU work remains; this releases the async reference.
    unsafe { memory.evict_heap(&heap).unwrap() };
    println!("accepted Upload page-in recovered mapping after receipt drop");
}

#[test]
fn controlled_pending_page_in_blocks_cpu_maps_and_failed_enqueue_preserves_access() {
    let Some(device) = open() else { return };
    let memory = device.memory().expect("DX12 memory domain");
    for (memory_class, usage, mode) in [
        (
            MemoryClass::Upload,
            BufferUsage::MAP_WRITE | BufferUsage::COPY_SRC,
            MapMode::Write,
        ),
        (
            MemoryClass::Readback,
            BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            MapMode::Read,
        ),
    ] {
        let (heap, buffer) = placed_buffer(&memory, memory_class, usage);
        // SAFETY: borrow allocation-local test state from the live placed buffer.
        let access = unsafe { buffer.native_ref() }
            .cpu_heap_access
            .as_ref()
            .expect("CPU-visible placed buffer access")
            .0
            .clone();
        assert!(matches!(
            access.enqueue(|| Err(Error::Backend("injected CPU heap enqueue failure".into()))),
            Err(Error::Backend(_))
        ));
        assert_one_reference(&access, &device, &buffer, mode);
        assert!(matches!(
            access.make_resident(|| Err(Error::Backend("injected CPU heap make failure".into()))),
            Err(Error::Backend(_))
        ));
        assert_one_reference(&access, &device, &buffer, mode);
        assert!(matches!(
            access.evict(|| Err(Error::Backend("injected CPU heap evict failure".into()))),
            Err(Error::Backend(_))
        ));
        assert_one_reference(&access, &device, &buffer, mode);

        let fence = private_fence(&device);
        let completion = access
            .enqueue(|| {
                Ok(Dx12Completion {
                    fence: fence.clone(),
                    value: 1,
                })
            })
            .unwrap();
        // This controlled fence is intentionally not an actual native page-in:
        // it isolates CpuHeapAccess pending/cancellation state from driver timing.
        // SAFETY: this device owns the controlled completion and its only signal.
        let receipt = unsafe { CompletionPoint::<Dx12>::from_native(device.id(), completion) };
        {
            // SAFETY: no GPU access or later writer exists for this buffer.
            let future = unsafe { device.map_buffer_after(&buffer, 0..SIZE, mode, &receipt) };
            let mut wait = Box::pin(future);
            let mut context = Context::from_waker(Waker::noop());
            assert!(wait.as_mut().poll(&mut context).is_pending());
        }
        // Cancelling host observation cannot cancel the state-owned fence.
        drop(receipt);
        assert_unmappable(&device, &buffer, mode);
        assert_eq!(memory.make_heap_resident(&heap), Err(Error::InvalidState));
        // SAFETY: this intentionally checks admission while the state rejects
        // the operation before any native eviction is attempted.
        assert_eq!(
            unsafe { memory.evict_heap(&heap) },
            Err(Error::InvalidState)
        );
        assert!(matches!(
            memory.enqueue_heap_residency(&heap, ResidencyBudget::DenyOverBudget),
            Err(Error::InvalidState)
        ));

        // SAFETY: this fixture owns the only signal for the controlled fence.
        unsafe { fence.Signal(1) }.unwrap();
        assert_mappable(&device, &buffer, mode);
        access.evict(|| Ok(())).unwrap();
        assert_one_reference(&access, &device, &buffer, mode);
        println!("{memory_class:?} controlled pending page-in blocked and then recovered mapping");
    }
}

fn assert_one_reference(
    access: &CpuHeapAccess,
    device: &Device<Dx12>,
    buffer: &Buffer<Dx12>,
    mode: MapMode,
) {
    assert_mappable(device, buffer, mode);
    // Model one release without disturbing the real heap's initial native
    // reference. A failed callback must leave exactly the original reference.
    access.evict(|| Ok(())).unwrap();
    assert_unmappable(device, buffer, mode);
    assert_eq!(
        access.evict(|| panic!("zero references must stop before the native call")),
        Err(Error::InvalidState)
    );
    access.make_resident(|| Ok(())).unwrap();
    assert_mappable(device, buffer, mode);
}

fn assert_mappable(device: &Device<Dx12>, buffer: &Buffer<Dx12>, mode: MapMode) {
    // SAFETY: these fixtures record no GPU accesses and keep no other live map.
    drop(unsafe { block(device.map_buffer(buffer, 0..SIZE, mode)) }.unwrap());
}

fn assert_unmappable(device: &Device<Dx12>, buffer: &Buffer<Dx12>, mode: MapMode) {
    // SAFETY: there are no conflicting accesses, regardless of admission.
    let result = unsafe { block(device.map_buffer(buffer, 0..SIZE, mode)) };
    assert!(matches!(result, Err(Error::InvalidState)));
}

fn open() -> Option<Device<Dx12>> {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().cpu_visible_heap_residency
        || !device.capabilities().async_heap_residency
    {
        eprintln!("SKIP: asynchronous CPU-visible heap residency unavailable");
        return None;
    }
    Some(device)
}

fn placed_buffer(
    memory: &MemoryDomain<'_, Dx12>,
    memory_class: MemoryClass,
    usage: BufferUsage,
) -> (MemoryHeap<Dx12>, Buffer<Dx12>) {
    let desc = BufferDesc {
        label: None,
        size: SIZE,
        usage,
        memory: memory_class,
    };
    let requirements = memory.buffer_requirements(&desc).unwrap();
    let heap = memory
        .heap(&HeapDesc {
            size: requirements.size,
            native_memory_class: requirements.native_type_bits.trailing_zeros(),
        })
        .unwrap();
    let buffer = memory.place_buffer(&heap, 0, &desc).unwrap();
    (heap, buffer)
}

fn private_fence(device: &Device<Dx12>) -> ID3D12Fence {
    // SAFETY: the fixture creates this fence on its private device and is the
    // sole signaler for the controlled pending transition.
    unsafe {
        device
            .native_ref()
            .0
            .native
            .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
    }
    .unwrap()
}
