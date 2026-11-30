//! Core residency capability and encoder-provenance admission tests.

use super::{support::NativeShared, *};
use std::cell::Cell;

thread_local! {
    static ENQUEUE_CALLS: Cell<u32> = const { Cell::new(0) };
}

impl MemoryBackend for NativeShared {
    type NativeHeap = Arc<()>;

    fn buffer_requirements(_: &Arc<()>, _: &BufferDesc) -> Result<MemoryRequirements> {
        Ok(MemoryRequirements {
            size: 64,
            alignment: 64,
            native_type_bits: 1,
            dedicated_only: false,
        })
    }
    fn texture_requirements(_: &Arc<()>, _: &TextureDesc) -> Result<MemoryRequirements> {
        unreachable!()
    }
    fn create_heap(_: &Arc<()>, _: &HeapDesc) -> Result<Arc<()>> {
        Ok(Arc::new(()))
    }
    fn place_buffer(_: &Arc<()>, _: &Arc<()>, _: u64, _: &BufferDesc) -> Result<Arc<()>> {
        Ok(Arc::new(()))
    }
    fn place_texture(_: &Arc<()>, _: &Arc<()>, _: u64, _: &TextureDesc) -> Result<Arc<()>> {
        unreachable!()
    }
    fn heap_residency_support(_: &Arc<()>, _: &Arc<()>) -> Result<()> {
        Ok(())
    }
    fn enqueue_heap_residency(_: &Arc<()>, _: &Arc<()>, _: ResidencyBudget) -> Result<Arc<()>> {
        ENQUEUE_CALLS.with(|calls| calls.set(calls.get() + 1));
        Ok(Arc::new(()))
    }
}

fn device(caps: DeviceCapabilities) -> Device<NativeShared> {
    // SAFETY: each fixture owns a fresh identity and the matching mock device.
    unsafe { Device::from_native(DeviceId::allocate().unwrap(), Arc::new(()), caps) }
}

#[test]
fn disabled_queue_residency_wait_rejects_before_backend_enqueue() {
    ENQUEUE_CALLS.with(|calls| calls.set(0));
    let mut caps = DeviceCapabilities::default();
    caps.placed_memory = true;
    caps.async_heap_residency = true;
    let device = device(caps);
    let memory = device.memory().unwrap();
    let heap = memory
        .heap(&HeapDesc {
            size: 64,
            native_memory_class: 0,
        })
        .unwrap();
    assert!(matches!(
        memory.enqueue_heap_residency_for_queue(&heap, ResidencyBudget::AllowOverBudget),
        Err(Error::Unsupported("residency queue waits"))
    ));
    ENQUEUE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
}

#[test]
fn encoder_residency_wait_rejects_foreign_point_before_backend_call() {
    ENQUEUE_CALLS.with(|calls| calls.set(0));
    let mut caps = DeviceCapabilities::default();
    caps.placed_memory = true;
    caps.async_heap_residency = true;
    caps.explicit_heap_residency = true;
    caps.residency_queue_waits = true;
    let owner = device(caps.clone());
    let memory = owner.memory().unwrap();
    let heap = memory
        .heap(&HeapDesc {
            size: 64,
            native_memory_class: 0,
        })
        .unwrap();
    let point = memory
        .enqueue_heap_residency_for_queue(&heap, ResidencyBudget::AllowOverBudget)
        .unwrap();
    let other = device(caps);
    let lane = LaneId {
        device: other.id(),
        ordinal: 0,
    };
    let mut encoder = CommandEncoder::new(&other, lane).unwrap();
    assert_eq!(encoder.wait_for_residency(&point), Err(Error::WrongDevice));
}
