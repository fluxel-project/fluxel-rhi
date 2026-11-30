//! Placed CPU-visible buffer mapping and residency after native device removal.

use super::*;

pub(super) struct CpuVisibleHeap {
    heap: MemoryHeap<Dx12>,
    buffer: Buffer<Dx12>,
    async_point: Option<CompletionPoint<Dx12>>,
    mode: MapMode,
}

pub(super) fn prepare(device: &Device<Dx12>) -> Option<[CpuVisibleHeap; 2]> {
    if !device.capabilities().cpu_visible_heap_residency {
        eprintln!("SKIP: explicit CPU-visible heap residency unavailable");
        return None;
    }
    let memory = device.memory().unwrap();
    Some(
        [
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
        ]
        .map(|(class, usage, mode)| {
            let desc = BufferDesc {
                label: None,
                size: 64,
                usage,
                memory: class,
            };
            let requirements = memory.buffer_requirements(&desc).unwrap();
            let heap = memory
                .heap(&HeapDesc {
                    size: requirements.size,
                    native_memory_class: requirements.native_type_bits.trailing_zeros(),
                })
                .unwrap();
            let buffer = memory.place_buffer(&heap, 0, &desc).unwrap();
            // SAFETY: the new buffer has no GPU accesses. Unmap before removal.
            let lease = unsafe { block(device.map_buffer(&buffer, 0..64, mode)) }.unwrap();
            drop(lease);

            let async_point = device.capabilities().async_heap_residency.then(|| {
                memory
                    .enqueue_heap_residency(&heap, ResidencyBudget::AllowOverBudget)
                    .unwrap()
            });
            CpuVisibleHeap {
                heap,
                buffer,
                async_point,
                mode,
            }
        }),
    )
}

impl CpuVisibleHeap {
    pub(super) fn assert_removed(&self, device: &Device<Dx12>) {
        let memory = device.memory().unwrap();
        assert_lost(
            memory.heap_residency_support(&self.heap),
            "CPU-visible heap support",
        );
        assert_lost(
            memory.make_heap_resident(&self.heap),
            "CPU-visible make resident",
        );
        // SAFETY: this heap still holds its initial residency reference. It has
        // no GPU accesses or native map leases.
        assert_lost(
            unsafe { memory.evict_heap(&self.heap) },
            "CPU-visible eviction",
        );
        // SAFETY: the buffer never crossed the GPU queue.
        let attempt = unsafe { block(device.map_buffer(&self.buffer, 0..64, self.mode)) };
        assert_lost(attempt, "CPU-visible direct mapping");
        if let Some(point) = &self.async_point {
            assert!(matches!(
                device.completion_status(point),
                Ok(CompletionState::Failed(Error::DeviceLost))
            ));
            assert_lost(
                memory.enqueue_heap_residency(&self.heap, ResidencyBudget::AllowOverBudget),
                "CPU-visible async residency",
            );
            // SAFETY: no GPU access can conflict with this mapping attempt.
            let attempt =
                unsafe { block(device.map_buffer_after(&self.buffer, 0..64, self.mode, point)) };
            assert_lost(attempt, "CPU-visible mapping after residency point");
        }
        if device.capabilities().residency_queue_waits {
            assert_lost(
                memory
                    .enqueue_heap_residency_for_queue(&self.heap, ResidencyBudget::DenyOverBudget),
                "CPU-visible async residency for queue",
            );
        }
        println!(
            "explicit CPU-visible {:?} mapping and residency rejected after removal",
            self.mode
        );
    }
}
