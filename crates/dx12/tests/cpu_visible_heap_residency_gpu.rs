//! CPU-visible placed heaps exclude residency changes while map leases are live.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn upload_and_readback_heap_map_leases_gate_residency() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let memory = device.memory().expect("placed memory");
    if !device.capabilities().cpu_visible_heap_residency {
        eprintln!("SKIP: CPU-visible heap residency unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    run_case(
        &device,
        &memory,
        lane,
        1,
        MemoryClass::Upload,
        BufferUsage::MAP_WRITE | BufferUsage::COPY_SRC,
        MapMode::Write,
    );
    run_case(
        &device,
        &memory,
        lane,
        2,
        MemoryClass::Readback,
        BufferUsage::MAP_READ | BufferUsage::COPY_DST,
        MapMode::Read,
    );
}

fn run_case(
    device: &Device<Dx12>,
    memory: &MemoryDomain<'_, Dx12>,
    lane: LaneId,
    class: u32,
    memory_class: MemoryClass,
    usage: BufferUsage,
    mode: MapMode,
) {
    let desc = BufferDesc {
        label: None,
        size: 64,
        usage,
        memory: memory_class,
    };
    let req = memory.buffer_requirements(&desc).unwrap();
    assert_eq!(req.native_type_bits, 1 << class);
    let offset = req.size.next_multiple_of(req.alignment);
    let heap = memory
        .heap(&HeapDesc {
            size: offset + req.size,
            native_memory_class: class,
        })
        .unwrap();
    let a = memory.place_buffer(&heap, 0, &desc).unwrap();
    let b = memory.place_buffer(&heap, offset, &desc).unwrap();
    let alias = memory.place_buffer(&heap, 0, &desc).unwrap();
    // SAFETY: no GPU work has accessed these newly created buffers.
    let mut map_a = unsafe { block(device.map_buffer(&a, 0..64, mode)).unwrap() };
    if mode == MapMode::Write {
        map_a.bytes_mut().unwrap().fill(0x5a);
        map_a.flush(0..64).unwrap();
    }
    // SAFETY: the buffers are idle. B's heap range is disjoint from A's.
    let map_b = unsafe { block(device.map_buffer(&b, 0..64, mode)).unwrap() };
    // SAFETY: no GPU accesses conflict. The two handles alias the same physical range.
    assert!(matches!(
        unsafe { block(device.map_buffer(&alias, 0..64, mode)) },
        Err(Error::InvalidState)
    ));
    drop(map_b);
    // Support reporting is factual; transitions are the operations excluded by live leases.
    memory.heap_residency_support(&heap).unwrap();
    assert!(matches!(
        memory.make_heap_resident(&heap),
        Err(Error::InvalidState)
    ));
    if device.capabilities().async_heap_residency {
        assert!(matches!(
            memory.enqueue_heap_residency(&heap, ResidencyBudget::AllowOverBudget),
            Err(Error::InvalidState)
        ));
    }
    if device.capabilities().residency_queue_waits {
        assert!(matches!(
            memory.enqueue_heap_residency_for_queue(&heap, ResidencyBudget::AllowOverBudget),
            Err(Error::InvalidState)
        ));
    }
    // SAFETY: this intentionally verifies the public map-lease gate before native eviction.
    assert!(matches!(
        unsafe { memory.evict_heap(&heap) },
        Err(Error::InvalidState)
    ));
    drop(map_a);
    let expected = if mode == MapMode::Read {
        marker(device, lane, &a, 0x31);
        0x31
    } else {
        0x5a
    };
    assert_bytes(device, &a, mode, expected);
    evict_and_check_mapping(device, memory, &heap, &a, mode);
    memory.make_heap_resident(&heap).unwrap();
    assert_bytes(device, &a, mode, expected);
    if device.capabilities().async_heap_residency {
        for budget in [
            ResidencyBudget::AllowOverBudget,
            ResidencyBudget::DenyOverBudget,
        ] {
            evict_and_check_mapping(device, memory, &heap, &a, mode);
            let point = memory.enqueue_heap_residency(&heap, budget).unwrap();
            block(device.wait_completion(&point)).unwrap();
            assert_bytes(device, &a, mode, expected);
            println!("{memory_class:?} retained {expected:#x} after {budget:?} page-in");
        }
    } else {
        eprintln!("SKIP: asynchronous CPU-visible heap residency unavailable");
    }
    println!(
        "{memory_class:?} heap permits disjoint maps and rejects overlap and live-map residency changes"
    );
}

fn evict_and_check_mapping(
    device: &Device<Dx12>,
    memory: &MemoryDomain<'_, Dx12>,
    heap: &MemoryHeap<Dx12>,
    buffer: &Buffer<Dx12>,
    mode: MapMode,
) {
    // SAFETY: the last use completed, all maps are released, and one ref is held.
    unsafe { memory.evict_heap(heap) }.unwrap();
    // SAFETY: the fixture has no conflicting GPU use or active map.
    assert!(matches!(
        unsafe { block(device.map_buffer(buffer, 0..64, mode)) },
        Err(Error::InvalidState)
    ));
}

fn marker(device: &Device<Dx12>, lane: LaneId, target: &Buffer<Dx12>, value: u8) {
    let source = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 64,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&source, 0, &[value; 64]).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &source,
                range: 0..64,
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
    encoder.copy_buffer(&source, 0, target, 0, 64).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: submit one command step on the lane it was recorded for.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 876400 + u64::from(value),
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the fixture exclusively owns the buffers and holds residency.
    let point = match unsafe {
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
        _ => panic!("marker rejected"),
    };
    block(device.wait_completion(&point)).unwrap();
}

fn assert_bytes(device: &Device<Dx12>, target: &Buffer<Dx12>, mode: MapMode, value: u8) {
    // SAFETY: the preceding GPU write or residency operation completed, and
    // no competing lease or GPU access exists.
    let map = unsafe { block(device.map_buffer(target, 0..64, mode)).unwrap() };
    assert_eq!(map.bytes(), &[value; 64]);
}
