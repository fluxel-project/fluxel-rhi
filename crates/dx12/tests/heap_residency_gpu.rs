//! Synchronous residency of an explicit DX12 heap with completed uses on both lanes.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const SIZE: u64 = 256;
const IDLE: BufferUses = BufferUses {
    stages: StageMask::EMPTY,
    accesses: AccessMask::EMPTY,
};
const COPY_READ: BufferUses = BufferUses {
    stages: StageMask::COPY,
    accesses: AccessMask::COPY_READ,
};

#[test]
fn default_heap_keeps_contents_after_balanced_residency_operations() {
    let instance = Dx12Instance::new().unwrap();
    let device = block(instance.open_default()).unwrap();
    let foreign = block(instance.open_default()).unwrap();
    let memory = device.memory().unwrap();
    let foreign_memory = foreign.memory().unwrap();
    let lanes = [LaneClass::Graphics, LaneClass::Compute].map(|class| {
        device
            .lanes()
            .iter()
            .find(|lane| lane.class == class)
            .unwrap()
            .id
    });
    let desc = BufferDesc {
        label: Some("explicit heap residency fixture".into()),
        size: SIZE,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    let requirements = memory.buffer_requirements(&desc).unwrap();
    assert_ne!(requirements.native_type_bits & (1 << 3), 0);
    let heap = memory
        .heap(&HeapDesc {
            size: requirements.size,
            native_memory_class: 3,
        })
        .unwrap();
    let buffer = memory.place_buffer(&heap, 0, &desc).unwrap();
    memory.heap_residency_support(&heap).unwrap();
    assert_eq!(
        foreign_memory.heap_residency_support(&heap),
        Err(Error::WrongDevice)
    );
    assert_eq!(
        foreign_memory.make_heap_resident(&heap),
        Err(Error::WrongDevice)
    );
    // SAFETY: the heap holds its initial reference and has no recorded use.
    assert_eq!(
        unsafe { foreign_memory.evict_heap(&heap) },
        Err(Error::WrongDevice)
    );

    let expected: Vec<u8> = (0..SIZE).map(|index| (index * 29 + 31) as u8).collect();
    let mut write = device.encoder(lanes[0]).unwrap();
    write
        .transition_resources(&[ResourceTransition::Aliasing {
            before: None,
            after: Some(AliasedResource::Buffer(&buffer)),
        }])
        .unwrap();
    write.write_buffer(&buffer, 0, &expected).unwrap();
    let point = submit(&device, lanes[0], 51_600, write.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    assert_eq!(read(&device, lanes[0], 51_601, &buffer), expected);

    memory.make_heap_resident(&heap).unwrap();
    // SAFETY: the first lane has completed and the heap holds two references.
    // Release the added reference while retaining the initial resident state.
    unsafe { memory.evict_heap(&heap) }.unwrap();
    assert_eq!(read(&device, lanes[1], 51_602, &buffer), expected);

    // SAFETY: both lanes have completed every use of this heap. The fixture
    // holds the remaining reference and records its next use only after restoration.
    unsafe { memory.evict_heap(&heap) }.unwrap();
    memory.make_heap_resident(&heap).unwrap();
    for (index, lane) in lanes.into_iter().enumerate() {
        assert_eq!(
            read(&device, lane, 51_603 + index as u64, &buffer),
            expected
        );
    }
    println!(
        "explicit default heap retained {SIZE} bytes across graphics and compute after evict and restore"
    );
}

#[test]
fn explicit_cpu_visible_heaps_report_residency_support() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let memory = device.memory().unwrap();
    for (class, memory_class, usage) in [
        (
            1,
            MemoryClass::Upload,
            BufferUsage::MAP_WRITE | BufferUsage::COPY_SRC,
        ),
        (
            2,
            MemoryClass::Readback,
            BufferUsage::MAP_READ | BufferUsage::COPY_DST,
        ),
    ] {
        let requirements = memory
            .buffer_requirements(&BufferDesc {
                label: None,
                size: SIZE,
                usage,
                memory: memory_class,
            })
            .unwrap();
        assert_eq!(requirements.native_type_bits, 1 << class);
        let heap = memory
            .heap(&HeapDesc {
                size: requirements.size,
                native_memory_class: class,
            })
            .unwrap();
        memory.heap_residency_support(&heap).unwrap();
        println!("{memory_class:?} heap supports explicitly managed residency");
    }
}

fn read(device: &Device<Dx12>, lane: LaneId, ordinal: u64, buffer: &Buffer<Dx12>) -> Vec<u8> {
    let transition = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..SIZE,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[transition(IDLE, COPY_READ)])
        .unwrap();
    let ticket = encoder.readback_buffer(buffer, 0..SIZE).unwrap();
    encoder
        .transition_resources(&[transition(COPY_READ, IDLE)])
        .unwrap();
    let point = submit(device, lane, ordinal, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the completed checkpoint covers the copy recorded on this lane.
    unsafe { block(device.read_after(ticket, &point)).unwrap().bytes }
}

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    // SAFETY: the one-step plan is bound once to this device's recording lane.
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
    // SAFETY: the recorded list was created by this device on exactly this lane.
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
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("heap residency command list rejected");
    };
    receipt.checkpoints.into_iter().next().unwrap().point
}
