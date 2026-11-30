//! Public async explicit-heap residency preserves placed-buffer contents.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::{sync::Arc, time::Duration};

#[path = "support/native_queue_gate.rs"]
mod native_queue_gate;
#[path = "support/mod.rs"]
mod support;
use support::block;

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    // SAFETY: the sole step uses the lane of this device's recorded work.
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
    // SAFETY: the submission consumes the work once on its recording lane.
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
        _ => panic!("residency submission rejected"),
    }
}

#[test]
fn native_residency_completion_leaves_both_queue_checkpoints_pending() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().async_heap_residency {
        eprintln!("SKIP: async explicit heap residency unavailable");
        return;
    }
    let memory = device.memory().unwrap();
    let heaps = [
        ResidencyBudget::AllowOverBudget,
        ResidencyBudget::DenyOverBudget,
    ]
    .map(|budget| {
        let heap = memory
            .heap(&HeapDesc {
                size: 64 * 1024,
                native_memory_class: 3,
            })
            .unwrap();
        // SAFETY: no work uses either newly created heap, and each owns its initial reference.
        unsafe { memory.evict_heap(&heap) }.unwrap();
        (heap, budget)
    });

    let mut gates = [
        native_queue_gate::Gate::new(&device),
        native_queue_gate::Gate::new(&device),
    ];
    let checkpoints = [LaneClass::Graphics, LaneClass::Compute].map(|class| {
        let index = usize::from(class == LaneClass::Compute);
        let lane = device
            .lanes()
            .iter()
            .find(|lane| lane.class == class)
            .unwrap()
            .id;
        let mut encoder = device.encoder(lane).unwrap();
        gates[index].record_wait(&device, &mut encoder);
        submit(
            &device,
            lane,
            876_220 + index as u64,
            encoder.finish().unwrap(),
        )
    });
    for checkpoint in &checkpoints {
        assert!(matches!(
            device.completion_status(checkpoint),
            Ok(CompletionState::Pending)
        ));
    }

    let points = heaps
        .each_ref()
        .map(|(heap, budget)| memory.enqueue_heap_residency(heap, *budget).unwrap());
    for point in &points {
        block(device.wait_completion_timeout(point, Duration::from_secs(3))).unwrap();
        assert!(matches!(
            device.completion_status(point),
            Ok(CompletionState::Complete)
        ));
        for checkpoint in &checkpoints {
            assert!(matches!(
                device.completion_status(checkpoint),
                Ok(CompletionState::Pending)
            ));
        }
    }
    println!("both residency enqueues completed with Direct and Compute checkpoints still pending");
    for (gate, checkpoint) in gates.iter_mut().zip(&checkpoints) {
        gate.release();
        block(device.wait_completion(checkpoint)).unwrap();
    }
}

#[test]
fn async_explicit_heap_residency_preserves_placed_buffer() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().async_heap_residency || !device.capabilities().explicit_heap_residency
    {
        eprintln!("SKIP: async explicit heap residency unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let memory = device.memory().expect("placed memory capability");
    for (ordinal, budget, expected) in [
        (876200, ResidencyBudget::AllowOverBudget, 0x31u8),
        (876210, ResidencyBudget::DenyOverBudget, 0xa7u8),
    ] {
        run_case(&device, &memory, lane, ordinal, budget, expected);
    }
}

fn run_case(
    device: &Device<Dx12>,
    memory: &MemoryDomain<'_, Dx12>,
    lane: LaneId,
    ordinal: u64,
    budget: ResidencyBudget,
    expected: u8,
) {
    let desc = BufferDesc {
        label: None,
        size: 64,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    let requirements = memory.buffer_requirements(&desc).unwrap();
    let class = if requirements.native_type_bits & (1 << 3) != 0 {
        3
    } else {
        requirements.native_type_bits.trailing_zeros()
    };
    let heap = memory
        .heap(&HeapDesc {
            size: requirements.size,
            native_memory_class: class,
        })
        .unwrap();
    let placed = memory.place_buffer(&heap, 0, &desc).unwrap();
    let upload = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 64,
            usage: BufferUsage::MAP_WRITE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Upload,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 64,
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    {
        // SAFETY: the newly created allocation has no recorded or in-flight uses.
        let mut mapped =
            unsafe { block(device.map_buffer(&upload, 0..64, MapMode::Write)).unwrap() };
        mapped.bytes_mut().unwrap().fill(expected);
        mapped.flush(0..64).unwrap();
    }
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[
            buffer_barrier(
                &upload,
                BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            ),
            buffer_barrier(
                &placed,
                BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
            ),
        ])
        .unwrap();
    encoder.copy_buffer(&upload, 0, &placed, 0, 64).unwrap();
    encoder
        .transition_resources(&[buffer_barrier(
            &placed,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&placed, 0, &readback, 0, 64).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..64).unwrap();
    let point = submit(device, lane, ordinal, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: completion covers the first current readback copy.
    assert_eq!(
        unsafe { block(device.read_after(ticket, &point)).unwrap().bytes },
        vec![expected; 64]
    );
    // SAFETY: the completion covers every use of this heap and no use occurs before restore.
    unsafe { memory.evict_heap(&heap).unwrap() };
    let point = memory.enqueue_heap_residency(&heap, budget).unwrap();
    block(device.wait_completion(&point)).unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    encoder.copy_buffer(&placed, 0, &readback, 0, 64).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..64).unwrap();
    let point = submit(device, lane, ordinal + 1, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: completion covers the restored placed-buffer readback.
    assert_eq!(
        unsafe { block(device.read_after(ticket, &point)).unwrap().bytes },
        vec![expected; 64]
    );
    println!("async heap residency {budget:?} preserved {expected:#x} after host-gated restore");
}

fn buffer_barrier<'a>(
    buffer: &'a Buffer<Dx12>,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..64,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}
