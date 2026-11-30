//! Queue residency waits make restored placed buffers available without host gating.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
#[path = "support/mod.rs"]
mod support;
use support::block;

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    // SAFETY: the plan contains one private command list from the selected lane.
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
    // SAFETY: the caller orders accesses, including the recorded residency wait.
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
        _ => panic!("queue residency test submission rejected"),
    }
}

fn barrier<'a>(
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

#[test]
fn direct_and_compute_wait_for_same_heap_residency_point() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().async_heap_residency || !device.capabilities().residency_queue_waits {
        eprintln!("SKIP: queue residency waits unavailable");
        return;
    }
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
        .expect("DX12 publishes Compute lane")
        .id;
    let memory = device.memory().expect("placed memory");
    let desc = BufferDesc {
        label: None,
        size: 64,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    let req = memory.buffer_requirements(&desc).unwrap();
    let offset = req.size.next_multiple_of(req.alignment);
    let class = if req.native_type_bits & (1 << 3) != 0 {
        3
    } else {
        req.native_type_bits.trailing_zeros()
    };
    let heap = memory
        .heap(&HeapDesc {
            size: offset + req.size,
            native_memory_class: class,
        })
        .unwrap();
    let direct_buffer = memory.place_buffer(&heap, 0, &desc).unwrap();
    let compute_buffer = memory.place_buffer(&heap, offset, &desc).unwrap();
    let upload = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 128,
            usage: BufferUsage::MAP_WRITE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Upload,
        })
        .unwrap();
    let direct_read = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 64,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let compute_read = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 64,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    {
        // SAFETY: the upload buffer is new and has never been submitted.
        let mut map = unsafe { block(device.map_buffer(&upload, 0..128, MapMode::Write)).unwrap() };
        map.bytes_mut().unwrap()[0..64].fill(0x35);
        map.bytes_mut().unwrap()[64..128].fill(0xca);
        map.flush(0..128).unwrap();
    }
    let mut init = device.encoder(direct).unwrap();
    init.transition_resources(&[
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &upload,
                range: 0..128,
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
        }),
        barrier(
            &direct_buffer,
            BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
        ),
        barrier(
            &compute_buffer,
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
    init.copy_buffer(&upload, 0, &direct_buffer, 0, 64).unwrap();
    init.copy_buffer(&upload, 64, &compute_buffer, 0, 64)
        .unwrap();
    init.transition_resources(&[
        barrier(
            &direct_buffer,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
        ),
        barrier(
            &compute_buffer,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
        ),
    ])
    .unwrap();
    let point = submit(&device, direct, 876300, init.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: initialization completed and subsequent queue work waits for residency.
    unsafe { memory.evict_heap(&heap).unwrap() };
    let residency = memory
        .enqueue_heap_residency_for_queue(&heap, ResidencyBudget::AllowOverBudget)
        .unwrap();
    let other = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(matches!(
        other
            .memory()
            .unwrap()
            .enqueue_heap_residency_for_queue(&heap, ResidencyBudget::AllowOverBudget),
        Err(Error::WrongDevice)
    ));
    let mut direct_encoder = device.encoder(direct).unwrap();
    direct_encoder.wait_for_residency(&residency).unwrap();
    direct_encoder
        .transition_resources(&[barrier(
            &direct_buffer,
            BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    direct_encoder
        .copy_buffer(&direct_buffer, 0, &direct_read, 0, 64)
        .unwrap();
    let direct_ticket = direct_encoder.readback_buffer(&direct_read, 0..64).unwrap();
    let mut compute_encoder = device.encoder(compute).unwrap();
    compute_encoder.wait_for_residency(&residency).unwrap();
    compute_encoder
        .transition_resources(&[barrier(
            &compute_buffer,
            BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    compute_encoder
        .copy_buffer(&compute_buffer, 0, &compute_read, 0, 64)
        .unwrap();
    let compute_ticket = compute_encoder
        .readback_buffer(&compute_read, 0..64)
        .unwrap();
    let direct_point = submit(&device, direct, 876301, direct_encoder.finish().unwrap());
    let compute_point = submit(&device, compute, 876302, compute_encoder.finish().unwrap());
    block(device.wait_completion(&direct_point)).unwrap();
    block(device.wait_completion(&compute_point)).unwrap();
    // SAFETY: the Direct point covers its ticket and no later work writes it.
    assert_eq!(
        unsafe {
            block(device.read_after(direct_ticket, &direct_point))
                .unwrap()
                .bytes
        },
        vec![0x35; 64]
    );
    // SAFETY: the Compute point covers its independent ticket.
    assert_eq!(
        unsafe {
            block(device.read_after(compute_ticket, &compute_point))
                .unwrap()
                .bytes
        },
        vec![0xca; 64]
    );
    println!("direct and compute waited on one residency point before host observation");
}
