//! Committed-buffer residency preservation and queue-wait witnesses.

use super::*;

const SIZE: u64 = 64;
const COMMON: BufferUses = BufferUses {
    stages: StageMask::EMPTY,
    accesses: AccessMask::EMPTY,
};
const COPY_READ: BufferUses = BufferUses {
    stages: StageMask::COPY,
    accesses: AccessMask::COPY_READ,
};

#[test]
fn committed_buffer_sync_and_async_residency_preserve_bytes() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().committed_resource_residency {
        eprintln!("SKIP: committed residency unavailable");
        return;
    }
    let memory = device.memory().unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    for (value, budget) in [
        (0x47, ResidencyBudget::AllowOverBudget),
        (0xc2, ResidencyBudget::DenyOverBudget),
    ] {
        let buffer = initialized(&device, &memory, lane, value);
        roundtrip(&device, lane, &buffer, value);
        // SAFETY: the preceding roundtrip completion covers all buffer uses.
        unsafe {
            memory
                .evict_committed(ResidencyResource::Buffer(&buffer))
                .unwrap()
        };
        memory
            .make_committed_resident(ResidencyResource::Buffer(&buffer))
            .unwrap();
        roundtrip(&device, lane, &buffer, value);
        if !device.capabilities().async_heap_residency {
            eprintln!("SKIP: asynchronous committed residency unavailable");
            continue;
        }
        // SAFETY: the second readback completed before the next eviction.
        unsafe {
            memory
                .evict_committed(ResidencyResource::Buffer(&buffer))
                .unwrap()
        };
        let point = memory
            .enqueue_committed_residency(ResidencyResource::Buffer(&buffer), budget)
            .unwrap();
        block(device.wait_completion(&point)).unwrap();
        roundtrip(&device, lane, &buffer, value);
        println!("committed buffer {budget:?} preserved {value:#x}");
    }
}

#[test]
fn committed_buffer_queue_residency_wait_orders_direct_and_compute() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().committed_resource_residency
        || !device.capabilities().async_heap_residency
        || !device.capabilities().residency_queue_waits
    {
        eprintln!("SKIP: committed queue residency waits unavailable");
        return;
    }
    let memory = device.memory().unwrap();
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
    let buffer = initialized(&device, &memory, direct, 0x6d);
    // SAFETY: initialization completed and all further uses wait for residency.
    unsafe { memory.evict_committed(ResidencyResource::Buffer(&buffer)) }.unwrap();
    let residency = memory
        .enqueue_committed_residency_for_queue(
            ResidencyResource::Buffer(&buffer),
            ResidencyBudget::AllowOverBudget,
        )
        .unwrap();
    let mut direct_encoder = device.encoder(direct).unwrap();
    direct_encoder.wait_for_residency(&residency).unwrap();
    let direct_point = submit(&device, direct, direct_encoder.finish().unwrap());
    let mut compute_encoder = device.encoder(compute).unwrap();
    compute_encoder.wait_for_residency(&residency).unwrap();
    let ticket = encode_readback(&device, &mut compute_encoder, &buffer);
    let compute_point = submit(&device, compute, compute_encoder.finish().unwrap());
    block(device.wait_completion(&direct_point)).unwrap();
    block(device.wait_completion(&compute_point)).unwrap();
    // SAFETY: the Compute completion covers the copy and no work reuses its staging storage.
    let actual = unsafe { block(device.read_after(ticket, &compute_point)) }.unwrap();
    assert_eq!(actual.bytes, [0x6d; SIZE as usize]);
    println!("direct marker and compute read both waited for committed residency point");
}

fn initialized(
    device: &Device<Dx12>,
    memory: &MemoryDomain<'_, Dx12>,
    lane: LaneId,
    value: u8,
) -> Buffer<Dx12> {
    let desc = BufferDesc {
        label: None,
        size: SIZE,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    let buffer = memory.committed_buffer(&desc).unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&buffer, 0, &[value; SIZE as usize])
        .unwrap();
    let point = submit(device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    buffer
}

fn roundtrip(device: &Device<Dx12>, lane: LaneId, buffer: &Buffer<Dx12>, value: u8) {
    let mut encoder = device.encoder(lane).unwrap();
    let ticket = encode_readback(device, &mut encoder, buffer);
    let point = submit(device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: this submission covers the copy and its staging buffer has no later uses.
    let actual = unsafe { block(device.read_after(ticket, &point)) }.unwrap();
    assert_eq!(actual.bytes, [value; SIZE as usize]);
}

fn encode_readback(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    buffer: &Buffer<Dx12>,
) -> ReadbackTicket<Dx12> {
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    encoder
        .transition_resources(&[barrier(buffer, COMMON, COPY_READ)])
        .unwrap();
    encoder.copy_buffer(buffer, 0, &readback, 0, SIZE).unwrap();
    encoder
        .transition_resources(&[barrier(buffer, COPY_READ, COMMON)])
        .unwrap();
    encoder.readback_buffer(&readback, 0..SIZE).unwrap()
}

fn barrier<'a>(
    buffer: &'a Buffer<Dx12>,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..SIZE,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}
