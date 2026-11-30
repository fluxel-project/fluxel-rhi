//! Committed default textures survive eviction and queue-gated restoration.

use super::*;

const EXTENT: u32 = 4;
const READBACK_SIZE: u64 = 1024;

#[test]
fn committed_texture_residency_queue_wait_preserves_pixels_in_both_budget_modes() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().committed_resource_residency
        || !device.capabilities().async_heap_residency
        || !device.capabilities().residency_queue_waits
    {
        eprintln!("SKIP: committed texture queue residency unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    let memory = device.memory().expect("DX12 memory domain");
    for (budget, color) in [
        (ResidencyBudget::AllowOverBudget, [29, 101, 173, 255]),
        (ResidencyBudget::DenyOverBudget, [211, 67, 43, 255]),
    ] {
        run_case(&device, &memory, lane, budget, color);
    }
}

fn run_case(
    device: &Device<Dx12>,
    memory: &MemoryDomain<'_, Dx12>,
    lane: LaneId,
    budget: ResidencyBudget,
    expected: [u8; 4],
) {
    let texture = memory
        .committed_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [EXTENT, EXTENT, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    memory
        .committed_residency_support(ResidencyResource::Texture(&texture))
        .unwrap();

    let pixels = expected.repeat((EXTENT * EXTENT) as usize);
    let mut initialize = device.encoder(lane).unwrap();
    initialize
        .write_texture(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [EXTENT, EXTENT, 1],
                aspect: TextureAspects::COLOR,
            },
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: EXTENT * 4,
                rows_per_image: EXTENT,
            },
            &pixels,
        )
        .unwrap();
    initialize
        .transition_resources(&[texture_barrier(
            &texture,
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
            ImageLayout::Common,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    let first_readback = readback(device, &mut initialize, &texture);
    let point = submit(device, lane, initialize.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    assert_pixels(device, first_readback, &point, expected);

    // SAFETY: the initialization completion covers every texture use and this
    // fixture records no further use before the queue-ordered restoration.
    unsafe {
        memory
            .evict_committed(ResidencyResource::Texture(&texture))
            .unwrap()
    };
    memory
        .make_committed_resident(ResidencyResource::Texture(&texture))
        .unwrap();
    let mut synchronously_restored = device.encoder(lane).unwrap();
    let synchronous_readback = readback(device, &mut synchronously_restored, &texture);
    let point = submit(device, lane, synchronously_restored.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    assert_pixels(device, synchronous_readback, &point, expected);

    // SAFETY: the synchronous-restoration submission completed and no later
    // work references this allocation before the following queue-gated restore.
    unsafe {
        memory
            .evict_committed(ResidencyResource::Texture(&texture))
            .unwrap()
    };
    let residency = memory
        .enqueue_committed_residency_for_queue(ResidencyResource::Texture(&texture), budget)
        .unwrap();

    let mut restored = device.encoder(lane).unwrap();
    // This intentionally orders native execution without host observation of
    // the residency completion point.
    restored.wait_for_residency(&residency).unwrap();
    let restored_readback = readback(device, &mut restored, &texture);
    let point = submit(device, lane, restored.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    assert_pixels(device, restored_readback, &point, expected);
    println!("committed texture {budget:?} queue-wait restore preserved {expected:?}");
}

fn readback(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    texture: &Texture<Dx12>,
) -> ReadbackTicket<Dx12> {
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: READBACK_SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [EXTENT, EXTENT, 1],
                aspect: TextureAspects::COLOR,
            },
            &output,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: EXTENT,
            },
        )
        .unwrap();
    encoder.readback_buffer(&output, 0..READBACK_SIZE).unwrap()
}

fn assert_pixels(
    device: &Device<Dx12>,
    ticket: ReadbackTicket<Dx12>,
    point: &CompletionPoint<Dx12>,
    expected: [u8; 4],
) {
    // SAFETY: this submission completion covers the recorded copy ticket.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    for row in 0..EXTENT as usize {
        for column in 0..EXTENT as usize {
            let start = row * 256 + column * expected.len();
            assert_eq!(
                &bytes[start..start + expected.len()],
                expected,
                "({column}, {row})"
            );
        }
    }
}

fn texture_barrier<'a>(
    texture: &'a Texture<Dx12>,
    from: TextureUses,
    to: TextureUses,
    before: ImageLayout,
    after: ImageLayout,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition { from, to },
        layout: Some((before, after)),
        ownership: None,
    })
}
