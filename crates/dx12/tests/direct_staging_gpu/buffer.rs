//! Direct buffer-staging cancellation and byte-precise GPU readback.

use super::*;

const SIZE: u64 = 64;
const SENTINEL: u8 = 0x91;
const PAYLOAD: u8 = 0x3c;
const OFFSET: u64 = 11;
const LENGTH: usize = 19;

#[test]
fn direct_staging_buffer_cancellation_preserves_destination_and_encoder() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().direct_buffer_upload {
        eprintln!("SKIP: direct buffer staging is unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 publishes a Direct lane")
        .id;
    let buffer = device
        .create_buffer(&BufferDesc {
            label: Some("direct-staging-buffer".into()),
            size: SIZE,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&buffer, 0, &[SENTINEL; SIZE as usize])
        .unwrap();

    let cancellation = encoder.write_buffer_with(&buffer, OFFSET, LENGTH, |staging| {
        assert_eq!(staging, &[0; LENGTH], "fresh staging must be zeroed");
        staging.fill(0xe7);
        Err(Error::Backend("caller cancelled staging write".into()))
    });
    assert_eq!(
        cancellation,
        Err(Error::Backend("caller cancelled staging write".into()))
    );

    // Continue recording on the same encoder and prove the cancelled writer
    // did not record a destination copy.
    let cancelled_ticket = encode_readback(&device, &mut encoder, &buffer, true);

    // The cancelled reservation may reuse the same native bytes, so this also
    // proves they are initialized again before the later writer sees them.
    encoder
        .write_buffer_with(&buffer, OFFSET, LENGTH, |staging| {
            assert_eq!(staging, &[0; LENGTH], "reused staging must be zeroed");
            staging.fill(PAYLOAD);
            Ok(())
        })
        .unwrap();
    let written_ticket = encode_readback(&device, &mut encoder, &buffer, false);
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: this completion covers the readback copy and no later work uses it.
    let cancelled_bytes = unsafe { block(device.read_after(cancelled_ticket, &point)) }
        .unwrap()
        .bytes;
    assert_eq!(cancelled_bytes, vec![SENTINEL; SIZE as usize]);
    // SAFETY: this completion also covers the later readback copy.
    let bytes = unsafe { block(device.read_after(written_ticket, &point)) }
        .unwrap()
        .bytes;

    let mut expected = vec![SENTINEL; SIZE as usize];
    expected[OFFSET as usize..OFFSET as usize + LENGTH].fill(PAYLOAD);
    assert_eq!(bytes, expected);
    println!(
        "direct staging kept sentinels around physical destination range {OFFSET}..{}",
        OFFSET + LENGTH as u64
    );
}

fn encode_readback(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    buffer: &Buffer<Dx12>,
    restore_common: bool,
) -> ReadbackTicket<Dx12> {
    let readback = device
        .create_buffer(&BufferDesc {
            label: Some("direct-staging-readback".into()),
            size: SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let common = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    encoder
        .transition_resources(&[buffer_barrier(buffer, common, copy_read)])
        .unwrap();
    encoder.copy_buffer(buffer, 0, &readback, 0, SIZE).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..SIZE).unwrap();
    if restore_common {
        encoder
            .transition_resources(&[buffer_barrier(buffer, copy_read, common)])
            .unwrap();
    }
    ticket
}

fn buffer_barrier<'a>(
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
