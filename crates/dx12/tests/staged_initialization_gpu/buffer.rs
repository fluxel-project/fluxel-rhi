//! Complete device-buffer initialization through the staged creation API.

use super::*;

const MARKER: [u8; 37] = [
    0x52, 0x01, 0xe8, 0x37, 0x9c, 0x64, 0x0d, 0xb1, 0x7f, 0x23, 0xd6, 0x48, 0xfa, 0x15, 0x86, 0x3a,
    0xc0, 0x6e, 0x94, 0x2b, 0xf1, 0x58, 0x0c, 0xa7, 0x39, 0xde, 0x71, 0x05, 0xbc, 0x46, 0x8f, 0x12,
    0x65, 0xf8, 0x2d, 0x90, 0x4c,
];

#[test]
fn staged_buffer_initialization_reaches_exact_gpu_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 publishes a Direct lane")
        .id;
    let desc = BufferDesc {
        label: Some("staged-initialized-buffer".into()),
        size: MARKER.len() as u64,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    let mut encoder = device.encoder(lane).unwrap();

    let no_copy_destination = BufferDesc {
        usage: BufferUsage::COPY_SRC,
        ..desc.clone()
    };
    assert_eq!(
        device
            .create_buffer_initialized(&mut encoder, &no_copy_destination, &MARKER)
            .err(),
        Some(Error::Unsupported(
            "staged initialization requires a device COPY_DST buffer"
        ))
    );
    assert_eq!(
        device
            .create_buffer_initialized(&mut encoder, &desc, &MARKER[..MARKER.len() - 1])
            .err(),
        Some(Error::InvalidRange)
    );

    let foreign = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let foreign_lane = foreign
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("second DX12 device publishes a Direct lane")
        .id;
    let mut foreign_encoder = foreign.encoder(foreign_lane).unwrap();
    assert_eq!(
        device
            .create_buffer_initialized(&mut foreign_encoder, &desc, &MARKER)
            .err(),
        Some(Error::WrongDevice)
    );
    drop(foreign_encoder);

    let buffer = device
        .create_buffer_initialized(&mut encoder, &desc, &MARKER)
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
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &buffer,
                range: 0..desc.size,
            },
            usage: StateTransition {
                from: common,
                to: copy_read,
            },
            ownership: None,
        })])
        .unwrap();
    let ticket = encoder.readback_buffer(&buffer, 0..desc.size).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: this completion covers the initialization upload and readback copy.
    let bytes = unsafe { block(device.read_after(ticket, &point)) }
        .unwrap()
        .bytes;
    assert_eq!(bytes, MARKER);
    println!(
        "staged full-buffer initialization read back all {} marker bytes",
        MARKER.len()
    );
}
