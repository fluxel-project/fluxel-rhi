//! Staged buffer initialization admission before allocation.
use super::{device, BUFFER_CREATE_CALLS};
use crate::api::tests::type_contract_tests::NativeShared;
use crate::{api::*, backend::*};

fn valid_desc() -> BufferDesc {
    BufferDesc {
        label: None,
        size: 4,
        usage: BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    }
}

fn encoder(device: &Device<NativeShared>) -> CommandEncoder<NativeShared> {
    device
        .encoder(LaneId {
            device: device.id(),
            ordinal: 0,
        })
        .unwrap()
}

fn assert_no_allocations() {
    BUFFER_CREATE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
}

#[test]
fn staged_buffer_initialization_refuses_invalid_input_before_allocation() {
    BUFFER_CREATE_CALLS.with(|calls| calls.set(0));
    let device = device(false);
    let mut encoder = encoder(&device);
    let mut missing_copy_destination = valid_desc();
    missing_copy_destination.usage = BufferUsage::VERTEX;

    assert!(matches!(
        device.create_buffer_initialized(&mut encoder, &missing_copy_destination, &[1; 4]),
        Err(Error::Unsupported(
            "staged initialization requires a device COPY_DST buffer"
        ))
    ));
    assert_no_allocations();

    assert!(matches!(
        device.create_buffer_initialized(&mut encoder, &valid_desc(), &[1; 3]),
        Err(Error::InvalidRange)
    ));
    assert_no_allocations();

    let mut empty = valid_desc();
    empty.size = 0;
    assert!(matches!(
        device.create_buffer_initialized(&mut encoder, &empty, &[]),
        Err(Error::InvalidRange)
    ));
    assert_no_allocations();
}

#[test]
fn staged_buffer_initialization_rejects_a_foreign_encoder_before_allocation() {
    BUFFER_CREATE_CALLS.with(|calls| calls.set(0));
    let device = device(false);
    let foreign_device = super::device(false);
    let mut foreign_encoder = encoder(&foreign_device);

    assert!(matches!(
        device.create_buffer_initialized(&mut foreign_encoder, &valid_desc(), &[1; 4]),
        Err(Error::WrongDevice)
    ));
    assert_no_allocations();
}

#[test]
fn staged_buffer_initialization_early_refusal_keeps_encoder_usable() {
    BUFFER_CREATE_CALLS.with(|calls| calls.set(0));
    let device = device(false);
    let mut encoder = encoder(&device);
    let mut invalid = valid_desc();
    invalid.usage = BufferUsage::COPY_SRC;

    assert!(matches!(
        device.create_buffer_initialized(&mut encoder, &invalid, &[1; 4]),
        Err(Error::Unsupported(
            "staged initialization requires a device COPY_DST buffer"
        ))
    ));
    assert_no_allocations();

    let initialized = device
        .create_buffer_initialized(&mut encoder, &valid_desc(), &[1, 2, 3, 4])
        .unwrap();
    BUFFER_CREATE_CALLS.with(|calls| assert_eq!(calls.get(), 1));
    encoder
        .write_buffer(&initialized, 0, &[4, 3, 2, 1])
        .unwrap();
}
