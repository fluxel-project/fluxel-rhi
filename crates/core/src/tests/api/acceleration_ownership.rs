//! Admission of explicit acceleration ownership transitions before backend recording.

use super::ray_validation::Mock;
use super::*;

#[test]
fn acceleration_ownership_rejects_unavailable_and_invalid_endpoints_before_spi() {
    let id = DeviceId::allocate().unwrap();
    let other = DeviceId::allocate().unwrap();
    let from = LaneId {
        device: id,
        ordinal: 0,
    };
    let to = LaneId {
        device: id,
        ordinal: 1,
    };
    // SAFETY: this test supplies the only identities associated with its
    // mock native device and acceleration structure.
    let (device, target) = unsafe {
        (
            Device::<Mock>::from_native(
                id,
                (),
                DeviceCapabilities {
                    acceleration_structure: true,
                    ..Default::default()
                },
            ),
            AccelerationStructure::<Mock>::from_native(id, ()),
        )
    };
    let mut encoder = CommandEncoder::new(&device, from).unwrap();
    let write = AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    };
    let read = AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    };
    let transition = |ownership| ResourceTransition::AccelerationOwnership {
        target: &target,
        before: write,
        after: read,
        ownership,
    };
    assert_eq!(
        encoder.transition_resources(&[transition(OwnershipTransfer::Release { from, to })]),
        Err(Error::Unsupported("acceleration queue-family ownership"))
    );
    assert_eq!(
        encoder.transition_resources(&[transition(OwnershipTransfer::Acquire { from, to })]),
        Err(Error::WrongLane)
    );
    let foreign = LaneId {
        device: other,
        ordinal: 1,
    };
    assert_eq!(
        encoder
            .transition_resources(&[transition(OwnershipTransfer::Release { from, to: foreign })]),
        Err(Error::WrongDevice)
    );
}
