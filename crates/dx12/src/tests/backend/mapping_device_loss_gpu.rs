//! Active CPU mapping cleanup after native DX12 device removal.

use crate::backend::Dx12Instance;
use fluxel_rhi_core::api::*;
use std::sync::atomic::Ordering;
use windows::{
    Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Device5},
    core::Interface,
};

#[path = "support.rs"]
mod support;

#[test]
fn mapped_lease_drops_normally_after_loss_and_clone_rejects_admission() {
    let device = support::block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let clone = device.clone();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    let desc = BufferDesc {
        label: Some("active mapping device-loss cleanup".into()),
        size: 16,
        usage: BufferUsage::MAP_WRITE | BufferUsage::COPY_SRC,
        memory: MemoryClass::Upload,
    };
    let buffer = device.create_buffer(&desc).unwrap();
    // SAFETY: no GPU work references this private upload buffer.
    let lease = unsafe {
        support::block(device.map_buffer(&buffer, 0..desc.size, MapMode::Write)).unwrap()
    };
    // SAFETY: only observe the buffer's mapping flag without changing its state.
    let mapped = unsafe { buffer.native_ref() }.mapped.clone();
    assert!(mapped.load(Ordering::Acquire));

    let interop = device.native_interop().unwrap();
    // SAFETY: the guard retains the native device while an owned ID3D12Device5
    // interface is acquired for this isolated fixture's deliberate removal.
    let native = unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .cast::<ID3D12Device5>()
            .unwrap()
    };
    // SAFETY: this fixture owns the only intentional device-removal action.
    unsafe { native.RemoveDevice() };

    assert!(matches!(clone.encoder(lane), Err(Error::DeviceLost)));
    assert!(matches!(clone.create_buffer(&desc), Err(Error::DeviceLost)));
    // SAFETY: this buffer belongs to the clone's device and has no GPU use.
    assert!(matches!(
        unsafe { support::block(clone.map_buffer(&buffer, 0..desc.size, MapMode::Write)) },
        Err(Error::DeviceLost)
    ));

    drop(lease);
    assert!(
        !mapped.load(Ordering::Acquire),
        "Dx12Map::Drop must clear mapping admission after device loss"
    );
    // SAFETY: the buffer still belongs to this removed device. Device loss
    // must win over a stale-map InvalidState after the lease was released.
    assert!(matches!(
        unsafe { support::block(clone.map_buffer(&buffer, 0..desc.size, MapMode::Write)) },
        Err(Error::DeviceLost)
    ));
}
