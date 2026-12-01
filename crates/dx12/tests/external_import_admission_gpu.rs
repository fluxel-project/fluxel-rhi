//! Handle ownership and device-loss rejection on DX12 import paths.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12ExternalHandle, Dx12Instance};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use windows::{
    Win32::{
        Foundation::{ERROR_INVALID_HANDLE, GENERIC_ALL, GetHandleInformation, HANDLE},
        Graphics::Direct3D12::{D3D12_FENCE_FLAG_SHARED, ID3D12Device, ID3D12Device5, ID3D12Fence},
    },
    core::{Interface, PCWSTR},
};

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn imports_consume_rejected_handles_and_refuse_a_removed_device() {
    let host = Dx12Instance::new().unwrap();
    let exporter = block(host.open_default()).unwrap();
    let importer = block(host.open_default()).unwrap();
    assert_ne!(exporter.id(), importer.id());
    let Some(source) = exporter.external() else {
        eprintln!("SKIP: no DX12 external domain");
        return;
    };
    let dest = importer.external().unwrap();
    let buffer_desc = BufferDesc {
        label: None,
        size: 16,
        usage: BufferUsage::COPY_SRC,
        memory: MemoryClass::Device,
    };
    let imported = ExternalResourceDesc {
        size: 16,
        offset: 0,
        usage: buffer_desc.usage,
    };
    let (_invalid_owner, invalid) = source.create_shared_buffer(&buffer_desc).unwrap();
    let Dx12ExternalHandle::Resource(invalid) = invalid else {
        unreachable!()
    };
    let raw = HANDLE(invalid.as_raw_handle());
    // SAFETY: the resource is live, on the same adapter, and the handle is transferred once.
    let rejected = unsafe {
        dest.import_memory(
            Dx12ExternalHandle::Resource(invalid),
            &ExternalResourceDesc {
                offset: 4,
                ..imported
            },
        )
    };
    let mut flags = 0;
    // SAFETY: GetHandleInformation validates the saved handle value without consuming it.
    let closed = unsafe { GetHandleInformation(raw, &mut flags) };
    assert!(matches!(rejected, Err(Error::InvalidRange)));
    assert_eq!(
        closed.unwrap_err().code(),
        ERROR_INVALID_HANDLE.to_hresult()
    );
    println!("nonzero committed offset refused and consumed handle closed");

    let (source_buffer, buffer) = source.create_shared_buffer(&buffer_desc).unwrap();
    assert!(matches!(
        dest.buffer(&source_buffer),
        Err(Error::WrongDevice)
    ));
    let texture_desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        view_formats: vec![],
    };
    let (source_texture, texture) = source.create_shared_texture(&texture_desc).unwrap();
    assert!(matches!(
        dest.texture(&source_texture),
        Err(Error::WrongDevice)
    ));
    let source_device = native_device(&exporter);
    // SAFETY: the private fence and resulting handle are owned by this fixture.
    let (_fence, fence_handle) = unsafe {
        let fence = source_device
            .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_SHARED)
            .unwrap();
        let handle = source_device
            .CreateSharedHandle(&fence, None, GENERIC_ALL.0, PCWSTR::null())
            .unwrap();
        (fence, OwnedHandle::from_raw_handle(handle.0))
    };
    let Ok(import_device) = native_device(&importer).cast::<ID3D12Device5>() else {
        eprintln!("SKIP: ID3D12Device5 removal unavailable");
        return;
    };
    // SAFETY: this test has its own process and no submissions. Neither Core
    // device is used for GPU work after removal, even if they share a native device.
    unsafe { import_device.RemoveDevice() };
    // SAFETY: each handle denotes a valid exported object and is transferred once.
    unsafe {
        assert!(matches!(
            dest.import_memory(buffer, &imported),
            Err(Error::DeviceLost)
        ));
        assert!(matches!(
            dest.import_texture(texture, &texture_desc),
            Err(Error::DeviceLost)
        ));
        assert!(matches!(
            dest.import_sync(Dx12ExternalHandle::Fence {
                handle: fence_handle,
                value: 0
            }),
            Err(Error::DeviceLost)
        ));
    }
    println!("removed importer refused pending buffer, texture and fence handles");
}

fn native_device(device: &Device<Dx12>) -> ID3D12Device {
    let interop = device.native_interop().unwrap();
    // SAFETY: the guard owns the device while we clone an independent COM reference.
    unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .clone()
    }
}
