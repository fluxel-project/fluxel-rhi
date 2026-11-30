//! Native heap identity and direct GPU consumption of CPU-visible buffers.

use crate::backend::{Dx12, Dx12Instance};
use fluxel_rhi_core::api::*;
use windows::Win32::Graphics::Direct3D12::*;

#[path = "cpu_visible_placement/custom.rs"]
mod custom;
#[path = "cpu_visible_placement/gpu_upload.rs"]
mod gpu_upload;
#[path = "../../../tests/support/single_submission.rs"]
mod single_submission;
#[path = "support.rs"]
mod support;
use support::block;

const UPLOAD_DESC: BufferDesc = BufferDesc {
    label: None,
    size: 16,
    memory: MemoryClass::Upload,
    usage: BufferUsage::MAP_WRITE.union(BufferUsage::COPY_SRC),
};
const READBACK_DESC: BufferDesc = BufferDesc {
    label: None,
    size: 16,
    memory: MemoryClass::Readback,
    usage: BufferUsage::MAP_READ.union(BufferUsage::COPY_DST),
};

fn on_default_and_software(verify: impl Fn(&Device<Dx12>)) {
    let dx12 = Dx12Instance::new().unwrap();
    let device = block(dx12.open_default()).unwrap();
    println!("Default adapter");
    verify(&device);

    let instance = dx12.instance().unwrap();
    if let Ok(adapter) = instance.request_adapter(AdapterPreference::Software) {
        let request = DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        };
        match block(instance.open(request)) {
            Ok(software) => {
                println!("{} (software adapter)", adapter.name);
                verify(&software);
            }
            Err(error) => println!("Software adapter unavailable: {error:?}"),
        }
    }
}

fn heap_properties(buffer: &Buffer<Dx12>) -> D3D12_HEAP_PROPERTIES {
    // SAFETY: inspect a borrowed resource's immutable allocation properties.
    let native = unsafe { buffer.native_ref() };
    if let Some(heap) = &native.backing_heap {
        // SAFETY: the buffer retains the native heap for this placed allocation.
        return unsafe { heap.GetDesc() }.Properties;
    }
    let mut properties = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: the committed resource is live and properties is writable.
    unsafe {
        native
            .resource
            .GetHeapProperties(Some(&mut properties), None)
    }
    .unwrap();
    properties
}

fn write_marker(device: &Device<Dx12>, upload: &Buffer<Dx12>, marker: &[u8]) {
    let size = marker.len() as u64;
    // SAFETY: the test owns the buffer and has issued no GPU work using it.
    let mut lease = unsafe { block(device.map_buffer(upload, 0..size, MapMode::Write)) }.unwrap();
    lease.bytes_mut().unwrap().copy_from_slice(marker);
    lease.flush(0..size).unwrap();
}

fn copy_marker(
    device: &Device<Dx12>,
    upload: &Buffer<Dx12>,
    readback: &Buffer<Dx12>,
) -> CompletionPoint<Dx12> {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap();
    let mut encoder = device.encoder(lane.id).unwrap();
    // Upload and readback heaps have fixed COPY_SOURCE and COPY_DEST access.
    encoder
        .copy_buffer(upload, 0, readback, 0, UPLOAD_DESC.size)
        .unwrap();
    single_submission::submit(device, lane.id, encoder.finish().unwrap())
}

fn assert_readback(
    device: &Device<Dx12>,
    readback: &Buffer<Dx12>,
    point: &CompletionPoint<Dx12>,
    marker: &[u8],
) {
    let size = marker.len() as u64;
    // SAFETY: point covers the only GPU writer and no further work uses the buffer.
    let mut lease =
        unsafe { block(device.map_buffer_after(readback, 0..size, MapMode::Read, point)) }.unwrap();
    lease.invalidate(0..size).unwrap();
    assert_eq!(lease.bytes(), marker);
}

#[test]
fn standard_heaps_have_fixed_access_and_execute_a_direct_copy() {
    const MARKER: &[u8; 16] = b"standard upload!";
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let placement = CpuVisibleBufferPlacement::Standard;
    assert!(matches!(
        device.cpu_visible_buffer_support(&UPLOAD_DESC, placement),
        Support::Supported(_)
    ));
    assert!(matches!(
        device.cpu_visible_buffer_support(&READBACK_DESC, placement),
        Support::Supported(_)
    ));
    let upload = device
        .create_cpu_visible_buffer(&UPLOAD_DESC, placement)
        .unwrap();
    let readback = device
        .create_cpu_visible_buffer(&READBACK_DESC, placement)
        .unwrap();
    assert_eq!(heap_properties(&upload).Type, D3D12_HEAP_TYPE_UPLOAD);
    assert_eq!(heap_properties(&readback).Type, D3D12_HEAP_TYPE_READBACK);
    for (buffer, mode) in [(&upload, MapMode::Read), (&readback, MapMode::Write)] {
        // SAFETY: neither buffer has participated in GPU work.
        let result = unsafe { block(device.map_buffer(buffer, 0..16, mode)) };
        assert!(matches!(
            result,
            Err(Error::Unsupported("DX12 buffer mapping mode"))
        ));
    }
    write_marker(&device, &upload, MARKER);
    let point = copy_marker(&device, &upload, &readback);
    assert_readback(&device, &readback, &point, MARKER);
}

#[test]
fn default_heap_is_never_admitted_as_cpu_visible() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let desc = BufferDesc {
        label: None,
        size: 16,
        memory: MemoryClass::Device,
        usage: BufferUsage::COPY_DST,
    };
    let buffer = device.create_buffer(&desc).unwrap();
    assert_eq!(heap_properties(&buffer).Type, D3D12_HEAP_TYPE_DEFAULT);
    for (mode, usage) in [
        (MapMode::Read, BufferUsage::MAP_READ),
        (MapMode::Write, BufferUsage::MAP_WRITE),
    ] {
        // SAFETY: the default allocation is private and idle.
        let mapped = unsafe { block(device.map_buffer(&buffer, 0..16, mode)) };
        assert!(matches!(
            mapped,
            Err(Error::Unsupported("DX12 buffer mapping mode"))
        ));
        let placement = CpuVisibleBufferPlacement::Standard;
        let requested = BufferDesc {
            usage: desc.usage.union(usage),
            ..desc.clone()
        };
        assert!(matches!(
            device.cpu_visible_buffer_support(&requested, placement),
            Support::Unsupported("CPU-visible buffer mapping usage")
        ));
        assert!(matches!(
            device.create_cpu_visible_buffer(&requested, placement),
            Err(Error::Unsupported("CPU-visible buffer mapping usage"))
        ));
    }
}
