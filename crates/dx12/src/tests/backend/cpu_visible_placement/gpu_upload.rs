//! OPTIONS16-qualified GPU-upload heap allocation and execution.

use super::*;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_D3D12_OPTIONS16, D3D12_HEAP_TYPE_GPU_UPLOAD,
};

const MARKER: [u8; 16] = [
    0x16, 0xa4, 0x37, 0xd1, 0x58, 0x0b, 0xe9, 0x42, 0x7c, 0x25, 0xf0, 0x93, 0x6e, 0x18, 0xbd, 0x54,
];

#[test]
fn gpu_upload_placement_matches_options16_and_reads_on_gpu() {
    on_default_and_software(assert_gpu_upload_placement);
}

fn assert_gpu_upload_placement(device: &Device<Dx12>) {
    let native = native_gpu_upload_support(device);
    println!("OPTIONS16 GPUUploadHeapSupported={native}");
    assert_eq!(device.capabilities().gpu_upload_buffers, native);

    let support =
        device.cpu_visible_buffer_support(&UPLOAD_DESC, CpuVisibleBufferPlacement::GpuUpload);
    if !native {
        assert!(matches!(
            support,
            Support::Unsupported("GPU upload buffers")
        ));
        assert_eq!(
            device
                .create_cpu_visible_buffer(&UPLOAD_DESC, CpuVisibleBufferPlacement::GpuUpload)
                .err(),
            Some(Error::Unsupported("GPU upload buffers"))
        );
        println!("OPTIONS16 rejects GPU upload heaps and public support agrees");
        return;
    }
    assert!(matches!(support, Support::Supported(_)));

    let mut mapped = block(
        device.create_cpu_visible_buffer_mapped(&UPLOAD_DESC, CpuVisibleBufferPlacement::GpuUpload),
    )
    .unwrap();
    assert!(mapped.bytes_mut().iter().all(|&byte| byte == 0));
    mapped.bytes_mut().copy_from_slice(&MARKER);
    let upload = mapped.finish().unwrap();
    assert_eq!(heap_properties(&upload).Type, D3D12_HEAP_TYPE_GPU_UPLOAD);
    // SAFETY: the buffer is idle; its GPU-upload allocation is write-mappable
    // only, so a read lease must fail before any native read mapping occurs.
    let read_map =
        unsafe { block(device.map_buffer(&upload, 0..MARKER.len() as u64, MapMode::Read)) };
    assert!(matches!(
        read_map,
        Err(Error::Unsupported("DX12 buffer mapping mode"))
    ));

    let readback = device
        .create_cpu_visible_buffer(&READBACK_DESC, CpuVisibleBufferPlacement::Standard)
        .unwrap();
    let point = copy_marker(device, &upload, &readback);
    assert_readback(device, &readback, &point, &MARKER);
    println!(
        "OPTIONS16 GPU upload heap copied all {} CPU-written bytes",
        MARKER.len()
    );
}

#[test]
fn gpu_upload_placement_rejects_incompatible_rights_and_routes() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_gpu_upload_support(&device);

    // This is a valid readback descriptor. The GPU-upload placement itself,
    // rather than the general mapped-buffer admission, must reject it.
    let readback_reason = if native {
        "GPU upload buffers require write mapping"
    } else {
        "GPU upload buffers"
    };
    assert!(matches!(
        device.cpu_visible_buffer_support(&READBACK_DESC, CpuVisibleBufferPlacement::GpuUpload),
        Support::Unsupported(reason) if reason == readback_reason
    ));
    assert_eq!(
        device
            .create_cpu_visible_buffer(&READBACK_DESC, CpuVisibleBufferPlacement::GpuUpload)
            .err(),
        Some(Error::Unsupported(readback_reason))
    );

    // Both descriptors are invalid before native allocation: device memory
    // cannot be CPU-visible, and an upload allocation must have write rights.
    for desc in [
        BufferDesc {
            label: Some("gpu-upload-device-route".into()),
            memory: MemoryClass::Device,
            ..UPLOAD_DESC.clone()
        },
        BufferDesc {
            label: Some("gpu-upload-missing-write-right".into()),
            usage: BufferUsage::COPY_SRC,
            ..UPLOAD_DESC.clone()
        },
    ] {
        assert!(matches!(
            device.cpu_visible_buffer_support(&desc, CpuVisibleBufferPlacement::GpuUpload),
            Support::Unsupported("CPU-visible buffer mapping usage")
        ));
        assert_eq!(
            device
                .create_cpu_visible_buffer(&desc, CpuVisibleBufferPlacement::GpuUpload)
                .err(),
            Some(Error::Unsupported("CPU-visible buffer mapping usage"))
        );
    }

    // The mapped-buffer contract itself admits this upload shape; DX12 then
    // rejects COPY_DST for its fixed GPU-upload/UPLOAD access route.
    let copy_destination = BufferDesc {
        label: Some("gpu-upload-copy-destination-route".into()),
        usage: BufferUsage::MAP_WRITE.union(BufferUsage::COPY_DST),
        ..UPLOAD_DESC.clone()
    };
    let copy_destination_reason = if native {
        "DX12 upload buffer usage"
    } else {
        "GPU upload buffers"
    };
    assert!(matches!(
        device.cpu_visible_buffer_support(&copy_destination, CpuVisibleBufferPlacement::GpuUpload),
        Support::Unsupported(reason) if reason == copy_destination_reason
    ));
    assert_eq!(
        device
            .create_cpu_visible_buffer(&copy_destination, CpuVisibleBufferPlacement::GpuUpload)
            .err(),
        Some(Error::Unsupported(copy_destination_reason))
    );
}

fn native_gpu_upload_support(device: &Device<Dx12>) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: the opened DX12 device owns this synchronous feature query and
    // the initialized OPTIONS16 output remains live for the call.
    unsafe {
        device.native_ref().0.native.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            (&mut options as *mut _) as *mut _,
            std::mem::size_of_val(&options) as u32,
        )
    }
    .is_ok()
        && options.GPUUploadHeapSupported.as_bool()
}
