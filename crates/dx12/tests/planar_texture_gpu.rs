//! Native NV12 and P010 plane footprints, sampled views and transfers.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

#[path = "planar_texture_gpu/external.rs"]
mod external;
#[path = "planar_texture_gpu/local_copy.rs"]
mod local_copy;
#[path = "planar_texture_gpu/pitch.rs"]
mod pitch;
#[path = "support/single_submission.rs"]
mod single_submission;
#[path = "support/mod.rs"]
mod support;
#[path = "planar_texture_gpu/views.rs"]
mod views;
use single_submission::submit;
use support::block;

fn native_device(device: &Device<Dx12>) -> ID3D12Device {
    let interop = device.native_interop().unwrap();
    // SAFETY: the guard retains the native device. The COM clone owns a
    // reference that survives the guard and is used for synchronous queries.
    unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .clone()
    }
}

#[test]
fn native_420_footprints_report_independent_planes_and_array_layers() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    let caps = device.capabilities();
    for (format, native_format, enabled, word_bytes, plane_formats) in [
        (
            TextureFormat::Nv12,
            DXGI_FORMAT_NV12,
            caps.planar_nv12,
            1_u64,
            [DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8G8_TYPELESS],
        ),
        (
            TextureFormat::P010,
            DXGI_FORMAT_P010,
            caps.planar_p010,
            2_u64,
            [DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16G16_TYPELESS],
        ),
    ] {
        println!("{format:?}: RHI capability {enabled}");
        if !enabled {
            continue;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 8,
            Height: 4,
            DepthOrArraySize: 2,
            MipLevels: 1,
            Format: native_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 4];
        let mut rows = [0_u32; 4];
        let mut row_bytes = [0_u64; 4];
        let mut total = 0;
        // SAFETY: two layers times two planes give four subresources. Every
        // output points at a live array of four elements or the total size.
        unsafe {
            native.GetCopyableFootprints(
                &desc,
                0,
                4,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                Some(row_bytes.as_mut_ptr()),
                Some(&mut total),
            );
        }
        assert_ne!(total, u64::MAX);
        assert_eq!(rows, [4, 4, 2, 2]);
        assert_eq!(row_bytes, [8 * word_bytes; 4]);
        for (index, placed) in footprints.iter().enumerate() {
            let footprint = placed.Footprint;
            let (width, height) = if index < 2 { (8, 4) } else { (4, 2) };
            assert_eq!(
                (footprint.Width, footprint.Height, footprint.Depth),
                (width, height, 1)
            );
            assert_eq!(footprint.Format, plane_formats[index / 2]);
            assert_eq!(
                placed.Offset % u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT),
                0
            );
            assert_eq!(footprint.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 0);
            if let Some(previous) = index.checked_sub(1) {
                let previous = footprints[previous];
                assert!(placed.Offset > previous.Offset);
            }
            println!(
                "{format:?} subresource {index}: {width}x{height}, native format {:?}, active row {} bytes, pitch {}, offset {}",
                footprint.Format, row_bytes[index], footprint.RowPitch, placed.Offset
            );
        }
    }
}
