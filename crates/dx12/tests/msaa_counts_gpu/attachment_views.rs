//! Compare typed RTV support and sample quality against Core view admission.

use super::*;
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

#[test]
fn multisample_rtv_formats_match_native_flags_and_sample_quality() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let interop = device.native_interop().unwrap();
    // SAFETY: the native guard pins this device until we clone its COM reference.
    let native = unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .clone()
    };
    for (pair, typeless) in [
        (
            [
                (TextureFormat::Rgba8Unorm, DXGI_FORMAT_R8G8B8A8_UNORM),
                (
                    TextureFormat::Rgba8UnormSrgb,
                    DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                ),
            ],
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
        ),
        (
            [
                (TextureFormat::Bgra8Unorm, DXGI_FORMAT_B8G8R8A8_UNORM),
                (
                    TextureFormat::Bgra8UnormSrgb,
                    DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
                ),
            ],
            DXGI_FORMAT_B8G8R8A8_TYPELESS,
        ),
    ] {
        for (base, alternate) in [(pair[0], pair[1]), (pair[1], pair[0])] {
            let mut attachments = Vec::new();
            for samples in [2, 4, 8, 16, 32] {
                let base_required = D3D12_FORMAT_SUPPORT1_TEXTURE2D
                    | D3D12_FORMAT_SUPPORT1_RENDER_TARGET
                    | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET;
                let base_support =
                    format_has(&native, base.1, base_required) && quality(&native, base.1, samples);
                let alt_required = D3D12_FORMAT_SUPPORT1_RENDER_TARGET
                    | D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET;
                let alternate_support = format_has(&native, alternate.1, alt_required)
                    && quality(&native, alternate.1, samples);
                let typeless_support =
                    format_has(&native, typeless, D3D12_FORMAT_SUPPORT1_TEXTURE2D);
                for declared in [false, true] {
                    let desc = TextureDesc {
                        label: None,
                        dimension: TextureDimension::D2,
                        extent: [8, 8, 1],
                        array_layers: 1,
                        format: base.0,
                        mip_levels: 1,
                        samples,
                        usage: TextureUsage::RENDER_ATTACHMENT,
                        view_formats: if declared { vec![alternate.0] } else { vec![] },
                    };
                    let can_allocate = base_support && (!declared || typeless_support);
                    let allocated = device.create_texture(&desc);
                    let facts = device.texture_support(&desc);
                    if !can_allocate {
                        let Support::Unsupported(reason) = facts else {
                            panic!("{base:?} {samples}x advertised an unsupported allocation");
                        };
                        assert_eq!(allocated.err(), Some(Error::Unsupported(reason)));
                        continue;
                    }
                    let texture = allocated.unwrap();
                    let Support::Supported(facts) = facts else {
                        panic!("{base:?} {samples}x did not advertise its successful allocation");
                    };
                    let alternate_expected = declared && alternate_support;
                    let mut expected_formats = vec![base.0];
                    if alternate_expected {
                        attachments.push(samples);
                        expected_formats.push(alternate.0);
                    }
                    assert_eq!(facts.compatible_view_formats, expected_formats);
                    for (format, expected) in [(base.0, true), (alternate.0, alternate_expected)] {
                        let view = TextureViewDesc {
                            format,
                            dimension: TextureViewDimension::D2,
                            aspects: TextureAspects::COLOR,
                            mips: 0..1,
                            layers: 0..1,
                        };
                        let support = device.texture_view_usage_support(
                            &texture,
                            &view,
                            TextureUsage::RENDER_ATTACHMENT,
                        );
                        let create = device
                            .create_texture_view_with_usage(
                                &texture,
                                &view,
                                TextureUsage::RENDER_ATTACHMENT,
                            )
                            .map(drop);
                        assert_eq!(
                            support.is_ok(),
                            expected,
                            "{base:?} -> {format:?} at {samples}x, declared={declared}"
                        );
                        assert_eq!(support, create);
                        assert_eq!(device.texture_view_support(&texture, &view), support);
                        assert_eq!(device.create_view(&texture, &view).map(drop), support);
                    }
                }
            }
            println!(
                "{:?} -> {:?} attachment sample counts {attachments:?}",
                base.0, alternate.0
            );
        }
    }
}

fn format_has(device: &ID3D12Device, format: DXGI_FORMAT, flags: D3D12_FORMAT_SUPPORT1) -> bool {
    let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: this feature ID writes only the matching initialized struct.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            std::ptr::from_mut(&mut facts).cast(),
            std::mem::size_of_val(&facts) as u32,
        )
    }
    .is_ok()
        && facts.Support1.contains(flags)
}

fn quality(device: &ID3D12Device, format: DXGI_FORMAT, samples: u32) -> bool {
    let mut facts = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
        Format: format,
        SampleCount: samples,
        ..Default::default()
    };
    // SAFETY: this feature ID writes only the matching initialized struct.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
            std::ptr::from_mut(&mut facts).cast(),
            std::mem::size_of_val(&facts) as u32,
        )
    }
    .is_ok()
        && facts.NumQualityLevels > 0
}
