//! Rate and image admission before any native shading-rate state change.

use fluxel_rhi_core::api::{
    Device, DeviceRequest, Error, NativeInteropRequest, RasterPass, ShadingRate,
    ShadingRateCombiner, Texture, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

use super::support::block;

pub(super) fn check(
    device: &Device<Dx12>,
    pass: &mut RasterPass<'_, Dx12>,
    color_target: &Texture<Dx12>,
) {
    let caps = device.capabilities().shading_rate.unwrap();
    let shading = device.shading_rate().unwrap();
    let base = ShadingRate::X1Y1;
    let combiners = [
        ShadingRateCombiner::Passthrough,
        ShadingRateCombiner::Override,
    ];

    if !caps.additional_rates {
        assert!(matches!(
            shading.set_rate(pass, ShadingRate::X4Y4),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            shading.image_texel(ShadingRate::X4Y4),
            Err(Error::Unsupported(_))
        ));
    }

    let Some(image_caps) = caps.image else {
        assert!(matches!(
            shading.image_texel(base),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            shading.set_state(pass, base, combiners, None),
            Err(Error::Unsupported(_))
        ));
        return;
    };
    // The active framebuffer attachment has an invalid shading-rate image
    // format and resource flags. A subsequent valid draw must still work.
    assert!(matches!(
        shading.set_state(pass, base, combiners, Some(color_target)),
        Err(Error::Unsupported(_))
    ));
    for image in [
        texture(device, TextureFormat::R8Unorm, [2, 2, 1], 1, 1),
        texture(device, TextureFormat::R8Uint, [2, 2, 1], 2, 1),
        texture(device, TextureFormat::R8Uint, [2, 2, 1], 1, 2),
    ] {
        assert_eq!(
            shading.set_state(pass, base, combiners, Some(&image)),
            Err(Error::Unsupported("DX12 shading rate image descriptor")),
        );
    }
    let foreign = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let foreign_image = texture(&foreign, TextureFormat::R8Uint, [1, 1, 1], 1, 1);
    assert_eq!(
        shading.set_state(pass, base, combiners, Some(&foreign_image)),
        Err(Error::WrongDevice),
    );
    if !image_caps.sum_combiner {
        assert!(matches!(
            shading.set_state(
                pass,
                base,
                [ShadingRateCombiner::Sum, ShadingRateCombiner::Passthrough],
                None,
            ),
            Err(Error::Unsupported(_))
        ));
    }
}

fn texture(
    device: &Device<Dx12>,
    format: TextureFormat,
    extent: [u32; 3],
    array_layers: u32,
    mip_levels: u32,
) -> Texture<Dx12> {
    device
        .create_texture(&TextureDesc {
            label: Some("invalid VRS image shape".into()),
            dimension: TextureDimension::D2,
            extent,
            array_layers,
            format,
            mip_levels,
            samples: 1,
            usage: TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap()
}

#[test]
fn shading_rate_domain_matches_native_adapter_options() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapters = instance.enumerate().unwrap();
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();
        println!(
            "{} VRS capabilities: {:?}",
            adapter.name,
            device.capabilities().shading_rate
        );
        assert_native_probe(&device);
    }
}

fn assert_native_probe(device: &Device<Dx12>) {
    let domain = device.native_interop().unwrap();
    let caps = device.capabilities().shading_rate;
    assert_eq!(device.shading_rate().is_some(), caps.is_some());
    // SAFETY: the native guard retains this COM device through the synchronous probes.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        let mut options6 = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
        let supported = native
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS6,
                std::ptr::from_mut(&mut options6).cast(),
                std::mem::size_of_val(&options6) as u32,
            )
            .is_ok()
            && options6.VariableShadingRateTier != D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED;
        assert_eq!(supported, caps.is_some());
        let Some(caps) = caps else { return };
        assert_eq!(
            caps.additional_rates,
            options6.AdditionalShadingRatesSupported.as_bool(),
        );
        match caps.image {
            Some(image) => {
                assert_eq!(
                    options6.VariableShadingRateTier,
                    D3D12_VARIABLE_SHADING_RATE_TIER_2,
                );
                assert_eq!(image.tile_size, options6.ShadingRateImageTileSize);
                let mut options10 = D3D12_FEATURE_DATA_D3D12_OPTIONS10::default();
                let sum = native
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS10,
                        std::ptr::from_mut(&mut options10).cast(),
                        std::mem::size_of_val(&options10) as u32,
                    )
                    .is_ok()
                    && options10.VariableRateShadingSumCombinerSupported.as_bool();
                assert_eq!(image.sum_combiner, sum);
            }
            None => assert!(
                options6.VariableShadingRateTier != D3D12_VARIABLE_SHADING_RATE_TIER_2
                    || options6.ShadingRateImageTileSize == 0,
            ),
        }
    }
}
