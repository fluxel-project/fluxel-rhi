//! Rate and image admission before any native shading-rate state change.

use fluxel_rhi_core::api::{Device, Error, RasterPass, ShadingRate, ShadingRateCombiner, Texture};
use fluxel_rhi_dx12::Dx12;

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
