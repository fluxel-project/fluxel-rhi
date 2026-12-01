//! Public rate eligibility for the declared attachment sample count.

use crate::api::{ShadingRate, ShadingRateCapabilities};

#[test]
fn shading_rate_sample_counts_require_the_additional_rate_capability() {
    use ShadingRate::{X1Y1, X1Y2, X2Y1, X2Y2, X2Y4, X4Y2, X4Y4};

    let baseline = ShadingRateCapabilities {
        additional_rates: false,
        image: None,
    };
    let extended = ShadingRateCapabilities {
        additional_rates: true,
        ..baseline
    };
    let counts = [0, 1, 2, 3, 4, 8, 16, 32];
    let supported = |caps: ShadingRateCapabilities, rate| {
        counts
            .into_iter()
            .filter(|&samples| caps.supports(rate, samples))
            .collect::<Vec<_>>()
    };
    for caps in [baseline, extended] {
        assert_eq!(supported(caps, X1Y1), [1, 2, 4, 8, 16]);
        for rate in [X1Y2, X2Y1, X2Y2] {
            assert_eq!(supported(caps, rate), [1, 2, 4], "{rate:?}");
        }
    }
    for rate in [X2Y4, X4Y2, X4Y4] {
        assert!(supported(baseline, rate).is_empty(), "{rate:?}");
    }
    assert_eq!(supported(extended, X2Y4), [1, 2]);
    for rate in [X4Y2, X4Y4] {
        assert_eq!(supported(extended, rate), [1], "{rate:?}");
    }
}
