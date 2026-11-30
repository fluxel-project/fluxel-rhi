//! Compare exact texture sample-count queries with real DX12 allocations.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

#[path = "msaa_counts_gpu/attachment_views.rs"]
mod attachment_views;
#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn queried_samples_match_exact_valid_and_invalid_texture_allocations() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let color = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [9, 5, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::RENDER_ATTACHMENT,
        view_formats: vec![],
    };
    let sampled_attachment = TextureUsage::TEXTURE_BINDING | TextureUsage::RENDER_ATTACHMENT;
    let cases = [
        ("2D color", color.clone()),
        (
            "2D color array",
            TextureDesc {
                array_layers: 2,
                ..color.clone()
            },
        ),
        (
            "2D sampled depth",
            TextureDesc {
                format: TextureFormat::Depth32Float,
                usage: sampled_attachment,
                ..color.clone()
            },
        ),
        (
            "2D reinterpreted color",
            TextureDesc {
                usage: sampled_attachment,
                view_formats: vec![TextureFormat::Rgba8UnormSrgb],
                ..color.clone()
            },
        ),
        (
            "2D with mip chain",
            TextureDesc {
                mip_levels: 2,
                ..color.clone()
            },
        ),
        (
            "2D storage",
            TextureDesc {
                format: TextureFormat::R32Uint,
                usage: TextureUsage::STORAGE_BINDING,
                ..color.clone()
            },
        ),
        (
            "1D color",
            TextureDesc {
                dimension: TextureDimension::D1,
                extent: [9, 1, 1],
                ..color.clone()
            },
        ),
        (
            "3D color",
            TextureDesc {
                dimension: TextureDimension::D3,
                extent: [9, 5, 3],
                ..color
            },
        ),
    ];
    for (label, desc) in cases {
        check_counts(&device, label, desc);
    }
}

fn check_counts(device: &Device<Dx12>, label: &str, desc: TextureDesc) {
    let mut direct_success = Vec::new();
    let mut advertised = Vec::new();
    for samples in [0, 1, 2, 3, 4, 8, 16, 32, 64] {
        let request = TextureDesc {
            samples,
            ..desc.clone()
        };
        let queried = device.texture_support(&request);
        let created = device.create_texture(&request);
        match queried {
            Support::Supported(facts) => {
                created.unwrap_or_else(|error| panic!("{label} ({samples} samples): {error:?}"));
                assert!(
                    facts.sample_counts.contains(&samples),
                    "{label} omitted the requested count"
                );
                if samples > 1 {
                    assert_eq!(facts.max_mips, 1, "{label} ({samples} samples)");
                    let mip_chain = TextureDesc {
                        mip_levels: 2,
                        ..request
                    };
                    assert_refused(device, &mip_chain, label);
                } else {
                    check_mip_ceiling(device, &request, facts.max_mips, label);
                }
                direct_success.push(samples);
                advertised.push((samples, facts.sample_counts));
            }
            Support::Unsupported(reason) => {
                assert_eq!(
                    created.err(),
                    Some(Error::Unsupported(reason)),
                    "{label} ({samples} samples)"
                );
            }
        }
    }
    assert!(
        direct_success.contains(&1),
        "{label} lost single-sample support"
    );
    for (requested, counts) in advertised {
        assert_eq!(
            counts, direct_success,
            "{label} queried with {requested} samples"
        );
    }
    println!("{label}: exact sample counts {direct_success:?}");
}

fn check_mip_ceiling(device: &Device<Dx12>, desc: &TextureDesc, max_mips: u32, label: &str) {
    assert!(
        matches!(max_mips, 1 | 4),
        "{label}: {max_mips} mips for a maximum axis of 9"
    );
    let at_limit = TextureDesc {
        mip_levels: max_mips,
        ..desc.clone()
    };
    let Support::Supported(facts) = device.texture_support(&at_limit) else {
        panic!("{label} rejected its advertised mip ceiling {max_mips}");
    };
    assert_eq!(facts.max_mips, max_mips, "{label}");
    device.create_texture(&at_limit).unwrap();
    assert_refused(
        device,
        &TextureDesc {
            mip_levels: max_mips + 1,
            ..at_limit
        },
        label,
    );
    println!("{label}: single-sample mip ceiling {max_mips}");
}

fn assert_refused(device: &Device<Dx12>, desc: &TextureDesc, label: &str) {
    let Support::Unsupported(reason) = device.texture_support(desc) else {
        panic!(
            "{label} accepted {} mips at {} samples",
            desc.mip_levels, desc.samples
        );
    };
    assert_eq!(
        device.create_texture(desc).err(),
        Some(Error::Unsupported(reason)),
        "{label}"
    );
}
