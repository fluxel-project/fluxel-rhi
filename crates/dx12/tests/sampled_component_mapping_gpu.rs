//! Native sampling component mapping and sampled-only view admission.

#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

#[path = "sampled_component_mapping_gpu/readback.rs"]
mod readback;
#[path = "sampled_component_mapping_gpu/roles.rs"]
mod roles;
#[path = "support/single_submission.rs"]
mod single_submission;
#[path = "support/mod.rs"]
mod support;

use single_submission::submit;
use support::block;

#[test]
fn mapped_view_query_and_creation_agree_on_rejected_descriptors() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().sampled_texture_component_mapping);
    let texture_desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::TEXTURE_BINDING,
        view_formats: vec![],
    };
    let view = TextureViewDesc {
        format: texture_desc.format,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    };
    let sampled = device.create_texture(&texture_desc).unwrap();
    let copy_only = device
        .create_texture(&TextureDesc {
            usage: TextureUsage::COPY_DST,
            ..texture_desc.clone()
        })
        .unwrap();
    let depth = device
        .create_texture(&TextureDesc {
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::TEXTURE_BINDING | TextureUsage::RENDER_ATTACHMENT,
            ..texture_desc
        })
        .unwrap();
    let depth_view = TextureViewDesc {
        format: TextureFormat::Depth32Float,
        aspects: TextureAspects::DEPTH,
        ..view.clone()
    };
    device
        .texture_view_usage_support(&depth, &depth_view, TextureUsage::TEXTURE_BINDING)
        .unwrap();

    for (texture, desc, reason) in [
        (
            &sampled,
            TextureViewDesc {
                mips: 0..2,
                ..view.clone()
            },
            "DX12 D2/D2Array texture view",
        ),
        (
            &sampled,
            TextureViewDesc {
                layers: 1..2,
                ..view.clone()
            },
            "DX12 D2/D2Array texture view",
        ),
        (
            &sampled,
            TextureViewDesc {
                format: TextureFormat::Rgba16Float,
                ..view.clone()
            },
            "DX12 texture view format",
        ),
        (&copy_only, view, "DX12 sampled color texture view"),
        (
            &depth,
            depth_view,
            "sampled component mapping requires a color view",
        ),
    ] {
        let mapping = TextureComponentMapping::IDENTITY;
        let expected = Error::Unsupported(reason);
        assert_eq!(
            device.sampled_texture_view_support(texture, &desc, mapping),
            Err(expected.clone()),
        );
        assert_eq!(
            device
                .create_sampled_texture_view(texture, &desc, mapping)
                .err(),
            Some(expected),
        );
    }
    println!("mapped query and creation rejected the same range, format, usage and aspect cases");
}
