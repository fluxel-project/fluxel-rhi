//! DX12 texture-copy admission agrees with recording before any submission.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn copy_texture_support_matches_fresh_encoder_recording() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let rgba = texture(&device, TextureFormat::Rgba8Unorm, 1, both(), [4, 4, 1]);
    let rgba2 = texture(&device, TextureFormat::Rgba8Unorm, 1, both(), [4, 4, 1]);
    let no_src = texture(
        &device,
        TextureFormat::Rgba8Unorm,
        1,
        TextureUsage::COPY_DST,
        [4, 4, 1],
    );
    check(
        &device,
        "missing-copy-src",
        full(&no_src),
        full(&rgba2),
        Err(Error::Unsupported(
            "DX12 texture copy requires COPY_SRC and COPY_DST usage",
        )),
    );
    let no_dst = texture(
        &device,
        TextureFormat::Rgba8Unorm,
        1,
        TextureUsage::COPY_SRC,
        [4, 4, 1],
    );
    check(
        &device,
        "missing-copy-dst",
        full(&rgba),
        full(&no_dst),
        Err(Error::Unsupported(
            "DX12 texture copy requires COPY_SRC and COPY_DST usage",
        )),
    );
    let r32 = texture(&device, TextureFormat::R32Uint, 1, both(), [4, 4, 1]);
    check(
        &device,
        "format-mismatch",
        full(&rgba),
        full(&r32),
        Err(Error::Unsupported("DX12 texture copy format or extent")),
    );
    let short = TextureRegion {
        extent: [3, 4, 1],
        ..full(&rgba)
    };
    check(
        &device,
        "extent-mismatch",
        short,
        full(&rgba2),
        Err(Error::Unsupported("DX12 texture copy format or extent")),
    );
    let invalid_aspect = TextureRegion {
        aspect: TextureAspects::DEPTH,
        ..full(&rgba)
    };
    check(
        &device,
        "aspect-mismatch",
        invalid_aspect,
        full(&rgba2),
        Err(Error::Unsupported("DX12 texture copy format or extent")),
    );
    check(
        &device,
        "invalid-color-aspect",
        TextureRegion {
            aspect: TextureAspects::DEPTH,
            ..full(&rgba)
        },
        TextureRegion {
            aspect: TextureAspects::DEPTH,
            ..full(&rgba2)
        },
        Err(Error::InvalidRange),
    );
    let overlap_src = TextureRegion {
        origin: [0, 0, 0],
        extent: [3, 4, 1],
        ..full(&rgba)
    };
    let overlap_dst = TextureRegion {
        origin: [1, 0, 0],
        extent: [3, 4, 1],
        ..full(&rgba)
    };
    check(
        &device,
        "overlap",
        overlap_src,
        overlap_dst,
        Err(Error::Unsupported(
            "DX12 overlapping subresource texture copy",
        )),
    );
    depth_cases(&device);
    multisample_cases(&device);
    bc_cases(&device);
}

fn bc_cases(device: &Device<Dx12>) {
    let desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [8, 8, 1],
        array_layers: 1,
        format: TextureFormat::Bc1RgbaUnorm,
        mip_levels: 1,
        samples: 1,
        usage: both(),
        view_formats: vec![],
    };
    if let Support::Unsupported(reason) = device.texture_support(&desc) {
        eprintln!("SKIP: BC1 copy allocation unsupported: {reason}");
        return;
    }
    let source = device.create_texture(&desc).unwrap();
    let target = device.create_texture(&desc).unwrap();
    for (label, origin, extent) in [
        ("BC interior origin misalignment", [1, 0, 0], [4, 4, 1]),
        ("BC short block not at texture edge", [0, 0, 0], [3, 4, 1]),
    ] {
        check(
            device,
            label,
            TextureRegion {
                origin,
                extent,
                ..full(&source)
            },
            TextureRegion {
                extent,
                ..full(&target)
            },
            Err(Error::InvalidRange),
        );
    }
}

fn depth_cases(device: &Device<Dx12>) {
    let usage = both();
    let a = texture(device, TextureFormat::Depth32Float, 1, usage, [4, 4, 1]);
    let b = texture(device, TextureFormat::Depth32Float, 1, usage, [4, 4, 1]);
    let partial = TextureRegion {
        aspect: TextureAspects::DEPTH,
        origin: [1, 1, 0],
        extent: [1, 1, 1],
        ..full(&a)
    };
    check(
        device,
        "depth-partial",
        partial,
        TextureRegion {
            aspect: TextureAspects::DEPTH,
            extent: [1, 1, 1],
            ..full(&b)
        },
        Err(Error::Unsupported(
            "DX12 depth and MSAA texture copies require full subresources",
        )),
    );
}

fn multisample_cases(device: &Device<Dx12>) {
    let desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 4,
        usage: both(),
        view_formats: vec![],
    };
    if matches!(device.texture_support(&desc), Support::Unsupported(_)) {
        eprintln!("SKIP: 4x MSAA copy texture unavailable");
        return;
    }
    let a = device.create_texture(&desc).unwrap();
    let b = device.create_texture(&desc).unwrap();
    let partial = TextureRegion {
        origin: [1, 1, 0],
        extent: [1, 1, 1],
        ..full(&a)
    };
    check(
        device,
        "msaa-partial",
        partial,
        TextureRegion {
            extent: [1, 1, 1],
            ..full(&b)
        },
        Err(Error::Unsupported(
            "DX12 depth and MSAA texture copies require full subresources",
        )),
    );
    let single = texture(device, TextureFormat::Rgba8Unorm, 1, both(), [4, 4, 1]);
    check(
        device,
        "sample-mismatch",
        full(&a),
        full(&single),
        Err(Error::Unsupported("DX12 texture copy format or extent")),
    );
}

fn full(texture: &Texture<Dx12>) -> TextureRegion<'_, Dx12> {
    TextureRegion {
        texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [4, 4, 1],
        aspect: TextureAspects::COLOR,
    }
}

fn check(
    device: &Device<Dx12>,
    label: &str,
    src: TextureRegion<'_, Dx12>,
    dst: TextureRegion<'_, Dx12>,
    expected: Result<()>,
) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(lane).unwrap();
    let support = encoder.copy_texture_support(&src, &dst);
    let recorded = encoder.copy_texture(src, dst);
    println!("{label}: support={support:?} record={recorded:?}");
    assert_eq!(support, expected, "{label} support");
    assert_eq!(recorded, expected, "{label} record");
}

fn texture(
    device: &Device<Dx12>,
    format: TextureFormat,
    samples: u32,
    usage: TextureUsage,
    extent: [u32; 3],
) -> Texture<Dx12> {
    device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent,
            array_layers: 1,
            format,
            mip_levels: 1,
            samples,
            usage,
            view_formats: vec![],
        })
        .unwrap()
}
fn both() -> TextureUsage {
    TextureUsage::COPY_SRC | TextureUsage::COPY_DST
}
