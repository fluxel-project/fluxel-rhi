//! Exact agreement between standalone resolve admission and recording.

use super::*;
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const SHAPE: Error = Error::Unsupported(
    "DX12 resolve requires matching 2D multisample color source and single-sample destination usages",
);

#[test]
fn invalid_resolve_regions_report_the_same_error_before_recording() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let direct = lane(&device, LaneClass::Graphics).unwrap();
    let source = color(&device, FORMAT, 4, TextureUsage::RENDER_ATTACHMENT);
    let target = color(&device, FORMAT, 1, TextureUsage::COPY_DST);
    let other_format = color(
        &device,
        TextureFormat::Bgra8Unorm,
        1,
        TextureUsage::COPY_DST,
    );
    let missing_source_use = color(&device, FORMAT, 4, TextureUsage::TEXTURE_BINDING);
    let missing_target_use = color(&device, FORMAT, 1, TextureUsage::COPY_SRC);
    let single_sample_source = color(&device, FORMAT, 1, TextureUsage::COPY_SRC);
    let multisample_target = color(&device, FORMAT, 4, TextureUsage::RENDER_ATTACHMENT);

    for (label, from, to) in [
        ("format", region(&source), region(&other_format)),
        ("source usage", region(&missing_source_use), region(&target)),
        ("target usage", region(&source), region(&missing_target_use)),
        (
            "source samples",
            region(&single_sample_source),
            region(&target),
        ),
        (
            "target samples",
            region(&source),
            region(&multisample_target),
        ),
        (
            "aspect",
            TextureRegion {
                aspect: TextureAspects::DEPTH,
                ..region(&source)
            },
            region(&target),
        ),
        (
            "extent mismatch",
            region(&source),
            TextureRegion {
                extent: [7, 8, 1],
                ..region(&target)
            },
        ),
    ] {
        reject(&device, direct, from, to, SHAPE, label);
    }
    for (label, from, to) in [
        (
            "source origin",
            TextureRegion {
                origin: [1, 0, 0],
                ..region(&source)
            },
            region(&target),
        ),
        (
            "target mip",
            region(&source),
            TextureRegion {
                mip: 1,
                ..region(&target)
            },
        ),
        (
            "target array layer",
            region(&source),
            TextureRegion {
                origin: [0, 0, 2],
                ..region(&target)
            },
        ),
    ] {
        reject(&device, direct, from, to, Error::InvalidRange, label);
    }
    if let Some(compute) = lane(&device, LaneClass::Compute) {
        reject(
            &device,
            compute,
            region(&source),
            region(&target),
            Error::Unsupported("DX12 resolve requires graphics queue"),
            "compute lane",
        );
    } else {
        eprintln!("SKIP: DX12 compute lane unavailable");
    }
}

#[test]
fn non_resolvable_multisample_attachment_is_refused_at_pass_begin() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let direct = lane(&device, LaneClass::Graphics).unwrap();
    let format = [
        (TextureFormat::Rgba8Uint, DXGI_FORMAT_R8G8B8A8_UINT),
        (TextureFormat::R32Uint, DXGI_FORMAT_R32_UINT),
        (TextureFormat::Rgba8Sint, DXGI_FORMAT_R8G8B8A8_SINT),
    ]
    .into_iter()
    .find_map(|(format, native)| {
        let multisample = desc(format, 4, TextureUsage::RENDER_ATTACHMENT);
        (matches!(device.texture_support(&multisample), Support::Supported(_))
            && native_lacks_resolve(&device, native))
        .then_some(format)
    });
    let Some(format) = format else {
        eprintln!("SKIP: no selected 4× render target lacks the native color resolve bit");
        return;
    };
    let source = color(&device, format, 4, TextureUsage::RENDER_ATTACHMENT);
    let target = color(&device, format, 1, TextureUsage::RENDER_ATTACHMENT);
    let expected = Error::Unsupported("DX12 color resolve format");
    reject(
        &device,
        direct,
        region(&source),
        region(&target),
        expected.clone(),
        "format feature",
    );

    let view = |texture| {
        device
            .create_view(
                texture,
                &TextureViewDesc {
                    format,
                    dimension: TextureViewDimension::D2,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
            )
            .unwrap()
    };
    let source = view(&source);
    let target = view(&target);
    let attachment = [Some(ColorAttachment {
        view: AttachmentView::Texture(&source),
        resolve_target: Some(AttachmentView::Texture(&target)),
        load: LoadOp::Load,
        store: StoreOp::Store,
    })];
    let mut encoder = device.encoder(direct).unwrap();
    let error = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &attachment,
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: 8,
                height: 8,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .err();
    assert_eq!(error, Some(expected));
    assert_eq!(encoder.finish().err(), Some(Error::InvalidState));
    println!("{format:?} is a 4× attachment without a native resolve bit; pass rejected");
}

fn reject(
    device: &Device<Dx12>,
    lane: LaneId,
    from: TextureRegion<'_, Dx12>,
    to: TextureRegion<'_, Dx12>,
    expected: Error,
    label: &str,
) {
    let mut encoder = device.encoder(lane).unwrap();
    let query = encoder.resolve_support(&from, &to);
    assert_eq!(query, Err(expected), "{label}");
    assert_eq!(encoder.resolve(from, to), query, "{label}");
    println!("{label}: {query:?}");
}

fn lane(device: &Device<Dx12>, class: LaneClass) -> Option<LaneId> {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == class)
        .map(|lane| lane.id)
}

fn region(texture: &Texture<Dx12>) -> TextureRegion<'_, Dx12> {
    TextureRegion {
        texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [8, 8, 1],
        aspect: TextureAspects::COLOR,
    }
}

fn desc(format: TextureFormat, samples: u32, usage: TextureUsage) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [8, 8, 1],
        array_layers: 2,
        format,
        mip_levels: 1,
        samples,
        usage,
        view_formats: vec![],
    }
}

fn color(
    device: &Device<Dx12>,
    format: TextureFormat,
    samples: u32,
    usage: TextureUsage,
) -> Texture<Dx12> {
    device
        .create_texture(&desc(format, samples, usage))
        .unwrap()
}

fn native_lacks_resolve(device: &Device<Dx12>, format: DXGI_FORMAT) -> bool {
    let interop = device.native_interop().unwrap();
    // SAFETY: the guard owns the native D3D12 device during the borrowed query.
    unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        let raw = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&raw).unwrap();
        let mut data = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        native
            .CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                std::ptr::from_mut(&mut data).cast(),
                std::mem::size_of_val(&data) as u32,
            )
            .is_ok()
            && !data
                .Support1
                .contains(D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE)
    }
}
