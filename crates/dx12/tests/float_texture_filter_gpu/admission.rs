//! Multisample typed-load admission for non-filterable float, integer, and depth views.

use super::*;

#[test]
fn multisample_nonfilterable_views_use_typed_load_slots() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    check(
        &device,
        "float",
        TextureFormat::Rgba32Float,
        TextureAspects::COLOR,
        TextureSampleType::Float,
    );
    check(
        &device,
        "uint",
        TextureFormat::Rgba8Uint,
        TextureAspects::COLOR,
        TextureSampleType::Uint,
    );
    check(
        &device,
        "depth",
        TextureFormat::Depth32Float,
        TextureAspects::DEPTH,
        TextureSampleType::Depth,
    );
}

fn check(
    device: &Device<Dx12>,
    label: &str,
    format: TextureFormat,
    aspects: TextureAspects,
    sample: TextureSampleType,
) {
    let desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format,
        mip_levels: 1,
        samples: 4,
        usage: TextureUsage::TEXTURE_BINDING,
        view_formats: vec![],
    };
    let support = match device.texture_support(&desc) {
        Support::Supported(support) => support,
        Support::Unsupported(reason) => {
            assert_eq!(
                device.create_texture(&desc).err(),
                Some(Error::Unsupported(reason))
            );
            eprintln!("SKIP: {label} native multisample route unsupported: {reason}");
            return;
        }
    };
    assert!(support.sample_counts.contains(&4));
    assert!(
        !support.filterable,
        "{format:?} multisample binding is load-only"
    );
    let texture = device.create_texture(&desc).unwrap();
    let multisample_view = view(device, &texture, format, aspects);
    let layout = layout(device, sample, true);
    let accepted = device.create_bind_group(&BindGroupDesc {
        label: None,
        layout: &layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(&multisample_view),
        }],
    });
    assert!(
        accepted.is_ok(),
        "{label}: typed multisample view must bind"
    );

    // A view's sample count is part of its binding contract. In particular,
    // Float+multisampled remains legal despite `filterable == false`; the
    // invalidity here is the single-sample view/slot mismatch, not filtering.
    let single_desc = TextureDesc { samples: 1, ..desc };
    let single = device.create_texture(&single_desc).unwrap();
    let single_view = view(device, &single, format, aspects);
    let mismatch = device.create_bind_group(&BindGroupDesc {
        label: None,
        layout: &layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(&single_view),
        }],
    });
    assert!(
        matches!(mismatch, Err(Error::InvalidState)),
        "{label}: single-sample view must not satisfy a multisample slot"
    );
    println!("{format:?} 4x typed load binding accepted, filterable=false, 1x mismatch rejected");
}

fn layout(
    device: &Device<Dx12>,
    sample: TextureSampleType,
    multisampled: bool,
) -> BindGroupLayout<Dx12> {
    device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::SampledTexture {
                    sample,
                    dimension: TextureViewDimension::D2,
                    multisampled,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap()
}

fn view(
    device: &Device<Dx12>,
    texture: &Texture<Dx12>,
    format: TextureFormat,
    aspects: TextureAspects,
) -> TextureView<Dx12> {
    device
        .create_view(
            texture,
            &TextureViewDesc {
                format,
                dimension: TextureViewDimension::D2,
                aspects,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap()
}
