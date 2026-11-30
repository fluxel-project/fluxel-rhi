//! Descriptor-role admission for combined depth/stencil allocations.

use super::*;

#[test]
fn combined_depth_default_roles_agree_with_explicit_view_queries() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    let sampled = TextureUsage::TEXTURE_BINDING;
    let attachment = TextureUsage::RENDER_ATTACHMENT;
    let combined = TextureAspects::DEPTH | TextureAspects::STENCIL;
    for format in FORMATS.iter().filter(|format| format.stencil.is_some()) {
        let dsv = supports(
            &native,
            format.attachment,
            D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL,
        );
        let srv = supports(&native, format.allocation, D3D12_FORMAT_SUPPORT1_TEXTURE2D)
            && [format.depth, format.stencil.unwrap()]
                .into_iter()
                .all(|plane| supports(&native, plane, D3D12_FORMAT_SUPPORT1_SHADER_LOAD));
        for usage in [sampled, attachment, sampled | attachment] {
            let texture_desc = TextureDesc {
                label: None,
                dimension: TextureDimension::D2,
                extent: [4, 4, 1],
                array_layers: 1,
                format: format.core,
                mip_levels: 1,
                samples: 1,
                usage,
                view_formats: vec![],
            };
            let created = device.create_texture(&texture_desc);
            assert_eq!(created.is_ok(), dsv && (!usage.contains(sampled) || srv));
            let texture = match device.texture_support(&texture_desc) {
                Support::Unsupported(reason) => {
                    assert_eq!(created.err(), Some(Error::Unsupported(reason)));
                    eprintln!("SKIP: {:?} {usage:?}: {reason}", format.core);
                    continue;
                }
                Support::Supported(facts) => {
                    assert_eq!(facts.compatible_view_formats, [format.core]);
                    created.unwrap()
                }
            };
            for (aspects, sample_type) in [
                (TextureAspects::DEPTH, TextureSampleType::Depth),
                (TextureAspects::STENCIL, TextureSampleType::Uint),
                (combined, TextureSampleType::Depth),
            ] {
                let desc = TextureViewDesc {
                    format: format.core,
                    dimension: TextureViewDimension::D2,
                    aspects,
                    mips: 0..1,
                    layers: 0..1,
                };
                let default = device.create_view(&texture, &desc);
                let query = device.texture_view_support(&texture, &desc);
                let can_sample = aspects != combined && usage.contains(sampled);
                let can_attach = aspects == combined && usage.contains(attachment);
                assert_eq!(
                    query,
                    if can_sample || can_attach {
                        Ok(())
                    } else {
                        Err(Error::Unsupported(
                            "DX12 depth/stencil view has no descriptor role",
                        ))
                    },
                    "{:?} {usage:?} {aspects:?}",
                    format.core
                );
                assert_eq!(query, default.as_ref().map(|_| ()).map_err(Clone::clone));
                if let Ok(view) = default {
                    let binding = bind(&device, &view, desc.dimension, false, sample_type);
                    if can_sample {
                        assert_eq!(binding, Ok(()));
                    } else {
                        assert_eq!(
                            binding,
                            Err(Error::Unsupported("DX12 sampled texture without SRV"))
                        );
                    }
                    if usage.contains(attachment) {
                        assert_eq!(
                            record_attachment(&device, &view, aspects).is_ok(),
                            can_attach
                        );
                    }
                }
                check_explicit_role(&device, &texture, &desc, sampled, can_sample, sample_type);
                check_explicit_role(
                    &device,
                    &texture,
                    &desc,
                    attachment,
                    can_attach,
                    sample_type,
                );
                check_explicit_role(
                    &device,
                    &texture,
                    &desc,
                    sampled | attachment,
                    false,
                    sample_type,
                );
                println!(
                    "{:?} {usage:?} {aspects:?}: sampled={can_sample}, attachment={can_attach}",
                    format.core
                );
            }
        }
    }
}

fn record_attachment(
    device: &Device<Dx12>,
    view: &TextureView<Dx12>,
    aspects: TextureAspects,
) -> Result<()> {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(lane)?;
    encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &[],
            depth_stencil: Some(DepthStencilAttachment {
                view: AttachmentView::Texture(view),
                depth: (aspects.0 & TextureAspects::DEPTH.0 != 0)
                    .then_some((LoadOp::Load, StoreOp::Store)),
                stencil: (aspects.0 & TextureAspects::STENCIL.0 != 0)
                    .then_some((LoadOp::Load, StoreOp::Store)),
                depth_read_only: false,
                stencil_read_only: false,
            }),
            render_area: Rect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })?
        .finish()?;
    encoder.finish().map(drop)
}

fn check_explicit_role(
    device: &Device<Dx12>,
    texture: &Texture<Dx12>,
    desc: &TextureViewDesc,
    usage: TextureUsage,
    expected: bool,
    sample_type: TextureSampleType,
) {
    let queried = device.texture_view_usage_support(texture, desc, usage);
    let created = device.create_texture_view_with_usage(texture, desc, usage);
    assert_eq!(queried.is_ok(), expected, "{desc:?} {usage:?}");
    assert_eq!(queried, created.as_ref().map(|_| ()).map_err(Clone::clone));
    if let Ok(view) = created
        && usage == TextureUsage::TEXTURE_BINDING
    {
        assert_eq!(
            bind(device, &view, desc.dimension, false, sample_type),
            Ok(())
        );
    }
}
