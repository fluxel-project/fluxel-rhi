//! Role isolation for sampled component-mapped texture views.

use super::*;

#[test]
fn identity_component_mapping_is_sampled_only() {
    check_roles(TextureComponentMapping::IDENTITY);
}

#[test]
fn rearranged_component_mapping_is_sampled_only() {
    check_roles(TextureComponentMapping([
        TextureComponent::Blue,
        TextureComponent::Red,
        TextureComponent::One,
        TextureComponent::Zero,
    ]));
}

fn check_roles(mapping: TextureComponentMapping) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING
                | TextureUsage::STORAGE_BINDING
                | TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let desc = TextureViewDesc {
        format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    };
    device
        .sampled_texture_view_support(&texture, &desc, mapping)
        .unwrap();
    let mapped = device
        .create_sampled_texture_view(&texture, &desc, mapping)
        .unwrap();
    let storage = device
        .create_texture_view_with_usage(&texture, &desc, TextureUsage::STORAGE_BINDING)
        .unwrap();
    let attachment = device
        .create_texture_view_with_usage(&texture, &desc, TextureUsage::RENDER_ATTACHMENT)
        .unwrap();

    let sampled_layout = layout(BindingType::SampledTexture {
        sample: TextureSampleType::Float,
        dimension: TextureViewDimension::D2,
        multisampled: false,
    });
    let storage_layout = layout(BindingType::StorageTexture {
        format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2,
        access: StorageAccess::Write,
    });
    let sampled_layout = device.create_bind_group_layout(&sampled_layout).unwrap();
    let storage_layout = device.create_bind_group_layout(&storage_layout).unwrap();

    bind(&device, &sampled_layout, &mapped).unwrap();
    assert_eq!(
        bind(&device, &storage_layout, &mapped),
        Err(Error::Unsupported("DX12 storage texture without UAV"))
    );
    bind(&device, &storage_layout, &storage).unwrap();

    assert_eq!(
        record_attachment(&device, lane, &mapped),
        Err(Error::Unsupported("DX12 texture RTV"))
    );
    record_attachment(&device, lane, &attachment).unwrap();
    println!("{mapping:?}: sampled SRV only; explicit UAV and RTV controls accepted");
}

fn layout(ty: BindingType) -> BindGroupLayoutDesc {
    BindGroupLayoutDesc {
        label: None,
        entries: vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: vec![ShaderStage::Compute],
            ty,
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        }],
    }
}

fn bind(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    view: &TextureView<Dx12>,
) -> Result<()> {
    device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(view),
            }],
        })
        .map(drop)
}

fn record_attachment(device: &Device<Dx12>, lane: LaneId, view: &TextureView<Dx12>) -> Result<()> {
    let mut encoder = device.encoder(lane)?;
    encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &[Some(ColorAttachment {
                view: AttachmentView::Texture(view),
                resolve_target: None,
                load: LoadOp::Discard,
                store: StoreOp::Discard,
            })],
            depth_stencil: None,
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
