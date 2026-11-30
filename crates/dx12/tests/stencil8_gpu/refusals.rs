//! Public depth-plane operations must not escape a `Stencil8` texture.

use super::*;

fn stencil_texture(device: &Device<Dx12>) -> Texture<Dx12> {
    device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Stencil8,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::TEXTURE_BINDING
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap()
}

fn view(aspects: TextureAspects) -> TextureViewDesc {
    TextureViewDesc {
        format: TextureFormat::Stencil8,
        dimension: TextureViewDimension::D2,
        aspects,
        mips: 0..1,
        layers: 0..1,
    }
}

fn stencil_uses(accesses: AccessMask) -> TextureUses {
    TextureUses {
        stages: StageMask::FRAGMENT,
        accesses,
    }
}

#[test]
fn stencil8_refuses_depth_aspect_views_transitions_and_transfers() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let texture = stencil_texture(&device);
    let depth = view(TextureAspects::DEPTH);
    assert!(device.texture_view_support(&texture, &depth).is_err());
    assert!(device.create_view(&texture, &depth).is_err());
    assert!(
        device
            .texture_view_usage_support(&texture, &depth, TextureUsage::RENDER_ATTACHMENT)
            .is_err()
    );
    assert!(
        device
            .create_texture_view_with_usage(&texture, &depth, TextureUsage::TEXTURE_BINDING)
            .is_err()
    );

    let staging = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let region = || TextureRegion {
        texture: &texture,
        mip: 0,
        origin: [0, 0, 0],
        extent: [4, 4, 1],
        aspect: TextureAspects::DEPTH,
    };
    let layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: 256,
        rows_per_image: 4,
    };
    let mut encoder = device.encoder(lane).unwrap();
    assert!(
        encoder
            .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &texture,
                    aspects: TextureAspects::DEPTH,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition {
                    from: stencil_uses(AccessMask::STENCIL_WRITE),
                    to: stencil_uses(AccessMask::DEPTH_WRITE),
                },
                layout: Some((
                    ImageLayout::DepthStencilAttachment,
                    ImageLayout::DepthStencilAttachment,
                )),
                ownership: None,
            })])
            .is_err()
    );
    let upload = TexelCopyBufferLayout {
        bytes_per_row: 16,
        ..layout
    };
    let fresh_encoder = || device.encoder(lane).unwrap();
    assert!(
        fresh_encoder()
            .write_texture(region(), upload, &[0; 64])
            .is_err()
    );
    assert!(
        fresh_encoder()
            .texture_to_buffer(region(), &staging, layout)
            .is_err()
    );
    assert!(
        fresh_encoder()
            .buffer_to_texture(&staging, layout, region())
            .is_err()
    );
    assert!(
        fresh_encoder()
            .clear_texture(&texture, 0..1, 0..1, TextureClearValue::Depth(0.5),)
            .is_err()
    );
}

#[test]
fn stencil8_refuses_public_depth_attachment_load_write_and_read_only_forms() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let texture = stencil_texture(&device);
    let stencil = device
        .create_view(&texture, &view(TextureAspects::STENCIL))
        .unwrap();
    for attachment in [
        DepthStencilAttachment {
            view: AttachmentView::Texture(&stencil),
            depth: Some((LoadOp::Clear(0.25), StoreOp::Store)),
            stencil: None,
            depth_read_only: false,
            stencil_read_only: false,
        },
        DepthStencilAttachment {
            view: AttachmentView::Texture(&stencil),
            depth: Some((LoadOp::Load, StoreOp::Store)),
            stencil: Some((LoadOp::Clear(3), StoreOp::Store)),
            depth_read_only: true,
            stencil_read_only: false,
        },
        DepthStencilAttachment {
            view: AttachmentView::Texture(&stencil),
            depth: Some((LoadOp::Load, StoreOp::Store)),
            stencil: None,
            depth_read_only: false,
            stencil_read_only: false,
        },
    ] {
        let mut encoder = device.encoder(lane).unwrap();
        assert_eq!(
            encoder
                .begin_raster(&RasterPassDesc {
                    label: None,
                    colors: &[],
                    depth_stencil: Some(attachment),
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
                })
                .err(),
            Some(Error::InvalidState)
        );
    }
}
