//! Resolve admission rejects a volume attachment slice as its destination.

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

use super::block;

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const SHAPE: Error = Error::Unsupported(
    "DX12 resolve requires matching 2D multisample color source and single-sample destination usages",
);

/// A volume destination is not a native D3D12 resolve target, even when the
/// selected mip and W slice have the same 2D extent as the MSAA source.
#[test]
fn standalone_resolve_refuses_nonzero_mip_volume_slice() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(lane) = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .map(|lane| lane.id)
    else {
        eprintln!("SKIP: DX12 graphics lane unavailable");
        return;
    };
    let Some((source, target)) = matching_resolve_and_volume_textures(&device) else {
        return;
    };

    let source = TextureRegion {
        texture: &source,
        mip: 0,
        origin: [0, 0, 0],
        extent: [4, 4, 1],
        aspect: TextureAspects::COLOR,
    };
    let target = TextureRegion {
        texture: &target,
        mip: 1,
        origin: [0, 0, 1],
        extent: [4, 4, 1],
        aspect: TextureAspects::COLOR,
    };
    let mut encoder = device.encoder(lane).unwrap();
    assert_eq!(encoder.resolve_support(&source, &target), Err(SHAPE));
    assert_eq!(encoder.resolve(source, target), Err(SHAPE));
}

/// Raster-pass resolve takes the attachment-view path and must keep its
/// distinct structured refusal for a 3D destination view.
#[test]
fn raster_resolve_refuses_nonzero_mip_volume_slice() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(lane) = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .map(|lane| lane.id)
    else {
        eprintln!("SKIP: DX12 graphics lane unavailable");
        return;
    };
    let Some((source, target)) = matching_resolve_and_volume_textures(&device) else {
        return;
    };
    device
        .texture_3d_attachment_slice_support(&target, FORMAT, 1, 1)
        .unwrap();
    let target = device
        .create_texture_3d_attachment_slice(&target, FORMAT, 1, 1)
        .unwrap();
    let source = device
        .create_view(
            &source,
            &TextureViewDesc {
                format: FORMAT,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&source),
        resolve_target: Some(AttachmentView::Texture(&target)),
        load: LoadOp::Discard,
        store: StoreOp::Discard,
    })];
    let mut encoder = device.encoder(lane).unwrap();
    assert_eq!(
        encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &colors,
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
            })
            .err(),
        Some(Error::Unsupported("DX12 resolve destination view")),
    );
}

fn matching_resolve_and_volume_textures(
    device: &Device<Dx12>,
) -> Option<(Texture<Dx12>, Texture<Dx12>)> {
    let source_desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: FORMAT,
        mip_levels: 1,
        samples: 4,
        usage: TextureUsage::RENDER_ATTACHMENT,
        view_formats: vec![],
    };
    let target_desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D3,
        extent: [8, 8, 4],
        array_layers: 1,
        format: FORMAT,
        mip_levels: 2,
        samples: 1,
        usage: TextureUsage::RENDER_ATTACHMENT,
        view_formats: vec![],
    };
    if let Support::Unsupported(reason) = device.texture_support(&source_desc) {
        eprintln!("SKIP: {FORMAT:?} 4x resolve source unsupported: {reason}");
        return None;
    }
    if let Support::Unsupported(reason) = device.texture_support(&target_desc) {
        eprintln!("SKIP: {FORMAT:?} volume attachment unsupported: {reason}");
        return None;
    }
    Some((
        device.create_texture(&source_desc).unwrap(),
        device.create_texture(&target_desc).unwrap(),
    ))
}
