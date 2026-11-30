//! DX12 index-view query, direct list and bundle admission parity.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn index_buffer_view_queries_match_direct_and_bundle_recording() {
    use IndexFormat::{Uint16, Uint32};

    let instance = Dx12Instance::new().unwrap();
    let device = block(instance.open_default()).unwrap();
    let foreign = block(instance.open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let secondary = device.secondary().unwrap();
    let make_desc = |usage| BufferDesc {
        label: None,
        size: 16,
        usage,
        memory: MemoryClass::Device,
    };
    let index = device
        .create_buffer(&make_desc(BufferUsage::INDEX))
        .unwrap();
    let copy = device
        .create_buffer(&make_desc(BufferUsage::COPY_DST))
        .unwrap();
    let other = foreign
        .create_buffer(&make_desc(BufferUsage::INDEX))
        .unwrap();

    let format = TextureFormat::Rgba8Unorm;
    let target = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &target,
            &TextureViewDesc {
                format,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let signature = SecondaryRasterDesc {
        color_formats: vec![Some(format)],
        depth_stencil_format: None,
        samples: 1,
        multiview_mask: None,
    };
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Store,
    })];
    let pass_desc = RasterPassDesc {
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
    };

    for (label, buffer, range, format, expected) in [
        (
            "foreign index",
            &other,
            0..4,
            Uint32,
            Err(Error::WrongDevice),
        ),
        (
            "copy-only",
            &copy,
            0..4,
            Uint32,
            Err(Error::Unsupported("DX12 index buffer usage")),
        ),
        ("Uint16 offset 2", &index, 2..6, Uint16, Ok(())),
        (
            "Uint32 offset 2",
            &index,
            2..6,
            Uint32,
            Err(Error::InvalidRange),
        ),
        ("Uint16 final byte", &index, 10..16, Uint16, Ok(())),
        ("Uint32 final byte", &index, 4..16, Uint32, Ok(())),
        (
            "unaligned end",
            &index,
            4..10,
            Uint32,
            Err(Error::InvalidRange),
        ),
        (
            "out of bounds",
            &index,
            8..20,
            Uint32,
            Err(Error::InvalidRange),
        ),
        (
            "reversed",
            &index,
            std::ops::Range { start: 8, end: 4 },
            Uint32,
            Err(Error::InvalidRange),
        ),
    ] {
        assert_eq!(
            device.index_buffer_view_support(buffer, range.clone(), format),
            expected,
            "{label}: query"
        );

        let mut encoder = device.encoder(lane).unwrap();
        encoder
            .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &target,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition {
                    from: TextureUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: TextureUses {
                        stages: StageMask::COLOR_OUTPUT,
                        accesses: AccessMask::COLOR_WRITE,
                    },
                },
                layout: Some((ImageLayout::Undefined, ImageLayout::ColorAttachment)),
                ownership: None,
            })])
            .unwrap();
        let mut pass = encoder.begin_raster(&pass_desc).unwrap();
        assert_eq!(
            pass.set_index_buffer(buffer, range.clone(), format),
            expected,
            "{label}: direct"
        );
        if expected.is_ok() {
            pass.finish().unwrap();
        } else {
            drop(pass);
        }
        if expected.is_ok() {
            encoder.finish().unwrap();
        }

        let mut bundle = secondary.begin(&signature).unwrap();
        assert_eq!(
            bundle.set_index_buffer(buffer, range, format),
            expected,
            "{label}: bundle"
        );
    }
    println!("index usage, offset and byte-range cases agreed across query, direct and bundle");
}
