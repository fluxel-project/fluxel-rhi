//! Complete staged initialization and malformed initialization admission.

#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

#[path = "staged_initialization_gpu/buffer.rs"]
mod buffer;
#[path = "staged_initialization_gpu/depth.rs"]
mod depth;
#[path = "support/single_submission.rs"]
mod single_submission;
#[path = "support/mod.rs"]
mod support;
#[path = "staged_initialization_gpu/texture.rs"]
mod texture;

use single_submission::submit;
use support::block;

#[test]
fn malformed_late_mip_leaves_no_submittable_partial_initialization() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 3,
        samples: 1,
        usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        view_formats: vec![],
    };
    let data = [
        TextureInitData {
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 16,
                rows_per_image: 4,
            },
            bytes: &[0x9e; 64],
        },
        TextureInitData {
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 8,
                rows_per_image: 2,
            },
            bytes: &[0xf5; 16],
        },
        TextureInitData {
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 4,
                rows_per_image: 1,
            },
            bytes: &[0xc1; 3],
        },
    ];
    let mut early = device.encoder(lane).unwrap();
    assert!(matches!(
        device.create_texture_initialized(&mut early, &desc, &data[..2]),
        Err(Error::InvalidRange)
    ));
    drop(
        early
            .finish()
            .expect("missing entries fail before recording"),
    );

    let mut late = device.encoder(lane).unwrap();
    assert!(matches!(
        device.create_texture_initialized(&mut late, &desc, &data),
        Err(Error::InvalidRange)
    ));
    assert!(matches!(late.finish(), Err(Error::InvalidState)));
    println!(
        "missing mip entries leave the encoder usable; truncated final mip cannot produce recorded work"
    );
}
