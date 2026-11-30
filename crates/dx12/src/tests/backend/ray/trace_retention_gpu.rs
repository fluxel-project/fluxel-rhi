//! Native encoder retention regression coverage for rejected ray dispatches.
//!
//! Shader-table validation must complete before dispatch records any buffer
//! ownership. This uses a valid raygen region followed by an invalid optional
//! section to guard against a future incremental validation implementation.

use super::*;
use crate::Dx12Instance;
use fluxel_rhi_core::api::*;

#[path = "../support.rs"]
mod support;
use support::block;

#[test]
fn rejected_optional_ray_section_preserves_encoder_buffer_owners() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray {
        eprintln!("SKIP: DXR unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let shader_table_buffer = || {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size: 64,
                usage: BufferUsage::SHADER_TABLE,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let raygen = shader_table_buffer();
    let invalid_miss = shader_table_buffer();
    let retained_before_dispatch = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let table = ShaderTable {
        raygen: ShaderTableRegion {
            buffer: raygen,
            offset: 0,
            size: 32,
            stride: 32,
        },
        miss: Some(ShaderTableRegion {
            buffer: invalid_miss,
            offset: 0,
            size: 31,
            stride: 0,
        }),
        hit: None,
        callable: None,
    };
    // SAFETY: this test creates the encoder from its own live device and only
    // examines its private retention vector before the encoder is submitted.
    let mut encoder = super::super::encoder::Dx12Encoder::new(
        unsafe { device.native_ref() },
        lane,
    )
    .unwrap();
    // The seed does not alias any table section. It proves that rejection
    // leaves existing ownership unchanged and adds no partial table owners.
    // SAFETY: the seed belongs to this device and its native value is cloned
    // only into the encoder's private completion-retention storage.
    encoder
        .buffers
        .push(unsafe { retained_before_dispatch.native_ref() }.clone());
    let original_owner = encoder.buffers[0].resource.clone();

    assert!(matches!(
        super::trace::dispatch(&mut encoder, &table, [1, 1, 1]),
        Err(Error::InvalidRange)
    ));
    assert_eq!(encoder.buffers.len(), 1);
    assert_eq!(encoder.buffers[0].resource, original_owner);
}
