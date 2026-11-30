//! Native vertex-provided shading rate for a one-viewport Tier 2 pass.

use fluxel_rhi_core::api::{
    Device, PipelineStage, RasterPass, ShaderDesc, ShaderEntryPoint, ShaderFormat, ShaderStage,
    ShadingRate, ShadingRateCombiner,
};
use fluxel_rhi_dx12::Dx12;
use std::sync::Arc;

use super::support::block;

const SOURCE: &[u8] = br#"
struct VertexOut {
    float4 position : SV_Position;
    nointerpolation uint rate : SV_ShadingRate;
};

VertexOut vs_main(uint index : SV_VertexID) {
    float2 positions[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    VertexOut result;
    result.position = float4(positions[index], 0.5, 1.0);
    // D3D12_SHADING_RATE_2X2, with one step of coarsening on each axis.
    result.rate = (1u << 2u) | 1u;
    return result;
}

float ps_main(float4 position : SV_Position) : SV_Target0 {
    return position.x + 16.0 * position.y;
}
"#;

pub(super) fn stages(device: &Device<Dx12>) -> (PipelineStage<Dx12>, PipelineStage<Dx12>) {
    let entries = [
        ("vs_main", ShaderStage::Vertex),
        ("ps_main", ShaderStage::Fragment),
    ];
    let shader = block(
        device.shader(ShaderDesc {
            label: Some("Primitive shading rate".into()),
            format: ShaderFormat::Hlsl(64),
            bytes: Arc::from(SOURCE),
            entries: entries
                .into_iter()
                .map(|(name, stage)| ShaderEntryPoint {
                    name: name.into(),
                    stage,
                    workgroup_size: None,
                })
                .collect(),
            required_features: vec![],
        }),
    )
    .unwrap();
    (
        PipelineStage {
            module: shader.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        PipelineStage {
            module: shader,
            entry: "ps_main".into(),
            constants: vec![],
        },
    )
}

pub(super) fn enable(device: &Device<Dx12>, pass: &mut RasterPass<'_, Dx12>) {
    device
        .shading_rate()
        .unwrap()
        .set_state(
            pass,
            ShadingRate::X1Y1,
            [
                ShadingRateCombiner::Override,
                ShadingRateCombiner::Passthrough,
            ],
            None,
        )
        .unwrap();
}
