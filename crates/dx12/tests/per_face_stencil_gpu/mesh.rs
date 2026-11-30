//! Mesh PSO for the same front and back regions used by the raster fixture.

use super::*;

pub(super) fn pipeline(
    device: &Device<Dx12>,
    mesh: MeshDomain<'_, Dx12>,
    raster: RasterPipelineDesc<Dx12>,
    masks: StencilMasks,
) -> MeshPipeline<Dx12> {
    let stage = |bytes: &'static [u8], stage| PipelineStage {
        module: block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap(),
        entry: "main".into(),
        constants: vec![],
    };
    block(mesh.create_pipeline_with_stencil_masks(
        MeshPipelineDesc {
            layout: raster.layout,
            task: None,
            mesh: stage(
                include_bytes!("../assets/mesh/per_face_stencil.dxil"),
                ShaderStage::Mesh,
            ),
            fragment: Some(stage(
                include_bytes!("../assets/mesh/pixel.dxil"),
                ShaderStage::Fragment,
            )),
            primitive: raster.primitive,
            targets: raster.color_targets,
            depth_stencil: raster.depth_stencil,
            multisample: raster.multisample,
            cache: raster.cache,
        },
        masks,
    ))
    .unwrap()
}
