//! Compare support and native creation with the same descriptors before and after device loss.

use super::*;

pub(super) struct Pipelines {
    raster: RasterPipelineDesc<Dx12>,
    compute: ComputePipelineDesc<Dx12>,
    mesh: Option<MeshPipelineDesc<Dx12>>,
    ray: Option<RayPipelineDesc<Dx12>>,
}

fn stage(
    device: &Device<Dx12>,
    format: ShaderFormat,
    bytes: &'static [u8],
    stage: ShaderStage,
    workgroup_size: Option<[u32; 3]>,
) -> PipelineStage<Dx12> {
    let module = block(device.shader(ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage,
            workgroup_size,
        }],
        required_features: vec![],
    }))
    .unwrap();
    PipelineStage {
        module,
        entry: "main".into(),
        constants: vec![],
    }
}

impl Pipelines {
    pub(super) fn prepare(device: &Device<Dx12>) -> Self {
        let layout = device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[],
                push_constants: &[],
            })
            .unwrap();
        let color_targets = vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        })];
        let primitive = PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        };
        let multisample = MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        };
        let raster = RasterPipelineDesc {
            label: None,
            layout: layout.clone(),
            vertex: stage(
                device,
                ShaderFormat::Dxil,
                include_bytes!("../assets/multi_count/vert.dxil"),
                ShaderStage::Vertex,
                None,
            ),
            fragment: Some(stage(
                device,
                ShaderFormat::Dxil,
                include_bytes!("../assets/multi_count/pixel.dxil"),
                ShaderStage::Fragment,
                None,
            )),
            vertex_buffers: vec![],
            color_targets,
            primitive,
            depth_stencil: None,
            multisample,
            multiview: None,
            cache: None,
        };
        let compute = ComputePipelineDesc {
            label: None,
            layout: layout.clone(),
            compute: stage(
                device,
                ShaderFormat::Wgsl,
                b"@compute @workgroup_size(1) fn main() {}",
                ShaderStage::Compute,
                Some([1, 1, 1]),
            ),
            required_subgroup_size: None,
            cache: None,
        };
        let mesh = device.mesh().map(|domain| {
            let desc = MeshPipelineDesc {
                layout: layout.clone(),
                task: None,
                mesh: stage(
                    device,
                    ShaderFormat::Dxil,
                    include_bytes!("../assets/mesh_limits/mesh_128.dxil"),
                    ShaderStage::Mesh,
                    Some([128, 1, 1]),
                ),
                fragment: None,
                primitive,
                targets: vec![],
                depth_stencil: None,
                multisample,
                cache: None,
            };
            domain.pipeline_support(&desc).unwrap();
            block(domain.create_pipeline(desc.clone())).unwrap();
            desc
        });
        let ray = device.ray().map(|domain| {
            let desc = RayPipelineDesc {
                layout,
                shaders: vec![stage(
                    device,
                    ShaderFormat::Hlsl(63),
                    br#"[shader("raygeneration")] void main() {}"#,
                    ShaderStage::RayGeneration,
                    None,
                )],
                groups: vec![RayGroup {
                    general: Some(0),
                    closest_hit: None,
                    any_hit: None,
                    intersection: None,
                    local_constants: None,
                }],
                max_recursion: 0,
                payload_bytes: 0,
                hit_attribute_bytes: 0,
                cache: None,
            };
            domain.pipeline_support(&desc).unwrap();
            block(domain.create_pipeline(desc.clone())).unwrap();
            desc
        });

        device
            .pipeline_attachment_support(&raster.color_targets, None, multisample)
            .unwrap();
        device
            .vertex_format_support(VertexFormat::Float32(2))
            .unwrap();
        device.raster_pipeline_support(&raster).unwrap();
        block(device.raster_pipeline(raster.clone())).unwrap();
        let domain = device.compute().unwrap();
        domain.pipeline_support(&compute).unwrap();
        block(domain.create_pipeline(compute.clone())).unwrap();

        eprintln!(
            "Device removal pipeline controls passed (mesh: {}, ray: {})",
            mesh.is_some(),
            ray.is_some()
        );
        Self {
            raster,
            compute,
            mesh,
            ray,
        }
    }

    pub(super) fn assert_removed(self, device: &Device<Dx12>) {
        assert_lost(
            device.pipeline_attachment_support(
                &self.raster.color_targets,
                None,
                self.raster.multisample,
            ),
            "attachment support",
        );
        assert_lost(
            device.vertex_format_support(VertexFormat::Float32(2)),
            "vertex format support",
        );
        assert_lost(
            device.raster_pipeline_support(&self.raster),
            "raster pipeline support",
        );
        assert_lost(
            block(device.raster_pipeline(self.raster)),
            "raster pipeline creation",
        );
        let compute = device.compute().unwrap();
        assert_lost(
            compute.pipeline_support(&self.compute),
            "compute pipeline support",
        );
        assert_lost(
            block(compute.create_pipeline(self.compute)),
            "compute pipeline creation",
        );
        if let Some(desc) = self.mesh {
            let domain = device.mesh().unwrap();
            assert_lost(domain.pipeline_support(&desc), "mesh pipeline support");
            assert_lost(
                block(domain.create_pipeline(desc)),
                "mesh pipeline creation",
            );
        }
        if let Some(desc) = self.ray {
            let domain = device.ray().unwrap();
            assert_lost(domain.pipeline_support(&desc), "ray pipeline support");
            assert_lost(block(domain.create_pipeline(desc)), "ray pipeline creation");
        }
    }
}
