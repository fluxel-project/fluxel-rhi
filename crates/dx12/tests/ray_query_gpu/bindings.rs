//! Binding and shader construction shared by the ray-query GPU acceptance routes.

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12;
use std::sync::Arc;

// Both shaders use the invocation id as a divergent selector.  The TLAS
// instances expose different custom-data values, so the readback proves that
// the selected array element, rather than merely any hit-capable descriptor,
// reached the inline query.
const WGSL_FIXED_ARRAY_QUERY: &[u8] = br#"
@group(0) @binding(0) var scenes: binding_array<acceleration_structure, 2>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(2, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var query: ray_query;
    rayQueryInitialize(&query, scenes[id.x], RayDesc(1u, 255u, 0.0, 10.0, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0)));
    while (rayQueryProceed(&query)) {}
    let hit = rayQueryGetCommittedIntersection(&query);
    let color = select(vec4<f32>(0.0, 1.0, 0.0, 1.0), select(vec4<f32>(1.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 0.0, 1.0, 1.0), hit.instance_custom_data == 1u), hit.kind == 1u);
    textureStore(output_tex, vec2<i32>(id.xy), color);
}
"#;

// Runtime arrays must be the final Core layout entry, so output is binding 0.
const WGSL_RUNTIME_ARRAY_QUERY: &[u8] = br#"
@group(0) @binding(0) var output_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var scenes: binding_array<acceleration_structure>;
@compute @workgroup_size(2, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var query: ray_query;
    rayQueryInitialize(&query, scenes[id.x], RayDesc(1u, 255u, 0.0, 10.0, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0)));
    while (rayQueryProceed(&query)) {}
    let hit = rayQueryGetCommittedIntersection(&query);
    let color = select(vec4<f32>(0.0, 1.0, 0.0, 1.0), select(vec4<f32>(1.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 0.0, 1.0, 1.0), hit.instance_custom_data == 1u), hit.kind == 1u);
    textureStore(output_tex, vec2<i32>(id.xy), color);
}
"#;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QueryRoute {
    Scalar,
    FixedArray,
    RuntimeArray,
    PartiallyBoundArray,
    HlslFixedArray,
    HlslRuntimeArray,
    WgslFixedArray,
    WgslRuntimeArray,
}

impl QueryRoute {
    pub fn array(self) -> bool {
        !matches!(self, Self::Scalar)
    }
    pub fn runtime_array(self) -> bool {
        matches!(
            self,
            Self::RuntimeArray | Self::HlslRuntimeArray | Self::WgslRuntimeArray
        )
    }
    pub fn wgsl(self) -> bool {
        matches!(self, Self::WgslFixedArray | Self::WgslRuntimeArray)
    }
    pub fn hlsl(self) -> bool {
        matches!(self, Self::HlslFixedArray | Self::HlslRuntimeArray)
    }
    fn requires_native_register_mapping(self) -> bool {
        matches!(self, Self::RuntimeArray | Self::HlslRuntimeArray)
    }
}

pub struct Bindings {
    pub group: BindGroup<Dx12>,
    pub pipeline: ComputePipeline<Dx12>,
    _layout: BindGroupLayout<Dx12>,
    _pipeline_layout: PipelineLayout<Dx12>,
    _shader: Shader<Dx12>,
}

pub async fn create(
    device: &Device<Dx12>,
    route: QueryRoute,
    tlas: &AccelerationStructure<Dx12>,
    tlas2: &AccelerationStructure<Dx12>,
    view: &TextureView<Dx12>,
) -> Result<Bindings> {
    let acceleration =
        |binding, count, partially_bound, nonuniform_indexing| BindGroupLayoutEntry {
            binding,
            visibility: vec![ShaderStage::Compute],
            ty: BindingType::AccelerationStructure,
            count,
            partially_bound,
            nonuniform_indexing,
        };
    let output = |binding| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty: BindingType::StorageTexture {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2,
            access: StorageAccess::Write,
        },
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let layout = device.create_bind_group_layout(&BindGroupLayoutDesc {
        label: None,
        entries: match route {
            QueryRoute::Scalar => vec![acceleration(0, BindingCount::One, false, false), output(1)],
            QueryRoute::FixedArray | QueryRoute::HlslFixedArray | QueryRoute::WgslFixedArray => {
                vec![
                    acceleration(0, BindingCount::Fixed(2), false, true),
                    output(1),
                ]
            }
            QueryRoute::PartiallyBoundArray => vec![
                acceleration(0, BindingCount::Fixed(2), true, true),
                output(1),
            ],
            QueryRoute::RuntimeArray
            | QueryRoute::HlslRuntimeArray
            | QueryRoute::WgslRuntimeArray => vec![
                output(0),
                acceleration(1, BindingCount::RuntimeSized { max_count: 2 }, false, true),
            ],
        },
    })?;
    let entries = match route {
        QueryRoute::Scalar => vec![
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::Acceleration(tlas),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(view),
            },
        ],
        QueryRoute::FixedArray | QueryRoute::HlslFixedArray | QueryRoute::WgslFixedArray => vec![
            BindGroupEntry {
                binding: 0,
                resource: populated(tlas, tlas2),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(view),
            },
        ],
        QueryRoute::RuntimeArray | QueryRoute::HlslRuntimeArray | QueryRoute::WgslRuntimeArray => {
            vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: populated(tlas, tlas2),
                },
            ]
        }
        QueryRoute::PartiallyBoundArray => vec![
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::Array(vec![
                    Some(BindingResource::Acceleration(tlas)),
                    None,
                ]),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(view),
            },
        ],
    };
    let group = device.create_bind_group(&BindGroupDesc {
        label: None,
        layout: &layout,
        entries: &entries,
    })?;
    let layout_desc = PipelineLayoutDesc {
        label: None,
        groups: &[&layout],
        push_constants: &[],
    };
    let pipeline_layout = if route.requires_native_register_mapping() {
        device.create_pipeline_layout_with_native_registers(
            &layout_desc,
            &[
                NativeBindingRegister {
                    group: 0,
                    binding: 0,
                    register: 1,
                },
                NativeBindingRegister {
                    group: 0,
                    binding: 1,
                    register: 0,
                },
            ],
        )?
    } else {
        device.create_pipeline_layout(&layout_desc)?
    };
    let shader = device
        .shader(ShaderDesc {
            label: None,
            format: if route.wgsl() {
                ShaderFormat::Wgsl
            } else if route.hlsl() {
                ShaderFormat::Hlsl(65)
            } else {
                ShaderFormat::Dxil
            },
            bytes: shader_bytes(route),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([2, 1, 1]),
            }],
            required_features: vec![SHADER_FEATURE_RAY_QUERY.into()],
        })
        .await?;
    let pipeline = device
        .compute()
        .unwrap()
        .create_pipeline(ComputePipelineDesc {
            label: None,
            layout: pipeline_layout.clone(),
            compute: PipelineStage {
                module: shader.clone(),
                entry: "main".into(),
                constants: vec![],
            },
            cache: None,
            required_subgroup_size: None,
        })
        .await?;
    Ok(Bindings {
        group,
        pipeline,
        _layout: layout,
        _pipeline_layout: pipeline_layout,
        _shader: shader,
    })
}

fn populated<'a>(
    tlas: &'a AccelerationStructure<Dx12>,
    tlas2: &'a AccelerationStructure<Dx12>,
) -> BindingResource<'a, Dx12> {
    BindingResource::Array(vec![
        Some(BindingResource::Acceleration(tlas)),
        Some(BindingResource::Acceleration(tlas2)),
    ])
}

fn shader_bytes(route: QueryRoute) -> Arc<[u8]> {
    match route {
        QueryRoute::WgslFixedArray => Arc::from(WGSL_FIXED_ARRAY_QUERY),
        QueryRoute::WgslRuntimeArray => Arc::from(WGSL_RUNTIME_ARRAY_QUERY),
        QueryRoute::HlslFixedArray => {
            Arc::from(&include_bytes!("../assets/ray_query/array.hlsl")[..])
        }
        QueryRoute::HlslRuntimeArray => Arc::from(
            [
                b"#define RUNTIME_ARRAY\n".as_slice(),
                include_bytes!("../assets/ray_query/array.hlsl").as_slice(),
            ]
            .concat(),
        ),
        QueryRoute::RuntimeArray => {
            Arc::from(&include_bytes!("../assets/ray_query/runtime_array.dxil")[..])
        }
        QueryRoute::Scalar => Arc::from(&include_bytes!("../assets/ray_query/query.dxil")[..]),
        QueryRoute::FixedArray | QueryRoute::PartiallyBoundArray => {
            Arc::from(&include_bytes!("../assets/ray_query/array.dxil")[..])
        }
    }
}
