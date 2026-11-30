//! Core pipeline-layout inspection and reconstruction contract tests.
//!
//! Pipelines retain the portable layout captured at Core creation. This is
//! inspection data only: callers still choose when and where to bind groups.
use super::*;
use std::{
    future::{Future, Ready, ready},
    pin::pin,
    sync::Arc,
    task::{Context, Poll, Waker},
};

struct LayoutMock;
struct LayoutCompute;
struct LayoutMesh;
struct LayoutRay;
struct LayoutExtras;

impl Backend for LayoutMock {
    type NativeDevice = Arc<()>;
    type NativeBuffer = Arc<()>;
    type NativeTexture = Arc<()>;
    type NativeTextureView = Arc<()>;
    type NativeVideoFrame = ();
    type NativeSampler = Arc<()>;
    type NativeBindGroupLayout = Arc<()>;
    type NativePipelineLayout = Arc<()>;
    type NativeBindGroup = Arc<()>;
    type NativeShader = Arc<()>;
    type NativeRasterPipeline = Arc<()>;
    type NativeComputePipeline = Arc<()>;
    type NativeMeshPipeline = Arc<()>;
    type NativeRayPipeline = Arc<()>;
    type NativePipelineCache = Arc<()>;
    type NativeAcceleration = Arc<()>;
    type NativeSparseAllocation = Arc<()>;
    type NativeQuerySet = Arc<()>;
    type NativeEncoder = ();
    type NativeCompletion = Arc<()>;
    type NativeSurface = Arc<()>;
    type NativeSurfaceImage = ();
    type NativeUncertainty = ();
    type Compute = LayoutCompute;
    type Mesh = LayoutMesh;
    type Ray = LayoutRay;
    type Extras = LayoutExtras;
    type MemoryObservation = Unavailable;
}

impl RasterExtrasOps<LayoutMock> for LayoutExtras {
    const AVAILABLE: bool = true;

    fn draw_indirect(_: &mut (), _: &Arc<()>, _: u64, _: bool) -> Result<()> {
        Err(Error::Unsupported("fixture indirect draw"))
    }

    fn multi_draw(_: &mut (), _: &Arc<()>, _: u64, _: u32, _: u32, _: bool) -> Result<()> {
        Err(Error::Unsupported("fixture multi draw"))
    }

    fn multi_draw_count(
        _: &mut (),
        _: &Arc<()>,
        _: u64,
        _: &Arc<()>,
        _: u64,
        _: u32,
        _: u32,
        _: bool,
    ) -> Result<()> {
        Err(Error::Unsupported("fixture multi draw count"))
    }

    fn set_push_constants(_: &mut (), _: StageMask, _: u32, _: &[u8]) -> Result<()> {
        Ok(())
    }
}

impl ResourceBackend for LayoutMock {
    fn buffer_support(_: &Arc<()>, _: &BufferDesc) -> Support<BufferSupport> {
        Support::Unsupported("not needed by pipeline layout inspection")
    }

    fn texture_support(_: &Arc<()>, _: &TextureDesc) -> Support<TextureSupport> {
        Support::Unsupported("not needed by pipeline layout inspection")
    }

    fn create_buffer(_: &Arc<()>, _: &BufferDesc) -> Result<Arc<()>> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }

    fn create_texture(_: &Arc<()>, _: &TextureDesc) -> Result<Arc<()>> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }

    fn create_view(_: &Arc<()>, _: &Arc<()>, _: &TextureViewDesc) -> Result<Arc<()>> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }

    fn create_sampler(_: &Arc<()>, _: &SamplerDesc) -> Result<Arc<()>> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }

    fn create_bind_group_layout(_: &Arc<()>, _: &BindGroupLayoutDesc) -> Result<Arc<()>> {
        Ok(Arc::new(()))
    }

    fn create_bind_group(_: &Arc<()>, _: &BindGroupDesc<'_, Self>) -> Result<Arc<()>> {
        Ok(Arc::new(()))
    }

    fn create_pipeline_layout(_: &Arc<()>, _: &PipelineLayoutDesc<'_, Self>) -> Result<Arc<()>> {
        Ok(Arc::new(()))
    }
}

impl PipelineBackend for LayoutMock {
    type RasterPipelineFuture<'a>
        = Ready<Result<Arc<()>>>
    where
        Self: 'a;

    fn create_raster_pipeline<'a>(
        _: &'a Arc<()>,
        _: &'a RasterPipelineDesc<Self>,
        _: Option<DynamicDepthBias>,
    ) -> Self::RasterPipelineFuture<'a> {
        ready(Ok(Arc::new(())))
    }
}

impl ComputeOps<LayoutMock> for LayoutCompute {
    const AVAILABLE: bool = true;
    type PipelineFuture<'a>
        = Ready<Result<Arc<()>>>
    where
        LayoutMock: 'a;

    fn create_pipeline<'a>(
        _: &'a Arc<()>,
        _: &'a ComputePipelineDesc<LayoutMock>,
    ) -> Self::PipelineFuture<'a> {
        ready(Ok(Arc::new(())))
    }

    fn begin(_: &mut ()) -> Result<()> {
        Ok(())
    }
    fn set_pipeline(_: &mut (), _: &Arc<()>) -> Result<()> {
        Ok(())
    }
    fn set_bind_group(_: &mut (), _: u32, _: &Arc<()>, _: &[u32]) -> Result<()> {
        Ok(())
    }
    fn dispatch(_: &mut (), _: [u32; 3]) -> Result<()> {
        Ok(())
    }
    fn dispatch_indirect(_: &mut (), _: &Arc<()>, _: u64) -> Result<()> {
        Ok(())
    }
    fn end(_: &mut ()) -> Result<()> {
        Ok(())
    }
    fn abort(_: &mut ()) {}
}

impl MeshOps<LayoutMock> for LayoutMesh {
    const AVAILABLE: bool = true;
    type PipelineFuture<'a>
        = Ready<Result<Arc<()>>>
    where
        LayoutMock: 'a;

    fn create_pipeline<'a>(
        _: &'a Arc<()>,
        _: &'a MeshPipelineDesc<LayoutMock>,
    ) -> Self::PipelineFuture<'a> {
        ready(Ok(Arc::new(())))
    }

    fn bind_pipeline(_: &mut (), _: &Arc<()>) -> Result<()> {
        Ok(())
    }
    fn dispatch(_: &mut (), _: [u32; 3]) -> Result<()> {
        Ok(())
    }
    fn dispatch_indirect(_: &mut (), _: &Arc<()>, _: u64) -> Result<()> {
        Ok(())
    }
    fn dispatch_indirect_multi(_: &mut (), _: &Arc<()>, _: u64, _: u32) -> Result<()> {
        Ok(())
    }
    fn dispatch_indirect_count(
        _: &mut (),
        _: &Arc<()>,
        _: u64,
        _: &Arc<()>,
        _: u64,
        _: u32,
    ) -> Result<()> {
        Ok(())
    }
}

impl RayOps<LayoutMock> for LayoutRay {
    const AVAILABLE: bool = true;
    type NativeIndexSnapshot = ();
    type NativePackedTlas = ();
    type PipelineFuture<'a>
        = Ready<Result<Arc<()>>>
    where
        LayoutMock: 'a;

    fn create_pipeline<'a>(
        _: &'a Arc<()>,
        _: &'a RayPipelineDesc<LayoutMock>,
    ) -> Self::PipelineFuture<'a> {
        ready(Ok(Arc::new(())))
    }

    fn set_pipeline(_: &mut (), _: &Arc<()>) -> Result<()> {
        Ok(())
    }
    fn set_bind_group(_: &mut (), _: u32, _: &Arc<()>, _: &[u32]) -> Result<()> {
        Ok(())
    }
    fn shader_table_properties(_: &Arc<()>) -> Result<ShaderTableProperties> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }
    fn shader_group_identifier(_: &Arc<()>, _: &Arc<()>, _: u32) -> Result<Vec<u8>> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }
    fn acceleration_sizes(
        _: &Arc<()>,
        _: &AccelerationDesc<LayoutMock>,
    ) -> Result<AccelerationSizes> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }
    fn create_acceleration(_: &Arc<()>, _: &AccelerationDesc<LayoutMock>) -> Result<Arc<()>> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }
    fn build_acceleration(
        _: &mut (),
        _: &Arc<()>,
        _: &Arc<()>,
        _: &AccelerationDesc<LayoutMock>,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }
    fn trace(_: &mut (), _: &Arc<()>, _: &ShaderTable<LayoutMock>, _: [u32; 3]) -> Result<()> {
        Err(Error::Unsupported(
            "not needed by pipeline layout inspection",
        ))
    }
}

fn device() -> Device<LayoutMock> {
    let id = DeviceId::allocate().unwrap();
    let caps = DeviceCapabilities {
        compute: true,
        mesh: true,
        ray: true,
        push_constants: true,
        limits: DeviceLimits {
            max_bind_groups: 2,
            max_bindings_per_group: 4,
            max_color_attachments: 1,
            max_push_constant_bytes: 16,
            ..Default::default()
        },
        ..Default::default()
    };
    // SAFETY: the fixture supplies a native handle with this device identity.
    unsafe { Device::from_native(id, Arc::new(()), caps) }
}

fn layout(device: &Device<LayoutMock>) -> PipelineLayout<LayoutMock> {
    let group = |binding| BindGroupLayoutDesc {
        label: None,
        entries: vec![BindGroupLayoutEntry {
            binding,
            visibility: vec![],
            ty: BindingType::Sampler {
                filtering: false,
                comparison: false,
            },
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        }],
    };
    let first = device.create_bind_group_layout(&group(0)).unwrap();
    let second = device.create_bind_group_layout(&group(3)).unwrap();
    device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&first, &second],
            push_constants: &[PushConstantRange {
                stages: vec![ShaderStage::Vertex, ShaderStage::Compute],
                range: 4..12,
            }],
        })
        .unwrap()
}

fn stage(device: &Device<LayoutMock>) -> PipelineStage<LayoutMock> {
    // SAFETY: the fixture native shader belongs to this mock device.
    let module = unsafe { Shader::from_native(device.id(), Arc::new(())) };
    PipelineStage {
        module,
        entry: "main".into(),
        constants: vec![],
    }
}

fn primitive() -> PrimitiveState {
    PrimitiveState {
        topology: PrimitiveTopology::TriangleList,
        strip_index_format: None,
        front_face: FrontFace::Ccw,
        cull_mode: CullMode::None,
        polygon_mode: PolygonMode::Fill,
        unclipped_depth: false,
        conservative: false,
    }
}

fn multisample() -> MultisampleState {
    MultisampleState {
        count: 1,
        mask: !0,
        alpha_to_coverage_enabled: false,
    }
}

fn resolve<T>(future: impl Future<Output = Result<T>>) -> T {
    let mut future = pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match future.as_mut().poll(&mut context) {
        Poll::Ready(Ok(value)) => value,
        Poll::Ready(Err(error)) => panic!("fixture pipeline creation failed: {error:?}"),
        Poll::Pending => panic!("fixture pipeline creation must be ready"),
    }
}

fn reconstruct_bind_groups(device: &Device<LayoutMock>, layout: &PipelineLayout<LayoutMock>) {
    for index in 0..2 {
        let layout = layout.bind_group_layout(index).unwrap();
        // SAFETY: the fixture sampler belongs to this mock device.
        let sampler = unsafe { Sampler::from_native(device.id(), Arc::new(())) };
        let binding = layout.entries()[0].binding;
        device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout,
                entries: &[BindGroupEntry {
                    binding,
                    resource: BindingResource::Sampler(&sampler),
                }],
            })
            .unwrap();
    }
}

#[test]
fn created_pipeline_clones_retain_layout_metadata_and_reconstruct_bind_groups() {
    let device = device();

    let raster = resolve(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout: layout(&device),
        vertex: stage(&device),
        fragment: None,
        vertex_buffers: vec![],
        color_targets: vec![],
        primitive: primitive(),
        depth_stencil: None,
        multisample: multisample(),
        multiview: None,
        cache: None,
    }));
    let compute = resolve(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: layout(&device),
                compute: stage(&device),
                required_subgroup_size: None,
                cache: None,
            }),
    );
    let mesh = resolve(device.mesh().unwrap().create_pipeline(MeshPipelineDesc {
        layout: layout(&device),
        task: None,
        mesh: stage(&device),
        fragment: None,
        primitive: primitive(),
        targets: vec![],
        depth_stencil: None,
        multisample: multisample(),
        cache: None,
    }));
    let ray = resolve(device.ray().unwrap().create_pipeline(RayPipelineDesc {
        layout: layout(&device),
        shaders: vec![],
        groups: vec![],
        max_recursion: 0,
        payload_bytes: 0,
        hit_attribute_bytes: 0,
        cache: None,
    }));

    let raster_clone = raster.clone();
    let compute_clone = compute.clone();
    let mesh_clone = mesh.clone();
    let ray_clone = ray.clone();
    drop((raster, compute, mesh, ray));
    for layout in [
        raster_clone.layout().unwrap(),
        compute_clone.layout().unwrap(),
        mesh_clone.layout().unwrap(),
        ray_clone.layout().unwrap(),
    ] {
        reconstruct_bind_groups(&device, layout);
        let description = layout.description().unwrap();
        let [push] = description.push_constants.as_slice() else {
            panic!("the original immediate range must survive the pipeline clone");
        };
        assert_eq!(push.stages, [ShaderStage::Vertex, ShaderStage::Compute]);
        assert_eq!(push.range, 4..12);
        assert_eq!(layout.bind_group_layout(0).unwrap().entries()[0].binding, 0);
        assert_eq!(layout.bind_group_layout(1).unwrap().entries()[0].binding, 3);
        assert!(layout.bind_group_layout(2).is_none());
    }
}

#[test]
fn unsafe_native_pipeline_imports_do_not_claim_layout_metadata() {
    let id = DeviceId::allocate().unwrap();
    // SAFETY: these imported native handles have no Core creation metadata.
    let raster = unsafe { RasterPipeline::<LayoutMock>::from_native(id, Arc::new(())) };
    let compute = unsafe { ComputePipeline::<LayoutMock>::from_native(id, Arc::new(())) };
    let mesh = unsafe { MeshPipeline::<LayoutMock>::from_native(id, Arc::new(())) };
    let ray = unsafe { RayPipeline::<LayoutMock>::from_native(id, Arc::new(())) };
    let layout = unsafe { PipelineLayout::<LayoutMock>::from_native(id, Arc::new(())) };

    assert!(raster.layout().is_none());
    assert!(compute.layout().is_none());
    assert!(mesh.layout().is_none());
    assert!(ray.layout().is_none());
    assert!(layout.description().is_none());
    assert!(layout.bind_group_layout(0).is_none());
}
