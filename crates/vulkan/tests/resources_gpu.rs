//! Hardware checks for Vulkan resource creation and reported format support.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::VulkanInstance;
use std::{
    future::Future,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
};
struct WakeThread(std::thread::Thread);
impl Wake for WakeThread {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}
fn block_on<F: Future>(f: F) -> F::Output {
    let waker = Waker::from(Arc::new(WakeThread(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut f = std::pin::pin!(f);
    loop {
        match f.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}
#[test]
fn native_resource_variants() {
    let device = block_on(VulkanInstance::new().unwrap().open_default()).unwrap();
    for (dimension, extent, layers, view) in [
        (
            TextureDimension::D1,
            [16, 1, 1],
            1,
            TextureViewDimension::D1,
        ),
        (
            TextureDimension::D2,
            [16, 16, 1],
            6,
            TextureViewDimension::Cube,
        ),
        (
            TextureDimension::D3,
            [16, 8, 4],
            1,
            TextureViewDimension::D3,
        ),
    ] {
        let desc = TextureDesc {
            label: None,
            dimension,
            extent,
            array_layers: layers,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING,
            view_formats: vec![TextureFormat::Rgba8UnormSrgb],
        };
        assert!(matches!(
            device.texture_support(&desc),
            Support::Supported(_)
        ));
        let texture = device.create_texture(&desc).unwrap();
        let view_desc = TextureViewDesc {
            format: TextureFormat::Rgba8UnormSrgb,
            dimension: view,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..layers,
        };
        device.texture_view_support(&texture, &view_desc).unwrap();
        device.create_view(&texture, &view_desc).unwrap();
        for invalid in [
            TextureViewDesc {
                layers: 0..(layers + 1),
                ..view_desc.clone()
            },
            TextureViewDesc {
                aspects: TextureAspects::DEPTH,
                ..view_desc.clone()
            },
            TextureViewDesc {
                format: TextureFormat::Rgba8Uint,
                ..view_desc.clone()
            },
        ] {
            let err = device.texture_view_support(&texture, &invalid).unwrap_err();
            assert!(matches!(device.create_view(&texture, &invalid), Err(actual) if actual == err));
        }
    }
    let large_uniform = BufferDesc {
        label: None,
        size: 1024 * 1024,
        usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    assert!(matches!(
        device.buffer_support(&large_uniform),
        Support::Supported(_)
    ));
    device.create_buffer(&large_uniform).unwrap();
    let srgb_storage = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [16, 16, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8UnormSrgb,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::TEXTURE_BINDING | TextureUsage::STORAGE_BINDING,
        view_formats: vec![TextureFormat::Rgba8Unorm],
    };
    let copy_only = device
        .create_texture(&TextureDesc {
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
            view_formats: vec![],
            ..srgb_storage.clone()
        })
        .unwrap();
    let color_view = TextureViewDesc {
        format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    };
    let err = device
        .texture_view_support(&copy_only, &color_view)
        .unwrap_err();
    assert!(matches!(device.create_view(&copy_only, &color_view), Err(actual) if actual == err));
    if matches!(device.texture_support(&srgb_storage), Support::Supported(_)) {
        let texture = device.create_texture(&srgb_storage).unwrap();
        device.texture_view_support(&texture, &color_view).unwrap();
        device.create_view(&texture, &color_view).unwrap();
        let srgb_view = TextureViewDesc {
            format: TextureFormat::Rgba8UnormSrgb,
            dimension: TextureViewDimension::D2,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        };
        let inherited = device.texture_view_support(&texture, &srgb_view);
        let realized = device.create_view(&texture, &srgb_view).map(|_| ());
        assert_eq!(inherited, realized);
        eprintln!("ordinary sRGB view with inherited storage usage: {inherited:?}");
        device
            .texture_view_usage_support(&texture, &srgb_view, TextureUsage::TEXTURE_BINDING)
            .unwrap();
        let view = device
            .create_texture_view_with_usage(&texture, &srgb_view, TextureUsage::TEXTURE_BINDING)
            .unwrap();
        assert_eq!(view.usage(), Some(TextureUsage::TEXTURE_BINDING));
        let combined_usage = TextureUsage::TEXTURE_BINDING | TextureUsage::STORAGE_BINDING;
        let linear_view = TextureViewDesc {
            format: TextureFormat::Rgba8Unorm,
            ..srgb_view.clone()
        };
        device
            .texture_view_usage_support(&texture, &linear_view, combined_usage)
            .unwrap();
        assert_eq!(
            device
                .create_texture_view_with_usage(&texture, &linear_view, combined_usage)
                .unwrap()
                .usage(),
            Some(combined_usage)
        );
        assert_eq!(
            device.texture_view_usage_support(
                &texture,
                &srgb_view,
                TextureUsage::RENDER_ATTACHMENT
            ),
            Err(Error::InvalidState)
        );
        eprintln!(
            "mutable sRGB image with separate sampled sRGB and linear storage views supported"
        );
    }
    let sampler = SamplerDesc {
        label: None,
        address: [AddressMode::ClampToZero; 3],
        mag_filter: FilterMode::Nearest,
        min_filter: FilterMode::Nearest,
        mip_filter: FilterMode::Nearest,
        lod: 0.0..1.0,
        anisotropy: 1,
        compare: Some(CompareFunction::LessEqual),
        border: None,
    };
    device.create_sampler(&sampler).unwrap();
    for format in [
        TextureFormat::R8Unorm,
        TextureFormat::Rgba16Float,
        TextureFormat::R32Uint,
        TextureFormat::Depth16Unorm,
        TextureFormat::Depth24Plus,
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Etc2Rgb8Unorm,
        TextureFormat::Astc {
            block: [4, 4],
            srgb: false,
            hdr: false,
        },
    ] {
        let desc = TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [16, 16, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        };
        if matches!(device.texture_support(&desc), Support::Supported(_)) {
            device.create_texture(&desc).unwrap();
        }
    }
}

#[test]
fn device_capacity_requests_use_native_basic_limits() {
    let instance = VulkanInstance::new().unwrap().instance().unwrap();
    let adapter = instance.enumerate().unwrap()[0].id;
    let request = || DeviceRequest {
        adapter,
        required_features: vec![],
    };
    let device = block_on(instance.open(request())).unwrap();
    let limits = device.capabilities().limits;
    let exact = [
        DeviceCapacity::TextureDimension1d(limits.max_texture_dimension_1d),
        DeviceCapacity::TextureDimension3d(limits.max_texture_dimension_3d),
        DeviceCapacity::VertexBufferArrayStride(limits.max_vertex_buffer_array_stride),
        DeviceCapacity::ComputeInvocationsPerWorkgroup(
            limits.max_compute_invocations_per_workgroup,
        ),
        DeviceCapacity::ComputeWorkgroupStorageSize(limits.max_compute_workgroup_storage_size),
        DeviceCapacity::UniformBufferBindingSize(limits.max_uniform_buffer_binding_size),
    ];
    assert!(limits.max_texture_dimension_1d >= 4096);
    assert!(limits.max_texture_dimension_3d >= 256);
    assert!(limits.max_vertex_buffer_array_stride >= 2048);
    assert!(limits.max_compute_invocations_per_workgroup >= 128);
    assert!(limits.max_compute_workgroup_storage_size >= 16384);
    assert!(limits.max_uniform_buffer_binding_size >= 16384);
    block_on(instance.open_with_capacities(request(), &exact)).unwrap();

    let over_limit = [
        limits
            .max_texture_dimension_1d
            .checked_add(1)
            .map(DeviceCapacity::TextureDimension1d),
        limits
            .max_texture_dimension_3d
            .checked_add(1)
            .map(DeviceCapacity::TextureDimension3d),
        limits
            .max_vertex_buffer_array_stride
            .checked_add(1)
            .map(DeviceCapacity::VertexBufferArrayStride),
        limits
            .max_compute_invocations_per_workgroup
            .checked_add(1)
            .map(DeviceCapacity::ComputeInvocationsPerWorkgroup),
        limits
            .max_compute_workgroup_storage_size
            .checked_add(1)
            .map(DeviceCapacity::ComputeWorkgroupStorageSize),
        limits
            .max_uniform_buffer_binding_size
            .checked_add(1)
            .map(DeviceCapacity::UniformBufferBindingSize),
    ];
    for requirement in over_limit.into_iter().flatten() {
        assert!(
            matches!(
                block_on(instance.open_with_capacities(request(), &[requirement])),
                Err(Error::Unsupported("requested device capacity"))
            ),
            "{requirement:?}"
        );
    }
    eprintln!("Vulkan device accepted exact capacity requirements {exact:?}");
}

#[test]
fn dynamic_descriptor_limits_are_reported_and_applied_across_groups() {
    let instance = VulkanInstance::new().unwrap().instance().unwrap();
    let adapter = instance.enumerate().unwrap()[0].id;
    let request = || DeviceRequest {
        adapter,
        required_features: vec![],
    };
    let device = block_on(instance.open(request())).unwrap();
    let limits = device.capabilities().limits;
    for (binding, max, capacity) in [
        (
            BindingType::UniformBuffer {
                dynamic_offset: true,
                min_size: 16,
            },
            limits.max_dynamic_uniform_buffers_per_pipeline_layout,
            DeviceCapacity::DynamicUniformBuffersPerPipelineLayout as fn(u32) -> DeviceCapacity,
        ),
        (
            BindingType::StorageBuffer {
                dynamic_offset: true,
                min_size: 16,
                access: StorageAccess::Read,
            },
            limits.max_dynamic_storage_buffers_per_pipeline_layout,
            DeviceCapacity::DynamicStorageBuffersPerPipelineLayout,
        ),
    ] {
        assert!(max != 0);
        block_on(instance.open_with_capacities(request(), &[capacity(max)])).unwrap();
        if let Some(over) = max.checked_add(1) {
            assert!(matches!(
                block_on(instance.open_with_capacities(request(), &[capacity(over)])),
                Err(Error::Unsupported("requested device capacity"))
            ));
        }
        eprintln!("Vulkan dynamic descriptor capacity: {:?}", capacity(max));

        let make_group = |count| {
            device
                .create_bind_group_layout(&BindGroupLayoutDesc {
                    label: None,
                    entries: (0..count)
                        .map(|index| BindGroupLayoutEntry {
                            binding: index,
                            visibility: vec![ShaderStage::Compute],
                            ty: binding.clone(),
                            count: BindingCount::One,
                            partially_bound: false,
                            nonuniform_indexing: false,
                        })
                        .collect(),
                })
                .unwrap()
        };
        // Extremely large layouts are covered by the capacity query above.
        // Materialize the boundary for devices with a bounded descriptor budget.
        if max > 64 || max > limits.max_bindings_per_group {
            eprintln!("Vulkan dynamic layout boundary not materialized for capacity {max}");
            continue;
        }
        let full = make_group(max);
        let extra = make_group(1);
        let valid_layout = PipelineLayoutDesc {
            label: None,
            groups: &[&full],
            push_constants: &[],
        };
        device.pipeline_layout_support(&valid_layout).unwrap();
        device.create_pipeline_layout(&valid_layout).unwrap();
        let oversized_layout = PipelineLayoutDesc {
            groups: &[&full, &extra],
            ..valid_layout
        };
        assert_eq!(
            device.pipeline_layout_support(&oversized_layout),
            Err(Error::InvalidRange)
        );
        assert!(matches!(
            device.create_pipeline_layout(&oversized_layout),
            Err(Error::InvalidRange)
        ));
        eprintln!(
            "Vulkan dynamic layout accepted {max} descriptors and rejected {}",
            max + 1
        );
        if device.capabilities().binding_arrays {
            let array = device
                .create_bind_group_layout(&BindGroupLayoutDesc {
                    label: None,
                    entries: vec![BindGroupLayoutEntry {
                        binding: 0,
                        visibility: vec![ShaderStage::Compute],
                        ty: binding,
                        count: BindingCount::Fixed(max),
                        partially_bound: false,
                        nonuniform_indexing: false,
                    }],
                })
                .unwrap();
            device
                .create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[&array],
                    push_constants: &[],
                })
                .unwrap();
            assert!(matches!(
                device.create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[&array, &extra],
                    push_constants: &[],
                }),
                Err(Error::InvalidRange)
            ));
            eprintln!("Vulkan dynamic array of {max} consumes the full descriptor budget");
        }
    }
}

#[test]
fn acceleration_capacity_requests_use_native_build_limits() {
    let instance = VulkanInstance::new().unwrap().instance().unwrap();
    let adapter = instance.enumerate().unwrap()[0].id;
    let request = || DeviceRequest {
        adapter,
        required_features: vec![],
    };
    let device = block_on(instance.open(request())).unwrap();
    let limits = device.capabilities().limits;
    let counts = [
        limits.max_blas_primitive_count,
        limits.max_blas_geometry_count,
        limits.max_tlas_instance_count,
    ];
    if !device.capabilities().acceleration_structure {
        assert_eq!(counts, [0; 3]);
        eprintln!("Vulkan acceleration support unavailable; confirmed zero build limits");
        return;
    }
    assert!(counts.iter().all(|count| *count != 0));
    let capacity: [fn(u32) -> DeviceCapacity; 3] = [
        DeviceCapacity::BlasPrimitiveCount,
        DeviceCapacity::BlasGeometryCount,
        DeviceCapacity::TlasInstanceCount,
    ];
    let exact = std::array::from_fn::<_, 3, _>(|index| capacity[index](counts[index]));
    block_on(instance.open_with_capacities(request(), &exact)).unwrap();
    for (count, capacity) in counts.into_iter().zip(capacity) {
        if let Some(over) = count.checked_add(1) {
            let above = capacity(over);
            assert!(matches!(
                block_on(instance.open_with_capacities(request(), &[above])),
                Err(Error::Unsupported("requested device capacity"))
            ));
            eprintln!("Vulkan rejected acceleration requirement {above:?}");
        }
    }
    eprintln!("Vulkan accepted acceleration requirements {exact:?}");
}

#[test]
fn memory_observation_tracks_default_pool_buffer_lifetime() {
    let device = block_on(VulkanInstance::new().unwrap().open_default()).unwrap();
    let observation = device
        .memory_observation()
        .expect("Vulkan exposes memory observation");
    let before = observation.snapshot().unwrap();
    let before_pool = before.allocator.expect("Vulkan default resource pool");
    assert_eq!(
        before_pool.source,
        AllocatorMemorySource::VulkanDefaultResourcePool
    );
    assert_eq!(
        before_pool.reserved_bytes,
        before_pool.live_range_bytes + before_pool.free_bytes
    );
    assert!(!before.native_reports.is_empty());
    for report in &before.native_reports {
        assert_eq!(report.source, MemoryReportSource::VulkanProcessHeapEstimate);
        let MemoryReportScope::VulkanHeap {
            heap_index,
            heap_size_bytes,
            ..
        } = report.scope
        else {
            panic!("Vulkan report must name a physical heap");
        };
        assert!(heap_size_bytes > 0, "heap {heap_index} has a nonzero size");
        // `None` represents an unavailable extension result. If available,
        // usage and budget stay driver estimates and are deliberately not
        // ordered against each other here.
        if report.usage_bytes.is_none() {
            assert!(report.budget_bytes.is_none());
        }
    }

    let buffer = device
        .create_buffer(&BufferDesc {
            label: Some("Vulkan memory observation buffer".into()),
            size: 4096,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let during_pool = observation.snapshot().unwrap().allocator.unwrap();
    assert!(during_pool.live_range_bytes > before_pool.live_range_bytes);
    assert!(during_pool.live_allocation_count > before_pool.live_allocation_count);
    assert_eq!(
        during_pool.reserved_bytes,
        during_pool.live_range_bytes + during_pool.free_bytes
    );

    drop(buffer);
    let after_pool = observation.snapshot().unwrap().allocator.unwrap();
    assert_eq!(after_pool.live_range_bytes, before_pool.live_range_bytes);
    assert_eq!(
        after_pool.live_allocation_count,
        before_pool.live_allocation_count
    );
    assert!(after_pool.free_bytes >= before_pool.free_bytes);
    assert!(after_pool.peak_live_range_bytes >= during_pool.live_range_bytes);
}
