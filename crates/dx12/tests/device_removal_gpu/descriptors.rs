//! Descriptor admission after an isolated native device removal.

use super::*;

macro_rules! assert_device_lost {
    ($result:expr) => {
        assert_lost($result, stringify!($result))
    };
}

pub(super) struct DescriptorState {
    buffer_desc: BufferDesc,
    texture_allocation_desc: TextureDesc,
    placed_buffer_desc: BufferDesc,
    placed_texture_desc: TextureDesc,
    buffer_heap: MemoryHeap<Dx12>,
    texture_heap: MemoryHeap<Dx12>,
    buffer_heap_desc: HeapDesc,
    texture_heap_desc: HeapDesc,
    async_heap_residency_point: Option<CompletionPoint<Dx12>>,
    texture: Texture<Dx12>,
    texture_desc: TextureViewDesc,
    sampled_view: TextureView<Dx12>,
    sampled_mapping: TextureComponentMapping,
    texture_3d: Texture<Dx12>,
    sampler: Sampler<Dx12>,
    sampler_desc: SamplerDesc,
    bind_layout: BindGroupLayout<Dx12>,
    _group: BindGroup<Dx12>,
    sparse: Option<SparseState>,
}

struct SparseState {
    desc: TextureDesc,
    texture: Texture<Dx12>,
    allocation_size: u64,
    _allocation: SparseAllocation<Dx12>,
    _allocation_for: SparseAllocation<Dx12>,
}

pub(super) fn prepare(device: &Device<Dx12>) -> DescriptorState {
    let buffer_desc = BufferDesc {
        label: None,
        size: 256,
        usage: BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    device.create_buffer(&buffer_desc).unwrap();
    let texture_allocation_desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::TEXTURE_BINDING | TextureUsage::RENDER_ATTACHMENT,
        view_formats: vec![],
    };
    let texture = device.create_texture(&texture_allocation_desc).unwrap();
    let memory = device.memory().expect("DX12 placed-memory capability");
    let placed_buffer_desc = BufferDesc {
        label: None,
        size: 256,
        usage: BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    };
    let placed_texture_desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_DST,
        view_formats: vec![],
    };
    let buffer_requirements = memory.buffer_requirements(&placed_buffer_desc).unwrap();
    let texture_requirements = memory.texture_requirements(&placed_texture_desc).unwrap();
    let buffer_heap_desc = HeapDesc {
        size: buffer_requirements.size,
        native_memory_class: buffer_requirements.native_type_bits.trailing_zeros(),
    };
    let texture_heap_desc = HeapDesc {
        size: texture_requirements.size,
        native_memory_class: texture_requirements.native_type_bits.trailing_zeros(),
    };
    memory.heap_support(&buffer_heap_desc).unwrap();
    memory.heap_support(&texture_heap_desc).unwrap();
    let buffer_heap = memory.heap(&buffer_heap_desc).unwrap();
    let texture_heap = memory.heap(&texture_heap_desc).unwrap();
    memory.heap_residency_support(&buffer_heap).unwrap();
    memory.heap_residency_support(&texture_heap).unwrap();
    let async_heap_residency_point = if device.capabilities().async_heap_residency {
        Some(
            memory
                .enqueue_heap_residency(&buffer_heap, ResidencyBudget::AllowOverBudget)
                .unwrap(),
        )
    } else {
        None
    };
    memory
        .place_buffer(&buffer_heap, 0, &placed_buffer_desc)
        .unwrap();
    memory
        .place_texture(&texture_heap, 0, &placed_texture_desc)
        .unwrap();
    let texture_desc = TextureViewDesc {
        format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    };
    device
        .texture_view_support(&texture, &texture_desc)
        .unwrap();
    let _texture_view = device.create_view(&texture, &texture_desc).unwrap();
    device
        .texture_view_usage_support(&texture, &texture_desc, TextureUsage::TEXTURE_BINDING)
        .unwrap();
    let _explicit_view = device
        .create_texture_view_with_usage(&texture, &texture_desc, TextureUsage::TEXTURE_BINDING)
        .unwrap();
    let sampled_mapping = TextureComponentMapping([
        TextureComponent::Blue,
        TextureComponent::Green,
        TextureComponent::Red,
        TextureComponent::Alpha,
    ]);
    device
        .sampled_texture_view_support(&texture, &texture_desc, sampled_mapping)
        .unwrap();
    let sampled_view = device
        .create_sampled_texture_view(&texture, &texture_desc, sampled_mapping)
        .unwrap();
    let texture_3d = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D3,
            extent: [4, 4, 2],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    device
        .texture_3d_attachment_slice_support(&texture_3d, TextureFormat::Rgba8Unorm, 0, 1)
        .unwrap();
    let _slice = device
        .create_texture_3d_attachment_slice(&texture_3d, TextureFormat::Rgba8Unorm, 0, 1)
        .unwrap();
    let sampler_desc = SamplerDesc {
        label: None,
        address: [AddressMode::ClampToEdge; 3],
        mag_filter: FilterMode::Nearest,
        min_filter: FilterMode::Nearest,
        mip_filter: FilterMode::Nearest,
        lod: 0.0..1.0,
        anisotropy: 1,
        compare: None,
        border: None,
    };
    device.sampler_support(&sampler_desc).unwrap();
    let sampler = device.create_sampler(&sampler_desc).unwrap();
    let bind_layout_desc = bind_layout_desc();
    device.bind_group_layout_support(&bind_layout_desc).unwrap();
    let bind_layout = device.create_bind_group_layout(&bind_layout_desc).unwrap();
    let entries = bind_entries(&sampled_view, &sampler);
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &bind_layout,
            entries: &entries,
        })
        .unwrap();
    let empty = PipelineLayoutDesc {
        label: None,
        groups: &[],
        push_constants: &[],
    };
    device.pipeline_layout_support(&empty).unwrap();
    let _pipeline_layout = device.create_pipeline_layout(&empty).unwrap();
    let sparse = device.sparse().map(|sparse| {
        let desc = TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [256, 256, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST,
            view_formats: vec![],
        };
        let texture = sparse.texture(&desc).unwrap();
        let allocation_size = 65536;
        let allocation = sparse.allocation(allocation_size).unwrap();
        sparse.make_allocation_resident(&allocation).unwrap();
        // SAFETY: no submitted mappings use this allocation. Release the
        // added reference while leaving the reference acquired at creation.
        unsafe { sparse.evict_allocation(&allocation) }.unwrap();
        let allocation_for = sparse.allocation_for(&texture, allocation_size).unwrap();
        SparseState {
            desc,
            texture,
            allocation_size,
            _allocation: allocation,
            _allocation_for: allocation_for,
        }
    });
    DescriptorState {
        buffer_desc,
        texture_allocation_desc,
        placed_buffer_desc,
        placed_texture_desc,
        buffer_heap,
        texture_heap,
        buffer_heap_desc,
        texture_heap_desc,
        async_heap_residency_point,
        texture,
        texture_desc,
        sampled_view,
        sampled_mapping,
        texture_3d,
        sampler,
        sampler_desc,
        bind_layout,
        _group: group,
        sparse,
    }
}

impl DescriptorState {
    pub(super) fn assert_removed(&self, device: &Device<Dx12>, cx: &mut Context<'_>) {
        assert_device_lost!(device.create_buffer(&self.buffer_desc));
        assert_device_lost!(device.create_texture(&self.texture_allocation_desc));
        let memory = device.memory().expect("DX12 placed-memory capability");
        assert_device_lost!(memory.heap_support(&self.buffer_heap_desc));
        assert_device_lost!(memory.heap(&self.buffer_heap_desc));
        assert_device_lost!(memory.heap_support(&self.texture_heap_desc));
        assert_device_lost!(memory.heap(&self.texture_heap_desc));
        assert_device_lost!(memory.buffer_requirements(&self.placed_buffer_desc));
        assert_device_lost!(memory.texture_requirements(&self.placed_texture_desc));
        assert_device_lost!(memory.place_buffer(&self.buffer_heap, 0, &self.placed_buffer_desc,));
        assert_device_lost!(
            memory.place_texture(&self.texture_heap, 0, &self.placed_texture_desc,)
        );
        assert_device_lost!(memory.heap_residency_support(&self.buffer_heap));
        assert_device_lost!(memory.make_heap_resident(&self.buffer_heap));
        if let Some(point) = &self.async_heap_residency_point {
            assert!(matches!(
                device.completion_status(point),
                Ok(CompletionState::Failed(Error::DeviceLost))
            ));
            let mut wait = std::pin::pin!(device.wait_completion(point));
            assert!(matches!(
                wait.as_mut().poll(cx),
                Poll::Ready(Err(Error::DeviceLost))
            ));
            assert_device_lost!(
                memory.enqueue_heap_residency(&self.buffer_heap, ResidencyBudget::AllowOverBudget)
            );
            println!("async heap residency point and new enqueue rejected after removal");
        }
        // SAFETY: this fixture never submits work that touches either heap.
        assert_device_lost!(unsafe { memory.evict_heap(&self.texture_heap) });
        if let Some(sparse_state) = &self.sparse {
            let sparse = device.sparse().expect("sparse capability was retained");
            assert_device_lost!(sparse.texture(&sparse_state.desc));
            assert_device_lost!(sparse.allocation(sparse_state.allocation_size));
            assert_device_lost!(
                sparse.allocation_for(&sparse_state.texture, sparse_state.allocation_size,)
            );
            assert_device_lost!(sparse.make_allocation_resident(&sparse_state._allocation));
            // SAFETY: this allocation has no submitted sparse mappings.
            assert_device_lost!(unsafe { sparse.evict_allocation(&sparse_state._allocation) });
            println!("reserved texture and both sparse allocation routes rejected after removal");
            println!("explicit heap and sparse residency calls rejected after removal");
        }
        assert_device_lost!(device.texture_view_support(&self.texture, &self.texture_desc));
        assert_device_lost!(device.create_view(&self.texture, &self.texture_desc));
        assert_device_lost!(device.texture_view_usage_support(
            &self.texture,
            &self.texture_desc,
            TextureUsage::TEXTURE_BINDING,
        ));
        assert_device_lost!(device.create_texture_view_with_usage(
            &self.texture,
            &self.texture_desc,
            TextureUsage::TEXTURE_BINDING,
        ));
        assert_device_lost!(device.sampled_texture_view_support(
            &self.texture,
            &self.texture_desc,
            self.sampled_mapping,
        ));
        assert_device_lost!(device.create_sampled_texture_view(
            &self.texture,
            &self.texture_desc,
            self.sampled_mapping,
        ));
        assert_device_lost!(device.texture_3d_attachment_slice_support(
            &self.texture_3d,
            TextureFormat::Rgba8Unorm,
            0,
            1,
        ));
        assert_device_lost!(device.create_texture_3d_attachment_slice(
            &self.texture_3d,
            TextureFormat::Rgba8Unorm,
            0,
            1,
        ));
        assert_device_lost!(device.sampler_support(&self.sampler_desc));
        assert_device_lost!(device.create_sampler(&self.sampler_desc));
        let layout_desc = bind_layout_desc();
        assert_device_lost!(device.bind_group_layout_support(&layout_desc));
        assert_device_lost!(device.create_bind_group_layout(&layout_desc));
        let entries = bind_entries(&self.sampled_view, &self.sampler);
        assert_device_lost!(device.create_bind_group(&BindGroupDesc {
            label: None,
            layout: &self.bind_layout,
            entries: &entries,
        }));
        let empty = PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        };
        assert_device_lost!(device.pipeline_layout_support(&empty));
        assert_device_lost!(device.create_pipeline_layout(&empty));
    }
}

fn bind_layout_desc() -> BindGroupLayoutDesc {
    BindGroupLayoutDesc {
        label: None,
        entries: vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::SampledTexture {
                    sample: TextureSampleType::Float,
                    dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::Sampler {
                    filtering: false,
                    comparison: false,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            },
        ],
    }
}

fn bind_entries<'a>(
    texture: &'a TextureView<Dx12>,
    sampler: &'a Sampler<Dx12>,
) -> [BindGroupEntry<'a, Dx12>; 2] {
    [
        BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(texture),
        },
        BindGroupEntry {
            binding: 1,
            resource: BindingResource::Sampler(sampler),
        },
    ]
}
