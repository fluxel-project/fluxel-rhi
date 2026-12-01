//! Shared setup, transitions, and completion helpers for Vulkan immediate tests.

use super::support::block;
use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::{Vulkan, VulkanInstance};
use std::sync::Arc;

pub(super) fn device_or_skip() -> Option<Device<Vulkan>> {
    let native = VulkanInstance::new().unwrap();
    let instance = native.instance().unwrap();
    let adapter = instance.enumerate().unwrap().into_iter().next().unwrap();
    let request = DeviceRequest {
        adapter: adapter.id,
        required_features: vec![],
    }
    .require_feature(DeviceFeature::WgslImmediateData);
    match block(instance.open(request)) {
        Ok(device) => {
            assert!(device.capabilities().wgsl_immediate_data);
            Some(device)
        }
        Err(Error::Unsupported(SHADER_FEATURE_IMMEDIATE_DATA)) => {
            eprintln!("SKIP: standard WGSL immediate data unavailable");
            None
        }
        Err(error) => panic!("Vulkan immediate device request: {error:?}"),
    }
}

pub(super) fn graphics_lane(device: &Device<Vulkan>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id
}

pub(super) fn storage_buffer(device: &Device<Vulkan>, size: u64) -> Buffer<Vulkan> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap()
}

pub(super) fn readback_buffer(device: &Device<Vulkan>, size: u64) -> Buffer<Vulkan> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap()
}

pub(super) fn storage_layout(device: &Device<Vulkan>, min_size: u64) -> BindGroupLayout<Vulkan> {
    device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap()
}

pub(super) fn storage_group(
    device: &Device<Vulkan>,
    layout: &BindGroupLayout<Vulkan>,
    buffer: &Buffer<Vulkan>,
    size: u64,
) -> BindGroup<Vulkan> {
    device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer,
                    range: 0..size,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap()
}

pub(super) fn compute_layout(
    device: &Device<Vulkan>,
    group: &BindGroupLayout<Vulkan>,
    range: std::ops::Range<u32>,
) -> Result<PipelineLayout<Vulkan>> {
    device.create_pipeline_layout(&PipelineLayoutDesc {
        label: None,
        groups: &[group],
        push_constants: &[PushConstantRange {
            stages: vec![ShaderStage::Compute],
            range,
        }],
    })
}

pub(super) fn shader(device: &Device<Vulkan>, bytes: &[u8], entry: &str) -> Result<Shader<Vulkan>> {
    shader_stage(device, bytes, entry, ShaderStage::Compute)
}

pub(super) fn shader_stage(
    device: &Device<Vulkan>,
    bytes: &[u8],
    entry: &str,
    stage: ShaderStage,
) -> Result<Shader<Vulkan>> {
    block(device.shader(shader_descriptor(bytes, entry, stage)))
}

pub(super) fn shader_descriptor(bytes: &[u8], entry: &str, stage: ShaderStage) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: entry.into(),
            stage,
            workgroup_size: (stage == ShaderStage::Compute).then_some([1, 1, 1]),
        }],
        required_features: vec![SHADER_FEATURE_IMMEDIATE_DATA.into()],
    }
}

pub(super) fn compute_pipeline(
    device: &Device<Vulkan>,
    layout: &PipelineLayout<Vulkan>,
    module: Shader<Vulkan>,
    entry: &str,
) -> Result<ComputePipeline<Vulkan>> {
    block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: layout.clone(),
                compute: PipelineStage {
                    module,
                    entry: entry.into(),
                    constants: vec![],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )
}

pub(super) fn compute_write() -> BufferUses {
    BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    }
}

pub(super) fn copy_read() -> BufferUses {
    BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    }
}

pub(super) fn transition_buffer(
    encoder: &mut CommandEncoder<Vulkan>,
    buffer: &Buffer<Vulkan>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) {
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })])
        .unwrap();
}

pub(super) fn texture_transition(
    encoder: &mut CommandEncoder<Vulkan>,
    texture: &Texture<Vulkan>,
    from: TextureUses,
    to: TextureUses,
    old: ImageLayout,
    new: ImageLayout,
) {
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some((old, new)),
            ownership: None,
        })])
        .unwrap();
}

pub(super) fn submit(
    device: &Device<Vulkan>,
    lane: LaneId,
    work: RecordedWork<Vulkan>,
    ordinal: u64,
) -> CompletionPoint<Vulkan> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("immediate fixture submit rejected"),
    }
}
