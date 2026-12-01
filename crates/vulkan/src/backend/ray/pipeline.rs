//! Vulkan ray pipeline and shader group handles.
use super::super::{
    DeviceState, Vulkan, VulkanBindGroup, VulkanDevice, VulkanEncoder,
    pipeline::VulkanPipelineLayout, vk_error,
};
use ash::vk;
use fluxel_rhi_core::api::{self, Error, Result};
use std::{ffi::CString, sync::Arc};
#[derive(Clone)]
pub struct VulkanRayPipeline(pub(crate) Arc<PipelineState>);
pub(crate) struct PipelineState {
    device: Arc<DeviceState>,
    native: vk::Pipeline,
    layout: VulkanPipelineLayout,
    identifiers: Vec<Vec<u8>>,
}
impl Drop for PipelineState {
    fn drop(&mut self) {
        // SAFETY: final owner and submitted encoders retain the pipeline through completion.
        unsafe { self.device.device.destroy_pipeline(self.native, None) }
    }
}

struct AdmittedPipeline {
    stages: Vec<api::ShaderStage>,
    groups: Vec<vk::RayTracingShaderGroupCreateInfoKHR<'static>>,
}

/// Checks every native descriptor fact that is available without compiling a
/// shader variant or creating a Vulkan object.
pub(super) fn pipeline_support(
    device: &VulkanDevice,
    desc: &api::RayPipelineDesc<Vulkan>,
) -> Result<()> {
    admit(device, desc).map(drop)
}

fn admit(device: &VulkanDevice, desc: &api::RayPipelineDesc<Vulkan>) -> Result<AdmittedPipeline> {
    if device
        .0
        .ray_loaders
        .as_ref()
        .and_then(|loaders| loaders.pipeline.as_ref())
        .is_none()
        || (!device.0.graphics_compute && device.0.compute_queue.is_none())
    {
        return Err(Error::Unsupported("Vulkan ray pipeline"));
    }
    if desc.shaders.is_empty()
        || desc.groups.is_empty()
        || u32::try_from(desc.shaders.len()).is_err()
        || u32::try_from(desc.groups.len()).is_err()
        || desc.max_recursion > device.0.ray_support.max_recursion_depth
        || desc.hit_attribute_bytes > device.0.ray_support.max_hit_attribute_size
    {
        return Err(Error::InvalidRange);
    }
    let properties = device.0.ray_support;
    if properties.shader_group_handle_size == 0 || properties.shader_group_handle_alignment == 0 {
        return Err(Error::InvalidState);
    }
    let stages = desc
        .shaders
        .iter()
        .map(|shader| {
            if shader.entry.is_empty() || shader.entry.contains('\0') {
                return Err(Error::InvalidRange);
            }
            // SAFETY: Core validates the shader DeviceId before this SPI call.
            let module = unsafe { shader.module.native_ref() };
            let shader_stage = module
                .entries()
                .iter()
                .find(|entry| entry.name == shader.entry)
                .ok_or(Error::InvalidState)?
                .stage;
            stage(shader_stage)?;
            if !shader.constants.is_empty() {
                super::super::pipeline::specialization::Specialization::new(
                    module,
                    &shader.constants,
                )?;
            }
            Ok(shader_stage)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut groups = Vec::with_capacity(desc.groups.len());
    let mut has_raygen = false;
    for group in &desc.groups {
        if let Some(constants) = group.local_constants {
            let size =
                u64::from(properties.shader_group_handle_size) + u64::from(constants.size_bytes);
            let alignment = u64::from(properties.shader_group_handle_alignment);
            if constants.size_bytes == 0
                || constants.size_bytes % 4 != 0
                || size.div_ceil(alignment) * alignment
                    > u64::from(properties.max_shader_group_stride)
            {
                return Err(Error::InvalidRange);
            }
        }
        let index = |value: Option<u32>, expected: &[api::ShaderStage]| -> Result<u32> {
            if let Some(index) = value {
                if !expected.contains(stages.get(index as usize).ok_or(Error::InvalidRange)?) {
                    return Err(Error::InvalidState);
                }
                Ok(index)
            } else {
                Ok(vk::SHADER_UNUSED_KHR)
            }
        };
        let general = index(
            group.general,
            &[
                api::ShaderStage::RayGeneration,
                api::ShaderStage::Miss,
                api::ShaderStage::Callable,
            ],
        )?;
        let closest = index(group.closest_hit, &[api::ShaderStage::ClosestHit])?;
        let any = index(group.any_hit, &[api::ShaderStage::AnyHit])?;
        let intersection = index(group.intersection, &[api::ShaderStage::Intersection])?;
        let general_group = general != vk::SHADER_UNUSED_KHR;
        if general_group
            && (closest != vk::SHADER_UNUSED_KHR
                || any != vk::SHADER_UNUSED_KHR
                || intersection != vk::SHADER_UNUSED_KHR)
            || !general_group
                && closest == vk::SHADER_UNUSED_KHR
                && any == vk::SHADER_UNUSED_KHR
                && intersection == vk::SHADER_UNUSED_KHR
        {
            return Err(Error::InvalidState);
        }
        let ty = if general_group {
            has_raygen |= stages[general as usize] == api::ShaderStage::RayGeneration;
            vk::RayTracingShaderGroupTypeKHR::GENERAL
        } else if intersection != vk::SHADER_UNUSED_KHR {
            vk::RayTracingShaderGroupTypeKHR::PROCEDURAL_HIT_GROUP
        } else {
            vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP
        };
        groups.push(
            vk::RayTracingShaderGroupCreateInfoKHR::default()
                .ty(ty)
                .general_shader(general)
                .closest_hit_shader(closest)
                .any_hit_shader(any)
                .intersection_shader(intersection),
        );
    }
    if !has_raygen {
        return Err(Error::InvalidState);
    }
    Ok(AdmittedPipeline { stages, groups })
}

fn stage(stage: api::ShaderStage) -> Result<vk::ShaderStageFlags> {
    Ok(match stage {
        api::ShaderStage::RayGeneration => vk::ShaderStageFlags::RAYGEN_KHR,
        api::ShaderStage::Miss => vk::ShaderStageFlags::MISS_KHR,
        api::ShaderStage::ClosestHit => vk::ShaderStageFlags::CLOSEST_HIT_KHR,
        api::ShaderStage::AnyHit => vk::ShaderStageFlags::ANY_HIT_KHR,
        api::ShaderStage::Intersection => vk::ShaderStageFlags::INTERSECTION_KHR,
        api::ShaderStage::Callable => vk::ShaderStageFlags::CALLABLE_KHR,
        _ => return Err(Error::Unsupported("Vulkan ray shader stage")),
    })
}
pub(super) fn create(
    device: &VulkanDevice,
    desc: &api::RayPipelineDesc<Vulkan>,
) -> Result<VulkanRayPipeline> {
    let AdmittedPipeline {
        stages: kinds,
        groups,
    } = admit(device, desc)?;
    let handle_size = device.0.ray_support.shader_group_handle_size as usize;
    let handle_bytes = groups
        .len()
        .checked_mul(handle_size)
        .ok_or(Error::InvalidRange)?;
    let loader = device
        .0
        .ray_loaders
        .as_ref()
        .and_then(|x| x.pipeline.as_ref())
        .ok_or(Error::Unsupported("Vulkan ray pipeline"))?;
    // SAFETY: Core checked the requested layout and every module belong to this device.
    let requested_layout = unsafe { desc.layout.native_ref() };
    let mut names = Vec::with_capacity(kinds.len());
    let mut shaders = Vec::with_capacity(kinds.len());
    for (shader, &kind) in desc.shaders.iter().zip(&kinds) {
        // SAFETY: Core validated the module's device identity.
        let module = unsafe { shader.module.native_ref() };
        let (module, _) = super::super::shader::compile_variant(
            device,
            module,
            requested_layout,
            &shader.entry,
            kind,
            &shader.constants,
            requested_layout.push_constants().base(kind),
        )?;
        shaders.push(module);
        names.push(CString::new(shader.entry.as_str()).map_err(|_| Error::InvalidRange)?);
    }
    let shader_refs: Vec<_> = shaders
        .iter()
        .zip(&desc.shaders)
        .zip(&kinds)
        .map(|((shader, desc), &kind)| (shader, desc.entry.as_str(), kind))
        .collect();
    let layout = requested_layout.for_shaders(&shader_refs)?;
    shaders.clear();
    let mut specializations = Vec::with_capacity(kinds.len());
    for (shader, &kind) in desc.shaders.iter().zip(&kinds) {
        // SAFETY: Core validated this module's device identity.
        let module = unsafe { shader.module.native_ref() };
        let (module, consumed) = super::super::shader::compile_variant(
            device,
            module,
            &layout,
            &shader.entry,
            kind,
            &shader.constants,
            layout.push_constants().base(kind),
        )?;
        let specialization = if consumed || shader.constants.is_empty() {
            None
        } else {
            Some(super::super::pipeline::specialization::Specialization::new(
                &module,
                &shader.constants,
            )?)
        };
        specializations.push(specialization);
        shaders.push(module);
    }
    let specialization_infos: Vec<_> = specializations
        .iter()
        .map(|spec| spec.as_ref().and_then(|spec| spec.native_info()))
        .collect();
    let stages: Vec<_> = shaders
        .iter()
        .zip(&names)
        .zip(&kinds)
        .zip(&specialization_infos)
        .map(|(((shader, name), &kind), specialization)| {
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage(kind)?)
                .module(shader.module())
                .name(name);
            if let Some(specialization) = specialization {
                stage = stage.specialization_info(specialization);
            }
            Ok(stage)
        })
        .collect::<Result<_>>()?;
    // SAFETY: Core validated layout device identity.
    let info = vk::RayTracingPipelineCreateInfoKHR::default()
        .stages(&stages)
        .groups(&groups)
        .max_pipeline_ray_recursion_depth(desc.max_recursion)
        .layout(layout.native());
    // SAFETY: all descriptor slices and shader modules remain live during synchronous creation.
    let native =
        match super::super::pipeline::cache::with_cache(desc.cache.as_ref(), |cache| unsafe {
            loader.create_ray_tracing_pipelines(
                vk::DeferredOperationKHR::null(),
                cache,
                &[info],
                None,
            )
        }) {
            Ok(p) => p[0],
            Err((pipelines, error)) => {
                for p in pipelines {
                    if p != vk::Pipeline::null() {
                        // SAFETY: a partially created pipeline has no recorded uses.
                        unsafe { device.0.device.destroy_pipeline(p, None) };
                    }
                }
                return Err(vk_error(error));
            }
        };
    // SAFETY: this pipeline was successfully created with these groups.
    let identifiers = match unsafe {
        loader.get_ray_tracing_shader_group_handles(native, 0, groups.len() as u32, handle_bytes)
    } {
        Ok(bytes) => bytes
            .chunks_exact(handle_size)
            .map(|x| x.to_vec())
            .collect(),
        Err(error) => {
            // SAFETY: the pipeline has not been published or recorded.
            unsafe { device.0.device.destroy_pipeline(native, None) };
            return Err(vk_error(error));
        }
    };
    Ok(VulkanRayPipeline(Arc::new(PipelineState {
        device: device.0.clone(),
        native,
        layout,
        identifiers,
    })))
}
pub(super) fn identifier(p: &VulkanRayPipeline, index: u32) -> Result<Vec<u8>> {
    p.0.identifiers
        .get(index as usize)
        .cloned()
        .ok_or(Error::InvalidRange)
}
pub(super) fn bind(e: &mut VulkanEncoder, p: &VulkanRayPipeline) -> Result<()> {
    super::acceleration::check_build_lane(e)?;
    let bindings = super::super::raster::prepare_groups(&p.0.layout, &e.ray_bound_groups)?;
    // SAFETY: recording command buffer and same-device live pipeline.
    unsafe {
        e.device.device.cmd_bind_pipeline(
            e.command,
            vk::PipelineBindPoint::RAY_TRACING_KHR,
            p.0.native,
        )
    };
    for (slot, set, offsets) in &bindings {
        // SAFETY: preparation validated and retained the set and offsets.
        unsafe {
            e.device.device.cmd_bind_descriptor_sets(
                e.command,
                vk::PipelineBindPoint::RAY_TRACING_KHR,
                p.0.layout.native(),
                *slot,
                &[*set],
                offsets,
            );
        }
    }
    e.ray_layout_state = Some(p.0.layout.clone());
    e.ray_pipelines.push(p.clone());
    Ok(())
}

/// Reinstalls the sole native state that can legally survive an external
/// boundary.  Raster and compute passes cannot cross one, while ray binding
/// may occur on an idle encoder before a later trace command.
pub(crate) fn restore_after_external_boundary(e: &mut VulkanEncoder) -> Result<()> {
    let Some(pipeline) = e.ray_pipelines.last().cloned() else {
        return Ok(());
    };
    let bindings = super::super::raster::prepare_groups(&pipeline.0.layout, &e.ray_bound_groups)?;
    // SAFETY: the fresh primary buffer belongs to this encoder; retained
    // pipeline and bind groups were previously validated for this layout.
    unsafe {
        e.device.device.cmd_bind_pipeline(
            e.command,
            vk::PipelineBindPoint::RAY_TRACING_KHR,
            pipeline.0.native,
        );
    }
    for (slot, set, offsets) in &bindings {
        // SAFETY: preparation checked descriptor layout compatibility.
        unsafe {
            e.device.device.cmd_bind_descriptor_sets(
                e.command,
                vk::PipelineBindPoint::RAY_TRACING_KHR,
                pipeline.0.layout.native(),
                *slot,
                &[*set],
                offsets,
            );
        }
    }
    Ok(())
}
pub(super) fn bind_group(
    e: &mut VulkanEncoder,
    slot: u32,
    group: &VulkanBindGroup,
    offsets: &[u32],
) -> Result<()> {
    super::acceleration::check_build_lane(e)?;
    let offsets = group.validate_dynamic_offsets(offsets)?;
    let layout = e.ray_layout_state.as_ref().ok_or(Error::InvalidState)?;
    let descriptor = layout.native_group(slot, group)?;
    // SAFETY: group and layout compatibility and offsets are validated above.
    unsafe {
        e.device.device.cmd_bind_descriptor_sets(
            e.command,
            vk::PipelineBindPoint::RAY_TRACING_KHR,
            layout.native(),
            slot,
            &[descriptor],
            &offsets,
        )
    };
    e.ray_bound_groups.insert(slot, (group.clone(), offsets));
    e.groups.push(group.clone());
    Ok(())
}
