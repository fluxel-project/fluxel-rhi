//! Shared raster and mesh pipeline attachment admission and native lowering.

use super::{
    super::{VulkanDevice, resource},
    fixed,
};
use ash::vk;
use fluxel_rhi_core::api::{self, Error, Result};

pub(in crate::backend) struct Attachments {
    pub(in crate::backend) samples: vk::SampleCountFlags,
    pub(in crate::backend) blends: Vec<vk::PipelineColorBlendAttachmentState>,
    pub(in crate::backend) colors: Vec<vk::Format>,
    depth: vk::Format,
    stencil: vk::Format,
}

impl Attachments {
    pub(in crate::backend) fn rendering(
        &self,
        view_mask: u32,
    ) -> vk::PipelineRenderingCreateInfo<'_> {
        vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&self.colors)
            .depth_attachment_format(self.depth)
            .stencil_attachment_format(self.stencil)
            .view_mask(view_mask)
    }
}

pub(in crate::backend) fn prepare(
    device: &VulkanDevice,
    targets: &[Option<api::ColorTargetState>],
    depth: Option<&api::DepthStencilState>,
    multisample: api::MultisampleState,
) -> Result<Attachments> {
    use api::TextureFormat as F;
    let samples = resource::allocation::sample_count(multisample.count)?;
    fixed::validate_blends(device, targets)?;
    let mut colors = Vec::with_capacity(targets.len());
    let mut blends = Vec::with_capacity(targets.len());
    for target in targets {
        let Some(target) = target else {
            colors.push(vk::Format::UNDEFINED);
            blends.push(vk::PipelineColorBlendAttachmentState::default());
            continue;
        };
        if target.write_mask & !0xf != 0 {
            return Err(Error::Unsupported("Vulkan color write mask"));
        }
        colors.push(attachment_format(
            device,
            target.format,
            false,
            target.blend.is_some(),
            samples,
        )?);
        let mut blend_state = vk::PipelineColorBlendAttachmentState::default().color_write_mask(
            vk::ColorComponentFlags::from_raw(u32::from(target.write_mask)),
        );
        if let Some(blend) = target.blend {
            blend_state = blend_state
                .blend_enable(true)
                .src_color_blend_factor(fixed::blend_factor(blend.color.src_factor, false)?)
                .dst_color_blend_factor(fixed::blend_factor(blend.color.dst_factor, false)?)
                .color_blend_op(fixed::blend_op(blend.color.operation)?)
                .src_alpha_blend_factor(fixed::blend_factor(blend.alpha.src_factor, true)?)
                .dst_alpha_blend_factor(fixed::blend_factor(blend.alpha.dst_factor, true)?)
                .alpha_blend_op(fixed::blend_op(blend.alpha.operation)?);
        }
        blends.push(blend_state);
    }
    let mut depth_format = vk::Format::UNDEFINED;
    let mut stencil_format = vk::Format::UNDEFINED;
    if let Some(state) = depth {
        if state.depth_bias_clamp != 0.0 && device.0.features.depth_bias_clamp != vk::TRUE {
            return Err(Error::Unsupported("Vulkan depthBiasClamp"));
        }
        let format = attachment_format(device, state.format, true, false, samples)?;
        if state.format != F::Stencil8 {
            depth_format = format;
        }
        if matches!(
            state.format,
            F::Stencil8 | F::Depth24PlusStencil8 | F::Depth32FloatStencil8
        ) {
            stencil_format = format;
        }
    } else if targets.iter().all(Option::is_none) {
        // SAFETY: the device retains the selected physical device and its instance.
        let limits = unsafe {
            device
                .0
                .instance
                .instance
                .get_physical_device_properties(device.0.physical)
        }
        .limits;
        if !limits
            .framebuffer_no_attachments_sample_counts
            .contains(samples)
        {
            return Err(Error::Unsupported("Vulkan attachmentless sample count"));
        }
    }
    Ok(Attachments {
        samples,
        colors,
        blends,
        depth: depth_format,
        stencil: stencil_format,
    })
}

fn attachment_format(
    device: &VulkanDevice,
    format: api::TextureFormat,
    depth: bool,
    blend: bool,
    samples: vk::SampleCountFlags,
) -> Result<vk::Format> {
    if resource::allocation::is_depth(format) != depth {
        return Err(Error::InvalidState);
    }
    let format = resource::native_format(&device.0, format)
        .ok_or(Error::Unsupported("Vulkan attachment format"))?;
    let state = &device.0;
    let instance = &state.instance.instance;
    if blend {
        // SAFETY: the instance retains the physical device for this property query.
        let props =
            unsafe { instance.get_physical_device_format_properties(state.physical, format) };
        if !props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
        {
            return Err(Error::Unsupported("Vulkan device attachment blend format"));
        }
    }
    let usage = if depth {
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
    } else {
        vk::ImageUsageFlags::COLOR_ATTACHMENT
    };
    // SAFETY: the instance retains the physical device; the parameters describe
    // the attachment role independently of extra usages on a concrete image.
    let props = unsafe {
        instance.get_physical_device_image_format_properties(
            state.physical,
            format,
            vk::ImageType::TYPE_2D,
            vk::ImageTiling::OPTIMAL,
            usage,
            vk::ImageCreateFlags::empty(),
        )
    }
    .map_err(|error| match error {
        vk::Result::ERROR_FORMAT_NOT_SUPPORTED => {
            Error::Unsupported("Vulkan device attachment format")
        }
        other => super::super::vk_error(other),
    })?;
    if !props.sample_counts.contains(samples) {
        return Err(Error::Unsupported("Vulkan attachment format sample count"));
    }
    Ok(format)
}
