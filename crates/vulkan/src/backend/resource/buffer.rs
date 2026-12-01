//! Vulkan buffer creation, binding, and private graphics/compute sharing.

use std::sync::Arc;

use ash::vk;
use fluxel_rhi_core::api::{self, Error, Result};

use super::super::{VulkanDevice, vk_error};
use super::{BufferState, VulkanBuffer, allocation::*, buffer_support};

pub(in crate::backend) fn unbound_buffer(
    device: &VulkanDevice,
    desc: &api::BufferDesc,
) -> Result<vk::Buffer> {
    unbound_buffer_with_families(device, desc, &[])
}

fn unbound_buffer_with_families(
    device: &VulkanDevice,
    desc: &api::BufferDesc,
    queue_families: &[u32],
) -> Result<vk::Buffer> {
    if !matches!(buffer_support(device, desc), api::Support::Supported(_)) {
        return Err(Error::Unsupported("Vulkan buffer descriptor"));
    }
    let usage = buffer_usage(desc.usage)?;
    let mut info = vk::BufferCreateInfo::default()
        .size(desc.size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    if queue_families.len() > 1 {
        info = info
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(queue_families);
    }
    // SAFETY: `info` is fully initialized from a supported descriptor and the
    // logical device remains alive through DeviceState.
    unsafe { device.0.device.create_buffer(&info, None) }.map_err(vk_error)
}

pub(in crate::backend) fn create_buffer(
    device: &VulkanDevice,
    desc: &api::BufferDesc,
) -> Result<VulkanBuffer> {
    create_buffer_with_families(device, desc, &[])
}

/// Allocates a private buffer which native work may consume on either owned
/// graphics or compute family.  This avoids silently assigning queue-family
/// ownership to an RHI snapshot: the caller still supplies the semaphore and
/// execution order between queues.
pub(in crate::backend) fn create_graphics_compute_shared_buffer(
    device: &VulkanDevice,
    desc: &api::BufferDesc,
) -> Result<VulkanBuffer> {
    let families = [device.0.graphics_family, device.0.compute_family];
    let families = if device.0.compute_queue.is_some() && families[0] != families[1] {
        &families[..]
    } else {
        &[]
    };
    create_buffer_with_families(device, desc, families)
}

fn create_buffer_with_families(
    device: &VulkanDevice,
    desc: &api::BufferDesc,
    queue_families: &[u32],
) -> Result<VulkanBuffer> {
    let buffer = unbound_buffer_with_families(device, desc, queue_families)?;
    // SAFETY: `buffer` was just created on this device and is unpublished.
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut requirements2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    // SAFETY: the unpublished buffer and output chain belong to this device.
    unsafe {
        device.0.device.get_buffer_memory_requirements2(
            &vk::BufferMemoryRequirementsInfo2::default().buffer(buffer),
            &mut requirements2,
        )
    };
    let requirements = requirements2.memory_requirements;
    let address = buffer_usage(desc.usage)?.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
    let dedicated_buffer = (dedicated.requires_dedicated_allocation == vk::TRUE
        || dedicated.prefers_dedicated_allocation == vk::TRUE)
        .then_some((buffer, vk::Image::null()));
    let mut memory_properties = memory_flags(desc.memory);
    if desc.usage.0 & (api::BufferUsage::MAP_READ.0 | api::BufferUsage::MAP_WRITE.0) != 0 {
        memory_properties |= vk::MemoryPropertyFlags::HOST_VISIBLE;
    }
    let pooled = if dedicated_buffer.is_none() {
        match device.0.default_resource_pool.allocate(
            requirements,
            memory_properties,
            address,
            u64::from(device.0.ray_support.scratch_alignment)
                .max(u64::from(device.0.ray_support.shader_group_base_alignment)),
            super::super::memory::ResourceClass::Buffer,
            desc.usage.0 & (api::BufferUsage::MAP_READ.0 | api::BufferUsage::MAP_WRITE.0) != 0,
        ) {
            Ok(pooled) => pooled,
            Err(error) => {
                unsafe { device.0.device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        }
    } else {
        None
    };
    let (memory, offset, mapping, lease) = if let Some((allocation, mapping)) = pooled {
        // SAFETY: the page type and aligned free range satisfy the queried
        // requirements; unpublished failure cleanup drops only this lease.
        if let Err(error) = unsafe {
            device
                .0
                .device
                .bind_buffer_memory(buffer, allocation.memory, allocation.offset)
        } {
            unsafe { device.0.device.destroy_buffer(buffer, None) };
            return Err(vk_error(error));
        }
        (
            allocation.memory,
            allocation.offset,
            mapping,
            Some(allocation.lease),
        )
    } else {
        let (memory, flags) = match allocate_resource(
            device,
            requirements,
            memory_properties,
            address,
            dedicated_buffer,
        ) {
            Ok(allocated) => allocated,
            Err(error) => {
                unsafe { device.0.device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        };
        // SAFETY: the committed allocation satisfies the queried requirements.
        if let Err(error) = unsafe { device.0.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                device.0.device.destroy_buffer(buffer, None);
                device.0.device.free_memory(memory, None);
            }
            return Err(vk_error(error));
        }
        (
            memory,
            0,
            Some(super::super::mapping::MappingState::new(
                requirements.size,
                flags,
            )),
            None,
        )
    };
    Ok(VulkanBuffer(Arc::new(BufferState {
        device: device.0.clone(),
        buffer,
        memory,
        size: desc.size,
        usage: desc.usage,
        heap: None,
        default_allocation: lease,
        memory_offset: offset,
        map_state: mapping.expect("buffer mapping state is initialized on every path"),
    })))
}
