//! Acceleration structure ownership, size queries, and command recording.
use super::super::{
    DeviceState, Vulkan, VulkanBuffer, VulkanDevice, VulkanEncoder, mapping, resource, vk_error,
};
use ash::vk;
use fluxel_rhi_core::api::{self, Error, Result};
use fluxel_rhi_core::backend::MappingBackend;
use std::sync::{Arc, Mutex};

use super::{
    geometry::Inputs,
    refit::RefitSignature,
    retention::{AcceptedBuild, RecordedAccelerationBuild, RecordedRayOp, extend_unique},
};

#[derive(Clone)]
pub struct VulkanAcceleration(pub(crate) Arc<AccelerationState>);
pub(crate) struct AccelerationState {
    device: Arc<DeviceState>,
    pub(crate) native: vk::AccelerationStructureKHR,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub(super) size: u64,
    pub(crate) top: bool,
    pub(super) compactable: bool,
    /// The shape and BLAS owners of the last accepted native build segment.
    pub(super) committed_build: Mutex<AcceptedBuild>,
}
impl Drop for AccelerationState {
    fn drop(&mut self) {
        // SAFETY: this final owner outlives all submitted uses and keeps the device alive.
        unsafe {
            self.device
                .ray_loaders
                .as_ref()
                .expect("created with ray loader")
                .acceleration
                .destroy_acceleration_structure(self.native, None);
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}
impl VulkanAcceleration {
    pub(in crate::backend) fn backing_buffer(&self) -> vk::Buffer {
        self.0.buffer
    }

    pub(crate) fn address(&self) -> u64 {
        // SAFETY: the structure and enabled loader remain live through this call.
        unsafe {
            self.0
                .device
                .ray_loaders
                .as_ref()
                .expect("created with ray loader")
                .acceleration
                .get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(self.0.native),
                )
        }
    }
}
pub(crate) fn sizes(
    device: &VulkanDevice,
    desc: &api::AccelerationDesc<Vulkan>,
    compactable: bool,
) -> Result<api::AccelerationSizes> {
    sizes_for_inputs(device, &Inputs::new(desc, 0)?, compactable)
}

pub(super) fn gpu_tlas_sizes(
    device: &VulkanDevice,
    layout: api::GpuTlasLayout,
) -> Result<api::AccelerationSizes> {
    super::gpu_tlas::pack_cost(device, layout.count, 0)?;
    sizes_for_inputs(device, &Inputs::tlas(layout, 0)?, false)
}

fn sizes_for_inputs(
    device: &VulkanDevice,
    input: &Inputs,
    compactable: bool,
) -> Result<api::AccelerationSizes> {
    let loader = &device
        .0
        .ray_loaders
        .as_ref()
        .ok_or(Error::Unsupported("Vulkan acceleration structures"))?
        .acceleration;
    let support = device.0.ray_support;
    if !within_native_limits(input.top, input.geometries.len(), &input.counts, support)
        || support.scratch_alignment == 0
    {
        return Err(Error::InvalidRange);
    }
    let mut result = vk::AccelerationStructureBuildSizesInfoKHR::default();
    // SAFETY: geometry descriptors and primitive counts have matching lengths and are valid during this call.
    unsafe {
        loader.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &build_info(input, compactable),
            &input.counts,
            &mut result,
        )
    };
    if result.acceleration_structure_size == 0 || result.build_scratch_size == 0 {
        return Err(Error::Unsupported("Vulkan acceleration sizes"));
    }
    Ok(api::AccelerationSizes {
        storage_bytes: result.acceleration_structure_size,
        scratch_bytes: result.build_scratch_size.max(result.update_scratch_size),
        scratch_alignment: u64::from(device.0.ray_support.scratch_alignment),
    })
}

/// Checks the aggregate build bounds before passing the descriptor to Vulkan.
///
/// `maxPrimitiveCount` is a BLAS-wide budget, rather than a per-geometry
/// limit: Vulkan counts triangles or AABBs across every BLAS geometry.
pub(super) fn within_native_limits(
    top: bool,
    geometry_count: usize,
    counts: &[u32],
    support: super::probe::RaySupport,
) -> bool {
    let Some(total) = counts
        .iter()
        .try_fold(0u64, |sum, &count| sum.checked_add(u64::from(count)))
    else {
        return false;
    };
    if top {
        total <= support.max_instance_count
    } else {
        u64::try_from(geometry_count).is_ok_and(|count| count <= support.max_geometry_count)
            && total <= support.max_primitive_count
    }
}
pub(crate) fn create(
    device: &VulkanDevice,
    desc: &api::AccelerationDesc<Vulkan>,
    compactable: bool,
) -> Result<VulkanAcceleration> {
    let size = sizes(device, desc, compactable)?.storage_bytes;
    let top = !matches!(desc.input, api::AccelerationInput::Blas(_));
    allocate(device, size, top, compactable)
}

pub(super) fn allocate(
    device: &VulkanDevice,
    size: u64,
    top: bool,
    compactable: bool,
) -> Result<VulkanAcceleration> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: device is live and buffer descriptor is fully initialized.
    let buffer = unsafe { device.0.device.create_buffer(&info, None) }.map_err(vk_error)?;
    // SAFETY: the buffer is live and exclusively owned here.
    let requirements = unsafe { device.0.device.get_buffer_memory_requirements(buffer) };
    let memory = resource::allocate_with_address(
        device,
        requirements,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        true,
    )
    .inspect_err(|_| unsafe { device.0.device.destroy_buffer(buffer, None) })?;
    // SAFETY: allocation satisfies buffer requirements and both handles are private.
    if let Err(e) = unsafe { device.0.device.bind_buffer_memory(buffer, memory, 0) } {
        unsafe {
            device.0.device.destroy_buffer(buffer, None);
            device.0.device.free_memory(memory, None);
        }
        return Err(vk_error(e));
    }
    let info = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(buffer)
        .size(size)
        .ty(if top {
            vk::AccelerationStructureTypeKHR::TOP_LEVEL
        } else {
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL
        });
    // SAFETY: owned backing buffer is bound, sized and survives the structure.
    let native = match unsafe {
        device
            .0
            .ray_loaders
            .as_ref()
            .unwrap()
            .acceleration
            .create_acceleration_structure(&info, None)
    } {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.0.device.destroy_buffer(buffer, None);
                device.0.device.free_memory(memory, None);
            }
            return Err(vk_error(e));
        }
    };
    Ok(VulkanAcceleration(Arc::new(AccelerationState {
        device: device.0.clone(),
        native,
        buffer,
        memory,
        size,
        top,
        compactable,
        committed_build: Mutex::new(AcceptedBuild::default()),
    })))
}
pub(super) fn check_build_lane(encoder: &VulkanEncoder) -> Result<()> {
    if encoder.compute || encoder.raster {
        return Err(Error::InvalidState);
    }
    if encoder.lane.ordinal == 0 && !encoder.device.graphics_compute {
        return Err(Error::Unsupported("Vulkan queue lacks compute capability"));
    }
    Ok(())
}

fn build_info(
    inputs: &Inputs,
    compactable: bool,
) -> vk::AccelerationStructureBuildGeometryInfoKHR<'_> {
    let mut info = inputs.info();
    if compactable {
        info.flags |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
    }
    info
}

pub(super) fn record_build(
    encoder: &mut VulkanEncoder,
    dst: &VulkanAcceleration,
    scratch: &VulkanBuffer,
    desc: &api::AccelerationDesc<Vulkan>,
    update: bool,
) -> Result<()> {
    check_build_lane(encoder)?;
    let signature = RefitSignature::from_desc(desc, dst.0.compactable).map(Arc::new);
    if update && signature.is_none() {
        return Err(Error::Unsupported("Vulkan acceleration update input"));
    }
    let sizes = sizes(&encoder.owner, desc, dst.0.compactable)?;
    let top = !matches!(desc.input, api::AccelerationInput::Blas(_));
    if !scratch.0.usage.contains(api::BufferUsage::ACCEL_SCRATCH)
        || scratch.0.size < sizes.scratch_bytes
        // In-place UPDATE retains the storage layout of the accepted source,
        // including compact copies. A fresh BUILD requires the prebuild bound.
        || (!update && dst.0.size < sizes.storage_bytes)
        || dst.0.top != top
    {
        return Err(Error::InvalidRange);
    }
    let scratch_address = scratch.device_address()?;
    if sizes.scratch_alignment == 0 || scratch_address % sizes.scratch_alignment != 0 {
        return Err(Error::InvalidRange);
    }
    let mut instance_address = 0;
    let mut children = Vec::new();
    let packed = if let api::AccelerationInput::PackedTlas(instances) = &desc.input {
        // SAFETY: Core checked the packed input's device identity.
        let packed = unsafe { instances.native_ref() };
        instance_address = packed.records.device_address()?;
        if instance_address % 16 != 0 {
            return Err(Error::InvalidRange);
        }
        children.extend(packed.blas.iter().cloned());
        Some(packed)
    } else {
        None
    };
    if let api::AccelerationInput::Tlas(instances) = &desc.input {
        let mut data = Vec::with_capacity(instances.len());
        for instance in instances {
            if instance.custom_index > 0x00ff_ffff || instance.shader_table_offset > 0x00ff_ffff {
                return Err(Error::InvalidRange);
            }
            // SAFETY: Core validated the acceleration structure's device identity.
            let blas = unsafe { instance.blas.native_ref() };
            if blas.0.top {
                return Err(Error::InvalidState);
            }
            let mut flags = vk::GeometryInstanceFlagsKHR::empty();
            for (a, b) in [
                (
                    api::AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
                ),
                (
                    api::AccelerationInstanceFlags::TRIANGLE_FRONT_COUNTER_CLOCKWISE,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FRONT_COUNTERCLOCKWISE,
                ),
                (
                    api::AccelerationInstanceFlags::FORCE_OPAQUE,
                    vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE,
                ),
                (
                    api::AccelerationInstanceFlags::FORCE_NON_OPAQUE,
                    vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE,
                ),
            ] {
                if instance.flags.contains(a) {
                    flags |= b;
                }
            }
            let mut transform = [0.; 12];
            for (i, row) in instance.transform.iter().enumerate() {
                transform[i * 4..i * 4 + 4].copy_from_slice(row);
            }
            data.push(vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: transform },
                instance_custom_index_and_mask: vk::Packed24_8::new(
                    instance.custom_index,
                    instance.mask,
                ),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    instance.shader_table_offset,
                    flags.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: blas.address(),
                },
            });
            children.push(blas.clone());
        }
        let length = data
            .len()
            .checked_mul(std::mem::size_of::<vk::AccelerationStructureInstanceKHR>())
            .ok_or(Error::InvalidRange)?;
        let upload = resource::create_buffer(
            &encoder.owner,
            &api::BufferDesc {
                label: None,
                size: length as u64,
                usage: api::BufferUsage::ACCEL_BUILD_INPUT | api::BufferUsage::MAP_WRITE,
                memory: api::MemoryClass::Upload,
            },
        )?;
        // The mapping lease applies the buffer's offset within the upload page.
        let mut map = mapping::map(
            &encoder.owner,
            &upload,
            0..length as u64,
            api::MapMode::Write,
        )?;
        // SAFETY: the native instance layout consists of initialized 32-bit
        // fields and a 64-bit address with no padding. `length` was checked above.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), length) };
        Vulkan::bytes_mut(&mut map).copy_from_slice(bytes);
        Vulkan::flush(&mut map, 0..length as u64)?;
        drop(map);
        instance_address = upload.device_address()?;
        // Host writes finish before queue submission. A HOST->AS barrier makes
        // them available to the build without exposing staging to the caller.
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
        // SAFETY: command buffer is recording and barrier has valid scopes.
        unsafe {
            encoder.device.device.cmd_pipeline_barrier(
                encoder.command,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            )
        };
        encoder.uploads.push(upload);
    }
    let mut input = Inputs::new(desc, instance_address)?;
    if let Some(packed) = packed {
        input.buffers.push(packed.records.clone());
        input.prepared.push(packed.id.clone());
    }
    let mut info = build_info(&input, dst.0.compactable)
        .dst_acceleration_structure(dst.0.native)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch_address,
        });
    if update {
        info = info
            .mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
            .src_acceleration_structure(dst.0.native);
    }
    let ranges: Vec<_> = input
        .counts
        .iter()
        .map(|&count| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count))
        .collect();
    let loader = &encoder
        .device
        .ray_loaders
        .as_ref()
        .ok_or(Error::Unsupported("Vulkan acceleration structures"))?
        .acceleration;
    // SAFETY: all geometry addresses and scratch ranges were validated; the
    // caller supplies the required preceding resource transitions. The encoder
    // retains every native input and destination through GPU completion.
    // Submission preflight checks the ordered source shape for UPDATE.
    unsafe { loader.cmd_build_acceleration_structures(encoder.command, &[info], &[&ranges]) };
    encoder.buffers.extend(input.buffers);
    encoder.buffers.push(scratch.clone());
    encoder.accelerations.push(dst.clone());
    let blas = if packed.is_some() {
        // The pack already deduplicated its owned BLAS table.
        children
    } else {
        encoder.accelerations.extend(children.iter().cloned());
        let mut blas = Vec::new();
        extend_unique(&mut blas, children);
        blas
    };
    encoder
        .ray_ops
        .push(RecordedRayOp::Build(RecordedAccelerationBuild {
            target: dst.clone(),
            blas,
            // Closed external buffers precede the active command buffer.
            segment: encoder.external_segments.len(),
            signature,
            update,
            prepared: input.prepared,
            validate_blas: packed.is_some(),
            measurement: None,
            copy_source: None,
        }));
    Ok(())
}
