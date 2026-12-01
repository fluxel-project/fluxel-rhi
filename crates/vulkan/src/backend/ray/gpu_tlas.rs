//! Private native packing for GPU-produced Vulkan TLAS instance records.
//!
//! Core defines the logical 64-byte record ABI and explicitly schedules the
//! producer, this pack, and the following build.  This module owns only the
//! temporary native compute machinery and private output allocation; it does
//! not derive dependencies or expose the private descriptor layout.

use std::{
    collections::HashSet,
    ffi::CString,
    sync::{Arc, Mutex},
};

use ash::vk;
use fluxel_rhi_core::api::{self, Error, Result};
use fluxel_rhi_core::backend::MappingBackend;

use super::{VulkanAcceleration, prepared_input::PreparedInputId};
use crate::backend::{
    Vulkan, VulkanBuffer, VulkanDevice, VulkanEncoder,
    pipeline::descriptor_pool::DescriptorPoolLease, resource, vk_error,
};

const GROUP_SIZE: u32 = 64;
const PUSH_BYTES: u32 = 16;

/// Native TLAS input retained by Core only until its following build records.
#[derive(Clone)]
pub struct VulkanPackedTlas {
    pub(super) records: VulkanBuffer,
    pub(super) blas: Arc<[VulkanAcceleration]>,
    pub(super) id: PreparedInputId,
}

struct PackPipeline {
    device: ash::Device,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Drop for PackPipeline {
    fn drop(&mut self) {
        // SAFETY: the cache is cleared after all retained encoders retire
        // and before DeviceState destroys the native device.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// Per-device cache for the immutable private compute pipeline.
#[derive(Default)]
pub(crate) struct TlasPackCache(Mutex<Option<Arc<PackPipeline>>>);

impl TlasPackCache {
    fn get_or_create(&self, device: &VulkanDevice) -> Result<Arc<PackPipeline>> {
        let mut cached = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pipeline) = &*cached {
            return Ok(pipeline.clone());
        }
        let pipeline = Arc::new(create_pipeline(device)?);
        *cached = Some(pipeline.clone());
        Ok(pipeline)
    }

    /// Releases native objects while the logical device is still alive.
    pub(crate) fn clear(&self) {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
    }
}

/// Reports the private allocation, upload, and dispatch cost without recording.
pub(super) fn pack_cost(
    device: &VulkanDevice,
    count: u32,
    blas_count: u32,
) -> Result<api::GpuTlasPackCost> {
    if !device.0.ray_support.acceleration {
        return Err(Error::Unsupported("Vulkan acceleration structures"));
    }
    if !device.0.graphics_compute && device.0.compute_queue.is_none() {
        return Err(Error::Unsupported("Vulkan queue lacks compute capability"));
    }
    if count == 0 || u64::from(count) > device.0.ray_support.max_instance_count {
        return Err(Error::InvalidRange);
    }
    let bytes = u64::from(count)
        .checked_mul(api::GPU_TLAS_INSTANCE_BYTES)
        .ok_or(Error::InvalidRange)?;
    let address_upload_bytes = u64::from(blas_count)
        .checked_mul(8)
        .ok_or(Error::InvalidRange)?;
    let max_storage = device.0.max_storage_buffer_range;
    if bytes > max_storage || address_upload_bytes.max(8) > max_storage {
        return Err(Error::InvalidRange);
    }
    // Vulkan reports maxStorageBufferRange as a u32. At 64 bytes per
    // instance, even a padded last dispatch row keeps its indices in u32.
    let groups = count.div_ceil(GROUP_SIZE);
    let x = groups.min(device.0.max_compute_workgroups[0]);
    if x == 0 {
        return Err(Error::Unsupported("Vulkan compute workgroups"));
    }
    let y = groups.div_ceil(x);
    if y > device.0.max_compute_workgroups[1] {
        return Err(Error::InvalidRange);
    }
    Ok(api::GpuTlasPackCost {
        packed_bytes: bytes,
        address_upload_bytes,
        workgroups: [x, y, 1],
    })
}

/// Records one native conversion into private acceleration-build input storage.
pub(super) fn record(
    encoder: &mut VulkanEncoder,
    desc: &api::GpuTlasPackDesc<'_, Vulkan>,
) -> Result<VulkanPackedTlas> {
    super::acceleration::check_build_lane(encoder)?;
    let table_count = u32::try_from(desc.blas.len()).map_err(|_| Error::InvalidRange)?;
    let cost = pack_cost(&encoder.owner, desc.count, table_count)?;
    // SAFETY: Core checked the source's DeviceId; it is retained below.
    let source = unsafe { desc.records.native_ref() };
    if desc.offset % 16 != 0
        || desc
            .offset
            .checked_add(cost.packed_bytes)
            .is_none_or(|end| end > source.0.size)
        || !source.0.usage.contains(api::BufferUsage::STORAGE)
    {
        return Err(if source.0.usage.contains(api::BufferUsage::STORAGE) {
            Error::InvalidRange
        } else {
            Error::Unsupported("Vulkan GPU TLAS records require STORAGE usage")
        });
    }
    let storage_alignment = encoder.device.storage_buffer_alignment;
    let max_storage = encoder.device.max_storage_buffer_range;
    let source_offset = desc.offset / storage_alignment * storage_alignment;
    let source_range = desc
        .offset
        .checked_sub(source_offset)
        .and_then(|delta| delta.checked_add(cost.packed_bytes))
        .ok_or(Error::InvalidRange)?;
    if source_range > max_storage {
        return Err(Error::InvalidRange);
    }
    let base_words =
        u32::try_from((desc.offset - source_offset) / 4).map_err(|_| Error::InvalidRange)?;
    let mut blas = Vec::with_capacity(desc.blas.len());
    let mut owners = HashSet::new();
    let mut address_words = Vec::with_capacity(desc.blas.len().saturating_mul(2));
    for item in desc.blas {
        // SAFETY: Core checked same-device provenance for each typed handle.
        let item = unsafe { item.native_ref() };
        if item.0.top {
            return Err(Error::InvalidState);
        }
        let address = item.address();
        if address == 0 {
            return Err(Error::InvalidState);
        }
        address_words.extend_from_slice(&[
            (address & u64::from(u32::MAX)) as u32,
            (address >> 32) as u32,
        ]);
        if owners.insert(Arc::as_ptr(&item.0)) {
            blas.push(item.clone());
        }
    }
    let output = resource::create_graphics_compute_shared_buffer(
        &encoder.owner,
        &api::BufferDesc {
            label: None,
            size: cost.packed_bytes,
            usage: api::BufferUsage::STORAGE | api::BufferUsage::ACCEL_BUILD_INPUT,
            memory: api::MemoryClass::Device,
        },
    )?;
    // Descriptors require a valid nonzero buffer range even when the shader's
    // empty-table branch never reads this binding.
    let table = resource::create_graphics_compute_shared_buffer(
        &encoder.owner,
        &api::BufferDesc {
            label: None,
            size: cost.address_upload_bytes.max(8),
            usage: api::BufferUsage::STORAGE | api::BufferUsage::MAP_WRITE,
            memory: api::MemoryClass::Upload,
        },
    )?;
    if !address_words.is_empty() {
        let mut map = crate::backend::mapping::map(
            &encoder.owner,
            &table,
            0..cost.address_upload_bytes,
            api::MapMode::Write,
        )?;
        // SAFETY: the initialized u32 words are contiguous with no padding.
        let bytes = unsafe {
            std::slice::from_raw_parts(address_words.as_ptr().cast::<u8>(), address_words.len() * 4)
        };
        Vulkan::bytes_mut(&mut map).copy_from_slice(bytes);
        Vulkan::flush(&mut map, 0..cost.address_upload_bytes)?;
        drop(map);
    }
    let pipeline = encoder
        .device
        .tlas_pack_cache
        .get_or_create(&encoder.owner)?;
    let bindings = bind(
        encoder,
        &pipeline,
        source,
        source_offset,
        source_range,
        &table,
        &output,
    )?;
    let params = [base_words, desc.count, table_count, cost.workgroups[0]];
    // SAFETY: all native handles and the descriptor pool lease are retained by
    // this encoder. The shader bounds every logical and output record by count.
    unsafe {
        encoder.device.device.cmd_bind_pipeline(
            encoder.command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.pipeline,
        );
        encoder.device.device.cmd_bind_descriptor_sets(
            encoder.command,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout,
            0,
            &[bindings.set],
            &[],
        );
        encoder.device.device.cmd_push_constants(
            encoder.command,
            pipeline.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            std::slice::from_raw_parts(params.as_ptr().cast(), PUSH_BYTES as usize),
        );
        encoder.device.device.cmd_dispatch(
            encoder.command,
            cost.workgroups[0],
            cost.workgroups[1],
            cost.workgroups[2],
        );
    }
    let barrier = vk::BufferMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(output.0.buffer)
        .offset(0)
        .size(cost.packed_bytes);
    // SAFETY: this private output is written by the preceding dispatch and is
    // subsequently consumed by a native acceleration-structure build.
    unsafe {
        encoder.device.device.cmd_pipeline_barrier(
            encoder.command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::DependencyFlags::empty(),
            &[],
            &[barrier],
            &[],
        );
    }
    encoder
        .buffers
        .extend([source.clone(), table, output.clone()]);
    encoder.tlas_pack_bindings.push(bindings);
    Ok(VulkanPackedTlas {
        records: output,
        blas: blas.into(),
        id: PreparedInputId::new(),
    })
}

pub(crate) struct PackBindings {
    _pool: DescriptorPoolLease,
    set: vk::DescriptorSet,
}

fn bind(
    encoder: &VulkanEncoder,
    pipeline: &PackPipeline,
    source: &VulkanBuffer,
    source_offset: u64,
    source_range: u64,
    table: &VulkanBuffer,
    output: &VulkanBuffer,
) -> Result<PackBindings> {
    let pool = encoder
        .device
        .descriptor_pools
        .lease(&[vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 3,
        }])?;
    let layouts = [pipeline.set_layout];
    // SAFETY: the lease provides capacity for one set with these bindings.
    let set = unsafe {
        encoder.device.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool.pool())
                .set_layouts(&layouts),
        )
    }
    .map_err(vk_error)?[0];
    let infos = [
        vk::DescriptorBufferInfo::default()
            .buffer(source.0.buffer)
            .offset(source_offset)
            .range(source_range),
        vk::DescriptorBufferInfo::default()
            .buffer(table.0.buffer)
            .offset(0)
            .range(table.0.size),
        vk::DescriptorBufferInfo::default()
            .buffer(output.0.buffer)
            .offset(0)
            .range(output.0.size),
    ];
    let writes = infos
        .each_ref()
        .into_iter()
        .enumerate()
        .map(|(binding, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(info))
        })
        .collect::<Vec<_>>();
    // SAFETY: the unpublished set and buffer descriptors are live here.
    unsafe { encoder.device.device.update_descriptor_sets(&writes, &[]) };
    Ok(PackBindings { _pool: pool, set })
}

fn create_pipeline(device: &VulkanDevice) -> Result<PackPipeline> {
    let words = shader_words()?;
    let native = device.0.device.clone();
    let entries = [0, 1, 2].map(|binding| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(binding)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    });
    // SAFETY: the live device and immutable descriptor entries are valid.
    let set_layout = unsafe {
        native.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&entries),
            None,
        )
    }
    .map_err(vk_error)?;
    let range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(PUSH_BYTES);
    let layouts = [set_layout];
    // SAFETY: the set layout is live and the push range covers four u32s.
    let layout = match unsafe {
        native.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(std::slice::from_ref(&range)),
            None,
        )
    } {
        Ok(layout) => layout,
        Err(error) => {
            // SAFETY: the unpublished set layout has no other owner or users.
            unsafe { native.destroy_descriptor_set_layout(set_layout, None) };
            return Err(vk_error(error));
        }
    };
    // SAFETY: validated SPIR-V words are live throughout shader creation.
    let module = match unsafe {
        native.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    } {
        Ok(module) => module,
        Err(error) => {
            // SAFETY: neither of the unpublished layouts has been submitted.
            unsafe {
                native.destroy_pipeline_layout(layout, None);
                native.destroy_descriptor_set_layout(set_layout, None);
            }
            return Err(vk_error(error));
        }
    };
    let entry = CString::new("main").expect("literal has no NUL");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    // SAFETY: the module, entry name and layout are live through creation.
    let created = unsafe {
        native.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)],
            None,
        )
    };
    // SAFETY: pipeline creation has returned and the module had no other users.
    unsafe { native.destroy_shader_module(module, None) };
    let pipeline = match created {
        Ok(mut pipelines) => pipelines.pop().expect("one Vulkan pipeline was requested"),
        Err((pipelines, error)) => {
            for pipeline in pipelines {
                if pipeline != vk::Pipeline::null() {
                    // SAFETY: partially created pipelines were never published.
                    unsafe { native.destroy_pipeline(pipeline, None) };
                }
            }
            // SAFETY: both layouts are still private and no pipeline uses them.
            unsafe {
                native.destroy_pipeline_layout(layout, None);
                native.destroy_descriptor_set_layout(set_layout, None);
            }
            return Err(vk_error(error));
        }
    };
    Ok(PackPipeline {
        device: native,
        set_layout,
        layout,
        pipeline,
    })
}

fn shader_words() -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(SHADER)
        .map_err(|error| Error::Shader(error.emit_to_string(SHADER)))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::PUSH_CONSTANT,
    )
    .validate(&module)
    .map_err(|error| Error::Shader(error.emit_to_string(SHADER)))?;
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    naga::back::spv::write_vec(
        &module,
        &info,
        &options,
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: "main".into(),
        }),
    )
    .map_err(|error| Error::Shader(error.to_string()))
}

const SHADER: &str = r#"
struct Params { base_words: u32, count: u32, table_count: u32, groups_x: u32, }
var<push_constant> p: Params;
@group(0) @binding(0) var<storage, read> logical: array<u32>;
@group(0) @binding(1) var<storage, read> addresses: array<u32>;
@group(0) @binding(2) var<storage, read_write> native: array<u32>;
fn finite4(value: vec4<u32>) -> bool { return all((value & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u)); }
fn invertible(row0: vec4<u32>, row1: vec4<u32>, row2: vec4<u32>) -> bool {
  let a = bitcast<vec3<f32>>(row0.xyz);
  let b = bitcast<vec3<f32>>(row1.xyz);
  let c = bitcast<vec3<f32>>(row2.xyz);
  let sa = max(abs(a.x), max(abs(a.y), abs(a.z)));
  let sb = max(abs(b.x), max(abs(b.y), abs(b.z)));
  let sc = max(abs(c.x), max(abs(c.y), abs(c.z)));
  if (sa == 0.0 || sb == 0.0 || sc == 0.0) { return false; }
  let determinant = determinant(mat3x3<f32>(a / sa, b / sb, c / sc));
  let bits = bitcast<u32>(determinant);
  return (bits & 0x7f800000u) != 0x7f800000u && determinant != 0.0;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let index = (group.y * p.groups_x + group.x) * 64u + lane;
  if (index >= p.count) { return; }
  let base = p.base_words + 16u * index;
  var row0 = vec4<u32>(logical[base], logical[base + 1u], logical[base + 2u], logical[base + 3u]);
  var row1 = vec4<u32>(logical[base + 4u], logical[base + 5u], logical[base + 6u], logical[base + 7u]);
  var row2 = vec4<u32>(logical[base + 8u], logical[base + 9u], logical[base + 10u], logical[base + 11u]);
  var tail = vec4<u32>(logical[base + 12u], logical[base + 13u], logical[base + 14u], logical[base + 15u]);
  let flags = tail.y >> 24u;
  let valid = tail.z < p.table_count && tail.w == 0u && (flags & ~15u) == 0u && (flags & 12u) != 12u && finite4(row0) && finite4(row1) && finite4(row2) && invertible(row0, row1, row2);
  if (valid) {
    let address = 2u * tail.z;
    tail.z = addresses[address]; tail.w = addresses[address + 1u];
  } else {
    row0 = vec4<u32>(0x3f800000u, 0u, 0u, 0u);
    row1 = vec4<u32>(0u, 0x3f800000u, 0u, 0u);
    row2 = vec4<u32>(0u, 0u, 0x3f800000u, 0u);
    if (p.table_count != 0u) { tail = vec4<u32>(0u, 0u, addresses[0], addresses[1]); }
    else { tail = vec4<u32>(0u); }
  }
  let output = 16u * index;
  native[output] = row0.x; native[output + 1u] = row0.y; native[output + 2u] = row0.z; native[output + 3u] = row0.w;
  native[output + 4u] = row1.x; native[output + 5u] = row1.y; native[output + 6u] = row1.z; native[output + 7u] = row1.w;
  native[output + 8u] = row2.x; native[output + 9u] = row2.y; native[output + 10u] = row2.z; native[output + 11u] = row2.w;
  native[output + 12u] = tail.x; native[output + 13u] = tail.y; native[output + 14u] = tail.z; native[output + 15u] = tail.w;
}
"#;
