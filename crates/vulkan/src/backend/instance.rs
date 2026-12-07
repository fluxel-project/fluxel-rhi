//! Vulkan adapter discovery and logical-device opening.
//!
//! This module owns feature negotiation and creates the exposed graphics and
//! optional compute queues.
//! It reports facts to Core but does not schedule work; command submission and
//! resource lifetime remain in their dedicated backend modules.

use super::*;
use fluxel_rhi_core::api::WaitRoute;

pub(super) fn physical_adapter(instance: &InstanceState, ordinal: u64) -> Result<vk::PhysicalDevice> {
    // SAFETY: the retained instance owns the physical device handles.
    let physical = unsafe { instance.instance.enumerate_physical_devices() }.map_err(vk_error)?;
    usize::try_from(ordinal)
        .ok()
        .and_then(|ordinal| physical.get(ordinal).copied())
        .ok_or(Error::Unsupported("the requested Vulkan adapter"))
}

pub(super) fn graphics_family(instance: &InstanceState, physical: vk::PhysicalDevice) -> Option<u32> {
    // SAFETY: the selected physical device was enumerated by this instance.
    unsafe { instance.instance.get_physical_device_queue_family_properties(physical) }
        .iter()
        .position(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map(|index| index as u32)
}

fn shader_atomic_float_extension_required(routes: [bool; 6]) -> bool {
    routes.into_iter().any(|enabled| enabled)
}

#[cfg(test)]
#[path = "../tests/backend/atomic_float_extension.rs"]
mod atomic_float_extension_tests;

impl InstanceBackend for Vulkan {
    type NativeInstance = VulkanInstance;
    type OpenFuture<'a> = Ready<Result<(VulkanDevice, DeviceCapabilities)>>;

    fn enumerate(instance: &VulkanInstance, scope: InstanceId) -> Result<Vec<AdapterInfo>> {
        // SAFETY: InstanceState retains the live Vulkan instance for the whole
        // call; returned physical-device handles are consumed immediately.
        let physical = unsafe { instance.0.instance.enumerate_physical_devices() }
            .map_err(|error| Error::Backend(format!("Vulkan adapter enumeration: {error:?}")))?;
        let adapters = physical
            .into_iter()
            .enumerate()
            .filter_map(|(ordinal, physical)| {
                // SAFETY: `physical` came from this still-live instance and
                // the driver writes an ash-owned result vector.
                let families = unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_queue_family_properties(physical)
                };
                families
                    .iter()
                    .any(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                    .then(|| {
                        // SAFETY: `physical` belongs to this live instance.
                        let properties =
                            unsafe { instance.0.instance.get_physical_device_properties(physical) };
                        // SAFETY: Vulkan guarantees a NUL-terminated device
                        // name inside `PhysicalDeviceProperties`.
                        let name =
                            unsafe { std::ffi::CStr::from_ptr(properties.device_name.as_ptr()) }
                                .to_string_lossy()
                                .into_owned();
                        AdapterInfo {
                            id: AdapterId {
                                instance: scope,
                                ordinal: ordinal as u64,
                            },
                            name,
                        }
                    })
            })
            .collect();
        Ok(adapters)
    }

    fn open<'a>(
        instance: &'a VulkanInstance,
        device: DeviceId,
        request: &'a DeviceRequest,
    ) -> Self::OpenFuture<'a> {
        ready((|| {
            let physical = physical_adapter(&instance.0, request.adapter.ordinal)?;
            let family = graphics_family(&instance.0, physical)
                .ok_or(Error::Unsupported("a Vulkan graphics queue"))?;
            let ray_support = super::ray::probe::probe(&instance.0.instance, physical)?;
            // SAFETY: extension enumeration and feature/property queries use the selected physical device.
            let device_extensions = unsafe {
                instance
                    .0
                    .instance
                    .enumerate_device_extension_properties(physical)
            }
            .map_err(|error| {
                Error::Backend(format!("Vulkan device extension enumeration: {error:?}"))
            })?;
            let mesh_extension = device_extensions.iter().any(|e| unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) } == ash::ext::mesh_shader::NAME);
            let conservative_rasterization = device_extensions.iter().any(|e| {
                // SAFETY: Vulkan extension names are fixed NUL-terminated arrays.
                (unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) })
                    == ash::ext::conservative_rasterization::NAME
            });
            let has_maintenance5 = device_extensions.iter().any(|extension| {
                // SAFETY: the driver supplies NUL-terminated extension names.
                (unsafe { std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) })
                    == ash::khr::maintenance5::NAME
            });
            let mut maintenance5_features = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
            if has_maintenance5 {
                let mut features =
                    vk::PhysicalDeviceFeatures2::default().push_next(&mut maintenance5_features);
                // SAFETY: all query nodes remain live for this synchronous call.
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_features2(physical, &mut features)
                };
            }
            let maintenance5 = has_maintenance5 && maintenance5_features.maintenance5 == vk::TRUE;
            #[cfg(windows)]
            let external_names = (
                ash::khr::external_memory_win32::NAME,
                ash::khr::external_semaphore_win32::NAME,
            );
            #[cfg(not(windows))]
            let external_names = (
                ash::khr::external_memory_fd::NAME,
                ash::khr::external_semaphore_fd::NAME,
            );
            let has_extension = |name: &std::ffi::CStr| {
                device_extensions.iter().any(|extension| {
                    // SAFETY: Vulkan guarantees NUL termination for extension names.
                    (unsafe { std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()) }) == name
                })
            };
            let external_memory_handles = has_extension(external_names.0);
            let external_semaphore_handles = has_extension(external_names.1);
            let memory_budget = has_extension(ash::ext::memory_budget::NAME);
            let shader_barycentrics_khr =
                has_extension(ash::khr::fragment_shader_barycentric::NAME);
            let shader_barycentrics_nv = has_extension(ash::nv::fragment_shader_barycentric::NAME);
            let shader_barycentrics_amd =
                has_extension(ash::amd::shader_explicit_vertex_parameter::NAME);
            let shader_atomic_float = has_extension(ash::ext::shader_atomic_float::NAME);
            let shader_atomic_float2 = has_extension(ash::ext::shader_atomic_float2::NAME);
            let shader_image_atomic_int64 =
                has_extension(ash::ext::shader_image_atomic_int64::NAME);
            let mut available_image_atomic_int64 =
                vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
            if shader_image_atomic_int64 {
                let mut features = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut available_image_atomic_int64);
                // SAFETY: the extension feature node lives for this synchronous query.
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_features2(physical, &mut features)
                };
            }
            let image_r64uint_atomic_format = unsafe {
                instance
                    .0
                    .instance
                    .get_physical_device_format_properties(physical, vk::Format::R64_UINT)
            }
            .optimal_tiling_features
            .contains(
                vk::FormatFeatureFlags::STORAGE_IMAGE
                    | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC,
            );
            let cooperative_matrix_extension = has_extension(ash::khr::cooperative_matrix::NAME);
            let mut available_atomic_float =
                vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
            let mut available_atomic_float2 =
                vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT::default();
            if shader_atomic_float || shader_atomic_float2 {
                let mut features = vk::PhysicalDeviceFeatures2::default();
                if shader_atomic_float {
                    features = features.push_next(&mut available_atomic_float);
                }
                if shader_atomic_float2 {
                    features = features.push_next(&mut available_atomic_float2);
                }
                // SAFETY: the optional atomic-float feature node remains live
                // during this synchronous query for the selected physical device.
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_features2(physical, &mut features)
                };
            }
            let shader_float32_atomic_buffer_add = shader_atomic_float
                && available_atomic_float.shader_buffer_float32_atomic_add == vk::TRUE;
            let shader_float32_atomic_workgroup_add = shader_atomic_float
                && available_atomic_float.shader_shared_float32_atomic_add == vk::TRUE;
            let shader_float32_atomic_buffer_min = shader_atomic_float2
                && available_atomic_float2.shader_buffer_float32_atomic_min_max == vk::TRUE;
            let shader_float32_atomic_buffer_max = shader_float32_atomic_buffer_min;
            let shader_float32_atomic_workgroup_min = shader_atomic_float2
                && available_atomic_float2.shader_shared_float32_atomic_min_max == vk::TRUE;
            let shader_float32_atomic_workgroup_max = shader_float32_atomic_workgroup_min;
            let mut available_cooperative_matrix =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            if cooperative_matrix_extension {
                let mut features = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut available_cooperative_matrix);
                // SAFETY: the optional feature node lives through this query.
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_features2(physical, &mut features)
                };
            }
            let cooperative_matrix_enabled = cooperative_matrix_extension
                && available_cooperative_matrix.cooperative_matrix == vk::TRUE;
            let cooperative_matrix_configurations = if cooperative_matrix_enabled {
                query_cooperative_matrix_configurations(instance, physical)?
            } else {
                Vec::new()
            };
            let mut available_barycentric_features =
                vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
            if shader_barycentrics_khr || shader_barycentrics_nv {
                let mut features = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut available_barycentric_features);
                // SAFETY: the aliased KHR/NV feature node remains live for
                // this synchronous query on the selected physical device.
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_features2(physical, &mut features)
                };
            }
            let enabled_barycentric_feature =
                available_barycentric_features.fragment_shader_barycentric == vk::TRUE;
            #[cfg(windows)]
            let semaphore_handle = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32;
            #[cfg(not(windows))]
            let semaphore_handle = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;
            let mut external_semaphore_properties = vk::ExternalSemaphoreProperties::default();
            if external_semaphore_handles {
                // SAFETY: the physical device and output storage are live; the
                // selected handle type belongs to this platform's extension.
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_external_semaphore_properties(
                            physical,
                            &vk::PhysicalDeviceExternalSemaphoreInfo::default()
                                .handle_type(semaphore_handle),
                            &mut external_semaphore_properties,
                        );
                }
            }
            let external_interop = external_memory_handles
                && external_semaphore_handles
                && external_semaphore_properties
                    .external_semaphore_features
                    .contains(
                        vk::ExternalSemaphoreFeatureFlags::IMPORTABLE
                            | vk::ExternalSemaphoreFeatureFlags::EXPORTABLE,
                    );
            let mut mesh_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
            if mesh_extension {
                let mut features =
                    vk::PhysicalDeviceFeatures2::default().push_next(&mut mesh_features);
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_features2(physical, &mut features);
                }
            }
            let mesh_available = mesh_extension && mesh_features.mesh_shader == vk::TRUE;
            let task_available = mesh_available && mesh_features.task_shader == vk::TRUE;
            let mesh_multiview_available =
                mesh_available && mesh_features.multiview_mesh_shader == vk::TRUE;
            let mut mesh_properties = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
            if mesh_available {
                let mut properties =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut mesh_properties);
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_properties2(physical, &mut properties);
                }
            }
            let (
                dynamic_rendering,
                shader_clip_distance,
                multi_draw_indirect,
                sampler_anisotropy,
                multiview,
                max_multiview_views,
                pipeline_statistics,
                draw_indirect_count,
                timeline_semaphore,
                sparse_features,
            ) = {
                let mut available13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut available12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut available_multiview = vk::PhysicalDeviceMultiviewFeatures::default();
                let mut available = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut available13)
                    .push_next(&mut available12)
                    .push_next(&mut available_multiview);
                // SAFETY: all pNext nodes are stack-owned for this call and
                // chained by ash with the correct Vulkan structure types.
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_features2(physical, &mut available)
                };
                let core_features = available.features;
                let shader_clip_distance = core_features.shader_clip_distance == vk::TRUE;
                let multi_draw_indirect = core_features.multi_draw_indirect == vk::TRUE;
                let sampler_anisotropy = core_features.sampler_anisotropy == vk::TRUE;
                let dynamic_rendering = available13.dynamic_rendering == vk::TRUE;
                let multiview = available_multiview.multiview == vk::TRUE;
                let mut multiview_properties = vk::PhysicalDeviceMultiviewProperties::default();
                let mut properties =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut multiview_properties);
                // SAFETY: `properties` and its pNext output node are valid,
                // mutable storage until the query returns.
                unsafe {
                    instance
                        .0
                        .instance
                        .get_physical_device_properties2(physical, &mut properties)
                };
                let max_multiview_views = multiview_properties.max_multiview_view_count;
                let pipeline_statistics = core_features.pipeline_statistics_query == vk::TRUE;
                let draw_indirect_count = available12.draw_indirect_count == vk::TRUE;
                let timeline_semaphore = available12.timeline_semaphore == vk::TRUE;
                (
                    dynamic_rendering,
                    shader_clip_distance,
                    multi_draw_indirect,
                    sampler_anisotropy,
                    multiview,
                    max_multiview_views,
                    pipeline_statistics,
                    draw_indirect_count,
                    timeline_semaphore,
                    core_features.sparse_binding == vk::TRUE
                        && (core_features.sparse_residency_image2_d == vk::TRUE
                            || core_features.sparse_residency_image3_d == vk::TRUE),
                )
            };
            let mut enabled11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut enabled12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut enabled13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut supported = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut enabled11)
                .push_next(&mut enabled12)
                .push_next(&mut enabled13);
            // SAFETY: each output node is live until the synchronous query returns.
            unsafe {
                instance
                    .0
                    .instance
                    .get_physical_device_features2(physical, &mut supported)
            };
            // Enable the supported base feature set so resource and shader
            // admission checks reflect the actual logical-device capabilities.
            let enabled_features = supported.features;
            let shader_int64_atomic_buffer_add = enabled_features.shader_int64 == vk::TRUE
                && enabled12.shader_buffer_int64_atomics == vk::TRUE;
            let shader_int64_atomic_image_r64uint_add = shader_image_atomic_int64
                && available_image_atomic_int64.shader_image_int64_atomics == vk::TRUE
                && enabled_features.shader_int64 == vk::TRUE
                && image_r64uint_atomic_format;
            let shader_int64_atomic_image_r64uint_umin = shader_int64_atomic_image_r64uint_add;
            let shader_int64_atomic_image_r64uint_umax = shader_int64_atomic_image_r64uint_add;
            let shader_int64_atomic_buffer_min = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_buffer_max = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_buffer_umin = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_buffer_umax = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_buffer_xor = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_buffer_compare_exchange = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_buffer_exchange = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_buffer_and = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_buffer_or = shader_int64_atomic_buffer_add;
            let shader_int64_atomic_workgroup_add = enabled_features.shader_int64 == vk::TRUE
                && enabled12.shader_shared_int64_atomics == vk::TRUE;
            let shader_int64_atomic_workgroup_min = shader_int64_atomic_workgroup_add;
            let shader_int64_atomic_workgroup_max = shader_int64_atomic_workgroup_add;
            let shader_int64_atomic_workgroup_xor = shader_int64_atomic_workgroup_add;
            let shader_int64_atomic_workgroup_and = shader_int64_atomic_workgroup_add;
            let shader_int64_atomic_workgroup_or = shader_int64_atomic_workgroup_add;
            let shader_int64_atomic_workgroup_umin = shader_int64_atomic_workgroup_add;
            let shader_int64_atomic_workgroup_umax = shader_int64_atomic_workgroup_add;
            let shader_int64_atomic_workgroup_exchange = shader_int64_atomic_workgroup_add;
            let shader_int64_atomic_workgroup_compare_exchange = shader_int64_atomic_workgroup_add;
            let mut subgroup = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut maintenance4_properties = vk::PhysicalDeviceMaintenance4Properties::default();
            let mut core11_properties = vk::PhysicalDeviceVulkan11Properties::default();
            let mut subgroup_properties = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut subgroup)
                .push_next(&mut maintenance4_properties)
                .push_next(&mut core11_properties);
            // SAFETY: physical belongs to this instance and the output chain is valid.
            unsafe {
                instance
                    .0
                    .instance
                    .get_physical_device_properties2(physical, &mut subgroup_properties)
            };
            if !dynamic_rendering {
                return Err(Error::Unsupported("Vulkan dynamic rendering"));
            }
            // SAFETY: this physical device belongs to the retained instance.
            let family_properties = unsafe {
                instance
                    .0
                    .instance
                    .get_physical_device_queue_family_properties(physical)
            };
            let family_info = family_properties[family as usize];
            let graphics_compute = family_info.queue_flags.contains(vk::QueueFlags::COMPUTE);
            let separate_compute_family = family_properties
                .iter()
                .enumerate()
                .filter(|(index, properties)| {
                    *index != family as usize
                        && properties.queue_count > 0
                        && properties.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })
                .min_by_key(|(_, properties)| {
                    properties.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                })
                .map(|(index, _)| index as u32);
            let compute_family = separate_compute_family.unwrap_or(family);
            let compute_info = family_properties[compute_family as usize];
            let has_compute_queue = (separate_compute_family.is_some()
                || (family_info.queue_count >= 2 && graphics_compute))
                && timeline_semaphore;
            let ray_pipeline = ray_support.pipeline
                && ray_support.acceleration
                && (graphics_compute || has_compute_queue);
            let sparse_queues = super::queue_support::sparse_queues(
                sparse_features,
                family_info.queue_flags,
                has_compute_queue.then_some(compute_info.queue_flags),
            );
            let sparse_image = sparse_queues.images_available;
            let priorities = if has_compute_queue && compute_family == family {
                vec![1.0_f32, 1.0]
            } else {
                vec![1.0_f32]
            };
            let queue = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities);
            let compute_priorities = [1.0_f32];
            let mut queues = vec![queue];
            if has_compute_queue && compute_family != family {
                queues.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(compute_family)
                        .queue_priorities(&compute_priorities),
                );
            }
            let mut extensions = vec![ash::khr::swapchain::NAME.as_ptr()];
            extensions.extend(ray_support.extensions());
            if mesh_available {
                extensions.push(ash::ext::mesh_shader::NAME.as_ptr());
            }
            if conservative_rasterization {
                extensions.push(ash::ext::conservative_rasterization::NAME.as_ptr());
            }
            if maintenance5 {
                extensions.push(ash::khr::maintenance5::NAME.as_ptr());
            }
            if memory_budget {
                extensions.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            if enabled_barycentric_feature && shader_barycentrics_khr {
                extensions.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr());
            }
            if enabled_barycentric_feature && shader_barycentrics_nv {
                extensions.push(ash::nv::fragment_shader_barycentric::NAME.as_ptr());
            }
            if shader_barycentrics_amd {
                extensions.push(ash::amd::shader_explicit_vertex_parameter::NAME.as_ptr());
            }
            if shader_atomic_float_extension_required([
                shader_float32_atomic_buffer_add,
                shader_float32_atomic_workgroup_add,
                shader_float32_atomic_buffer_min,
                shader_float32_atomic_buffer_max,
                shader_float32_atomic_workgroup_min,
                shader_float32_atomic_workgroup_max,
            ]) {
                extensions.push(ash::ext::shader_atomic_float::NAME.as_ptr());
            }
            if shader_float32_atomic_buffer_min
                || shader_float32_atomic_buffer_max
                || shader_float32_atomic_workgroup_min
                || shader_float32_atomic_workgroup_max
            {
                extensions.push(ash::ext::shader_atomic_float2::NAME.as_ptr());
            }
            if shader_int64_atomic_image_r64uint_add
                || shader_int64_atomic_image_r64uint_umin
                || shader_int64_atomic_image_r64uint_umax
            {
                extensions.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr());
            }
            if cooperative_matrix_enabled {
                extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }
            if external_memory_handles {
                extensions.push(external_names.0.as_ptr());
            }
            if external_semaphore_handles {
                extensions.push(external_names.1.as_ptr());
            }
            let mut vulkan11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(enabled11.storage_buffer16_bit_access == vk::TRUE)
                .uniform_and_storage_buffer16_bit_access(
                    enabled11.uniform_and_storage_buffer16_bit_access == vk::TRUE,
                )
                .storage_push_constant16(enabled11.storage_push_constant16 == vk::TRUE)
                .storage_input_output16(enabled11.storage_input_output16 == vk::TRUE)
                .multiview(multiview)
                .shader_draw_parameters(enabled11.shader_draw_parameters == vk::TRUE);
            let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .maintenance4(enabled13.maintenance4 == vk::TRUE)
                .texture_compression_astc_hdr(enabled13.texture_compression_astc_hdr == vk::TRUE)
                .subgroup_size_control(enabled13.subgroup_size_control == vk::TRUE)
                .compute_full_subgroups(enabled13.compute_full_subgroups == vk::TRUE);
            let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default()
                .storage_buffer8_bit_access(enabled12.storage_buffer8_bit_access == vk::TRUE)
                .uniform_and_storage_buffer8_bit_access(
                    enabled12.uniform_and_storage_buffer8_bit_access == vk::TRUE,
                )
                .storage_push_constant8(enabled12.storage_push_constant8 == vk::TRUE)
                .shader_float16(enabled12.shader_float16 == vk::TRUE)
                .shader_int8(enabled12.shader_int8 == vk::TRUE)
                .shader_buffer_int64_atomics(
                    shader_int64_atomic_buffer_add
                        || shader_int64_atomic_buffer_min
                        || shader_int64_atomic_buffer_max
                        || shader_int64_atomic_buffer_umin
                        || shader_int64_atomic_buffer_umax
                        || shader_int64_atomic_buffer_xor
                        || shader_int64_atomic_buffer_compare_exchange
                        || shader_int64_atomic_buffer_exchange
                        || shader_int64_atomic_buffer_and
                        || shader_int64_atomic_buffer_or,
                )
                .shader_shared_int64_atomics(
                    shader_int64_atomic_workgroup_add
                        || shader_int64_atomic_workgroup_min
                        || shader_int64_atomic_workgroup_max
                        || shader_int64_atomic_workgroup_xor
                        || shader_int64_atomic_workgroup_and
                        || shader_int64_atomic_workgroup_or
                        || shader_int64_atomic_workgroup_umin
                        || shader_int64_atomic_workgroup_umax
                        || shader_int64_atomic_workgroup_exchange
                        || shader_int64_atomic_workgroup_compare_exchange,
                )
                .runtime_descriptor_array(enabled12.runtime_descriptor_array == vk::TRUE)
                .descriptor_binding_variable_descriptor_count(
                    enabled12.descriptor_binding_variable_descriptor_count == vk::TRUE,
                )
                .descriptor_binding_partially_bound(
                    enabled12.descriptor_binding_partially_bound == vk::TRUE,
                )
                .shader_uniform_buffer_array_non_uniform_indexing(
                    enabled12.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE,
                )
                .shader_sampled_image_array_non_uniform_indexing(
                    enabled12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE,
                )
                .shader_storage_buffer_array_non_uniform_indexing(
                    enabled12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE,
                )
                .shader_storage_image_array_non_uniform_indexing(
                    enabled12.shader_storage_image_array_non_uniform_indexing == vk::TRUE,
                )
                .separate_depth_stencil_layouts(
                    enabled12.separate_depth_stencil_layouts == vk::TRUE,
                )
                .shader_subgroup_extended_types(
                    enabled12.shader_subgroup_extended_types == vk::TRUE,
                )
                .draw_indirect_count(draw_indirect_count)
                .timeline_semaphore(timeline_semaphore)
                .vulkan_memory_model(enabled12.vulkan_memory_model == vk::TRUE)
                .vulkan_memory_model_device_scope(
                    enabled12.vulkan_memory_model_device_scope == vk::TRUE,
                )
                .buffer_device_address(ray_support.acceleration);
            let mut mesh_enable = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
                .mesh_shader(mesh_available)
                .task_shader(task_available)
                .multiview_mesh_shader(mesh_multiview_available && multiview);
            let mut accel_enable = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(ray_support.acceleration);
            let mut ray_pipeline_enable =
                vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
                    .ray_tracing_pipeline(ray_support.pipeline);
            let mut ray_query_enable =
                vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(ray_support.query);
            let mut barycentric_enable =
                vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
                    .fragment_shader_barycentric(enabled_barycentric_feature);
            let mut atomic_float_enable = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
                .shader_buffer_float32_atomic_add(shader_float32_atomic_buffer_add)
                .shader_shared_float32_atomic_add(shader_float32_atomic_workgroup_add);
            let mut atomic_float2_enable =
                vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT::default()
                    .shader_buffer_float32_atomic_min_max(
                        shader_float32_atomic_buffer_min || shader_float32_atomic_buffer_max,
                    )
                    .shader_shared_float32_atomic_min_max(
                        shader_float32_atomic_workgroup_min || shader_float32_atomic_workgroup_max,
                    );
            let mut image_atomic_int64_enable =
                vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
                    .shader_image_int64_atomics(
                        shader_int64_atomic_image_r64uint_add
                            || shader_int64_atomic_image_r64uint_umin
                            || shader_int64_atomic_image_r64uint_umax,
                    );
            let mut cooperative_matrix_enable =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
                    .cooperative_matrix(cooperative_matrix_enabled);
            let mut create = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&extensions)
                .enabled_features(&enabled_features)
                .push_next(&mut vulkan13)
                .push_next(&mut vulkan12)
                .push_next(&mut vulkan11);
            if mesh_available {
                create = create.push_next(&mut mesh_enable);
            }
            if maintenance5 {
                create = create.push_next(&mut maintenance5_features);
            }
            if ray_support.acceleration {
                create = create.push_next(&mut accel_enable);
            }
            if ray_support.pipeline {
                create = create.push_next(&mut ray_pipeline_enable);
            }
            if ray_support.query {
                create = create.push_next(&mut ray_query_enable);
            }
            if (shader_barycentrics_khr || shader_barycentrics_nv) && enabled_barycentric_feature {
                create = create.push_next(&mut barycentric_enable);
            }
            if shader_float32_atomic_buffer_add
                || shader_float32_atomic_workgroup_add
                || shader_float32_atomic_buffer_min
                || shader_float32_atomic_buffer_max
                || shader_float32_atomic_workgroup_min
                || shader_float32_atomic_workgroup_max
            {
                create = create.push_next(&mut atomic_float_enable);
            }
            if shader_float32_atomic_buffer_min
                || shader_float32_atomic_buffer_max
                || shader_float32_atomic_workgroup_min
                || shader_float32_atomic_workgroup_max
            {
                create = create.push_next(&mut atomic_float2_enable);
            }
            if shader_int64_atomic_image_r64uint_add
                || shader_int64_atomic_image_r64uint_umin
                || shader_int64_atomic_image_r64uint_umax
            {
                create = create.push_next(&mut image_atomic_int64_enable);
            }
            if cooperative_matrix_enabled {
                create = create.push_next(&mut cooperative_matrix_enable);
            }
            // SAFETY: every pNext node and pointer in `create` is retained on
            // this stack for the call; `physical` belongs to the instance.
            let native = unsafe { instance.0.instance.create_device(physical, &create, None) }
                .map_err(|error| Error::Backend(format!("Vulkan create_device: {error:?}")))?;
            let debug_utils = if instance.0.debug_utils_enabled
                && [
                    c"vkCmdBeginDebugUtilsLabelEXT",
                    c"vkCmdEndDebugUtilsLabelEXT",
                    c"vkCmdInsertDebugUtilsLabelEXT",
                ]
                .into_iter()
                .all(|name| unsafe {
                    instance
                        .0
                        .instance
                        .get_device_proc_addr(native.handle(), name.as_ptr())
                        .is_some()
                }) {
                Some(ash::ext::debug_utils::Device::new(
                    &instance.0.instance,
                    &native,
                ))
            } else {
                None
            };
            let debug_markers = debug_utils.is_some();
            // SAFETY: device creation requested queue 0 from this family.
            let mesh = mesh_available.then(|| {
                super::mesh::MeshDevice::new(
                    &instance.0.instance,
                    &native,
                    task_available,
                    &mesh_properties,
                )
            });
            let ray_loaders =
                super::ray::probe::RayLoaders::new(&instance.0.instance, &native, ray_support);
            let graphics_queue = unsafe { native.get_device_queue(family, 0) };
            // SAFETY: queue 1 was requested exactly when this branch is taken.
            let compute_queue = has_compute_queue.then(|| unsafe {
                native.get_device_queue(compute_family, u32::from(compute_family == family))
            });
            // SAFETY: physical device and instance are still live.
            let properties =
                unsafe { instance.0.instance.get_physical_device_properties(physical) };
            let limits = properties.limits;
            let queue_timelines = if timeline_semaphore {
                match super::submit::queue_timeline::RawQueueTimeline::new_pair(&native) {
                    Ok(timelines) => Some(timelines),
                    Err(error) => {
                        // SAFETY: device creation succeeded but no child state
                        // has escaped; unwind this otherwise unowned device.
                        unsafe { native.destroy_device(None) };
                        return Err(error);
                    }
                }
            } else {
                None
            };
            // SAFETY: the queried format and physical device belong to this
            // still-live instance; the driver returns plain copied properties.
            let rgba8_features = unsafe {
                instance
                    .0
                    .instance
                    .get_physical_device_format_properties(physical, vk::Format::R8G8B8A8_UNORM)
            }
            .optimal_tiling_features;
            let (native, caps) = (
                VulkanDevice(Arc::new(DeviceState {
                    upload_pool: super::upload::UploadPool::default(),
                    upload_copy_offset_alignment: limits
                        .optimal_buffer_copy_offset_alignment
                        .max(4)
                        .next_power_of_two(),
                    readback_pool: super::readback::ReadbackPool::default(),
                    default_resource_pool: super::memory::DefaultResourcePool::new(
                        native.clone(),
                        unsafe {
                            instance
                                .0
                                .instance
                                .get_physical_device_memory_properties(physical)
                        },
                        instance.0.instance.clone(),
                        physical,
                        memory_budget,
                        limits.non_coherent_atom_size,
                    ),
                    command_pools: super::command_pool::CommandPoolCache::new(&native),
                    descriptor_pools: super::pipeline::descriptor_pool::DescriptorPoolCache::new(
                        &native,
                    ),
                    features: enabled_features,
                    shader_draw_index: enabled11.shader_draw_parameters == vk::TRUE,
                    shader_barycentrics_khr: shader_barycentrics_khr && enabled_barycentric_feature,
                    shader_barycentrics_nv: shader_barycentrics_nv && enabled_barycentric_feature,
                    shader_barycentrics_amd,
                    shader_float32_atomic_buffer_add,
                    shader_float32_atomic_workgroup_add,
                    shader_float32_atomic_workgroup_min,
                    shader_float32_atomic_workgroup_max,
                    shader_float32_atomic_buffer_min,
                    shader_float32_atomic_buffer_max,
                    shader_int64_atomic_buffer_add,
                    shader_int64_atomic_buffer_min,
                    shader_int64_atomic_buffer_max,
                    shader_int64_atomic_buffer_umin,
                    shader_int64_atomic_buffer_umax,
                    shader_int64_atomic_buffer_xor,
                    shader_int64_atomic_buffer_compare_exchange,
                    shader_int64_atomic_buffer_exchange,
                    shader_int64_atomic_buffer_and,
                    shader_int64_atomic_buffer_or,
                    shader_int64_atomic_workgroup_add,
                    shader_int64_atomic_workgroup_min,
                    shader_int64_atomic_workgroup_max,
                    shader_int64_atomic_workgroup_xor,
                    shader_int64_atomic_workgroup_and,
                    shader_int64_atomic_workgroup_or,
                    shader_int64_atomic_workgroup_umin,
                    shader_int64_atomic_workgroup_umax,
                    shader_int64_atomic_workgroup_exchange,
                    shader_int64_atomic_workgroup_compare_exchange,
                    shader_int64_atomic_image_r64uint_add,
                    shader_int64_atomic_image_r64uint_umin,
                    shader_int64_atomic_image_r64uint_umax,
                    cooperative_matrix_configurations: cooperative_matrix_configurations.clone(),
                    conservative_rasterization,
                    maintenance5,
                    external_memory_handles,
                    external_semaphore_handles,
                    compute_family,
                    compute_graphics: compute_info.queue_flags.contains(vk::QueueFlags::GRAPHICS),
                    compute_timestamp_bits: compute_info.timestamp_valid_bits,
                    compute_sparse_binding: sparse_queues.compute_binding,
                    graphics_sparse_binding: sparse_queues.graphics_binding,
                    graphics_compute,
                    max_compute_workgroups: limits.max_compute_work_group_count,
                    storage_buffer_alignment: limits.min_storage_buffer_offset_alignment.max(1),
                    max_storage_buffer_range: u64::from(limits.max_storage_buffer_range),
                    max_compute_workgroup_size: limits.max_compute_work_group_size,
                    max_compute_workgroup_invocations: limits.max_compute_work_group_invocations,
                    texture_compression_astc_hdr: enabled13.texture_compression_astc_hdr
                        == vk::TRUE,
                    descriptor_partially_bound: enabled12.descriptor_binding_partially_bound
                        == vk::TRUE,
                    nonuniform_uniform_buffer: enabled12
                        .shader_uniform_buffer_array_non_uniform_indexing
                        == vk::TRUE,
                    nonuniform_sampled_image: enabled12
                        .shader_sampled_image_array_non_uniform_indexing
                        == vk::TRUE,
                    nonuniform_storage_buffer: enabled12
                        .shader_storage_buffer_array_non_uniform_indexing
                        == vk::TRUE,
                    nonuniform_storage_image: enabled12
                        .shader_storage_image_array_non_uniform_indexing
                        == vk::TRUE,
                    runtime_descriptor_array: enabled12.runtime_descriptor_array == vk::TRUE,
                    variable_descriptor_count: enabled12
                        .descriptor_binding_variable_descriptor_count
                        == vk::TRUE,
                    separate_depth_stencil_layouts: enabled12.separate_depth_stencil_layouts
                        == vk::TRUE,
                    subgroup_size_control: enabled13.subgroup_size_control == vk::TRUE,
                    min_subgroup_size: subgroup.min_subgroup_size,
                    max_subgroup_size: subgroup.max_subgroup_size,
                    required_subgroup_size_stages: subgroup.required_subgroup_size_stages,
                    subgroup_stages: core11_properties.subgroup_supported_stages,
                    subgroup_operations: core11_properties.subgroup_supported_operations,
                    subgroup_quad_operations_in_all_stages: core11_properties
                        .subgroup_quad_operations_in_all_stages
                        == vk::TRUE,
                    shader_precision: ShaderPrecisionFeatures {
                        float16: vulkan12.shader_float16 == vk::TRUE,
                        int8: vulkan12.shader_int8 == vk::TRUE,
                        storage_buffer16: vulkan11.storage_buffer16_bit_access == vk::TRUE,
                        uniform_and_storage_buffer16: vulkan11
                            .uniform_and_storage_buffer16_bit_access
                            == vk::TRUE,
                        storage_push_constant16: vulkan11.storage_push_constant16 == vk::TRUE,
                        storage_input_output16: vulkan11.storage_input_output16 == vk::TRUE,
                        storage_buffer8: vulkan12.storage_buffer8_bit_access == vk::TRUE,
                        uniform_and_storage_buffer8: vulkan12
                            .uniform_and_storage_buffer8_bit_access
                            == vk::TRUE,
                        storage_push_constant8: vulkan12.storage_push_constant8 == vk::TRUE,
                    },
                    queue_timelines,
                    device: native,
                    instance: instance.0.clone(),
                    physical,
                    graphics_queue,
                    graphics_family: family,
                    compute_queue,
                    sparse_image,
                    timeline_semaphore,
                    mesh,
                    ray_support,
                    ray_loaders,
                    tlas_pack_cache: Default::default(),
                    shader_clip_distance,
                    multi_draw_indirect,
                    draw_indirect_count,
                    pipeline_statistics,
                    timestamp_period: f64::from(limits.timestamp_period),
                    timestamp_bits: family_info.timestamp_valid_bits,
                    sampler_anisotropy,
                    max_sampler_anisotropy: limits.max_sampler_anisotropy,
                    multiview,
                    max_multiview_views,
                    multiview_mesh_shader: mesh_multiview_available && multiview,
                    max_draw_indirect_count: limits.max_draw_indirect_count,
                    debug_utils,
                    queue_gate: Mutex::new(()),
                    submit_gate: Mutex::new(()),
                })),
                DeviceCapabilities {
                    compute: graphics_compute || has_compute_queue,
                    shader_f16: vulkan12.shader_float16 == vk::TRUE,
                    shader_i16: enabled_features.shader_int16 == vk::TRUE,
                    shader_f64: enabled_features.shader_float64 == vk::TRUE,
                    shader_int64: enabled_features.shader_int64 == vk::TRUE,
                    // Vulkan's core fragment execution mode is always valid;
                    // shader requirements still gate use of the WGSL attribute.
                    shader_early_depth_test: true,
                    shader_primitive_index: enabled_features.geometry_shader == vk::TRUE,
                    shader_draw_index: enabled11.shader_draw_parameters == vk::TRUE,
                    shader_barycentrics: enabled_barycentric_feature
                        && (shader_barycentrics_khr || shader_barycentrics_nv),
                    shader_barycentrics_khr: shader_barycentrics_khr && enabled_barycentric_feature,
                    shader_barycentrics_nv: shader_barycentrics_nv && enabled_barycentric_feature,
                    shader_barycentrics_amd,
                    shader_float32_atomic_buffer_add,
                    shader_float32_atomic_workgroup_add,
                    shader_float32_atomic_workgroup_min,
                    shader_float32_atomic_workgroup_max,
                    shader_float32_atomic_buffer_min,
                    shader_float32_atomic_buffer_max,
                    shader_int64_atomic_buffer_add,
                    shader_int64_atomic_buffer_min,
                    shader_int64_atomic_buffer_max,
                    shader_int64_atomic_buffer_umin,
                    shader_int64_atomic_buffer_umax,
                    shader_int64_atomic_buffer_xor,
                    shader_int64_atomic_buffer_compare_exchange,
                    shader_int64_atomic_buffer_exchange,
                    shader_int64_atomic_buffer_and,
                    shader_int64_atomic_buffer_or,
                    shader_int64_atomic_workgroup_add,
                    shader_int64_atomic_workgroup_min,
                    shader_int64_atomic_workgroup_max,
                    shader_int64_atomic_workgroup_xor,
                    shader_int64_atomic_workgroup_and,
                    shader_int64_atomic_workgroup_or,
                    shader_int64_atomic_workgroup_umin,
                    shader_int64_atomic_workgroup_umax,
                    shader_int64_atomic_workgroup_exchange,
                    shader_int64_atomic_workgroup_compare_exchange,
                    shader_int64_atomic_image_r64uint_add,
                    shader_int64_atomic_image_r64uint_umin,
                    shader_int64_atomic_image_r64uint_umax,
                    // Route capabilities describe the Vulkan SPIR-V
                    // GLSL450 StorageBuffer contract, not optional device
                    // feature queries. The shader module validator enforces
                    // the exact memory model and target decorations.
                    shader_memory_coherent_spirv: true,
                    shader_memory_volatile_spirv: true,
                    cooperative_matrix_configurations,
                    placed_memory: true,
                    memory_observation: true,
                    // vkCmdSetDepthBias is core; its clamp factor requires
                    // the separately enabled depthBiasClamp feature.
                    dynamic_depth_bias: true,
                    dynamic_depth_bias_clamp: enabled_features.depth_bias_clamp == vk::TRUE,
                    stencil_reference_per_face: true,
                    stencil_masks_per_face: true,
                    rect_attachment_clear: true,
                    native_interop: true,
                    external_memory: external_interop,
                    indirect_draw: true,
                    indirect_first_instance: enabled_features.draw_indirect_first_instance
                        == vk::TRUE,
                    multi_draw: multi_draw_indirect,
                    multi_draw_count: draw_indirect_count,
                    multi_draw_count_profile: draw_indirect_count.then_some(
                        api::IndirectCountProfile {
                            max_count_buffer_value: limits.max_draw_indirect_count,
                            ordinary: api::IndirectCountRoute {
                                native_count: true,
                                preprocess: api::IndirectCountPreprocess::None,
                                splits_raster_pass: false,
                                uses_temporary_resources: false,
                                recording: api::IndirectCountRecording::Fixed,
                            },
                            adjusted_indices: None,
                        },
                    ),
                    mesh: mesh_available,
                    mesh_multi_indirect: mesh_available && multi_draw_indirect,
                    mesh_indirect_count: mesh_available
                        && multi_draw_indirect
                        && draw_indirect_count
                        && limits.max_draw_indirect_count != 0,
                    timestamp: family_info.timestamp_valid_bits != 0
                        || (has_compute_queue && compute_info.timestamp_valid_bits != 0),
                    timestamp_compute_pass: (graphics_compute
                        && family_info.timestamp_valid_bits != 0)
                        || (has_compute_queue && compute_info.timestamp_valid_bits != 0),
                    occlusion: true,
                    storage_buffers: true,
                    pipeline_statistics,
                    debug_markers,
                    debug_markers_encoder: debug_markers,
                    debug_markers_raster_pass: debug_markers,
                    debug_markers_compute_pass: debug_markers,
                    multiview,
                    multi_queue: has_compute_queue,
                    sparse: sparse_image && timeline_semaphore,
                    ray: ray_pipeline,
                    acceleration_structure: ray_support.acceleration,
                    acceleration_structure_update: ray_support.acceleration
                        && (graphics_compute || has_compute_queue),
                    acceleration_queue_ownership: ray_support.acceleration
                        && has_compute_queue
                        && family != compute_family
                        && (graphics_compute || ray_support.query),
                    acceleration_geometry_transform: ray_support.acceleration
                        && (graphics_compute || has_compute_queue),
                    acceleration_compaction_size: ray_support.acceleration
                        && (graphics_compute || has_compute_queue),
                    acceleration_compaction: ray_support.acceleration
                        && (graphics_compute || has_compute_queue),
                    ray_query: ray_support.query && ray_support.acceleration,
                    binding_arrays: true,
                    runtime_sized_binding_arrays: enabled12.runtime_descriptor_array == vk::TRUE
                        && enabled12.descriptor_binding_variable_descriptor_count == vk::TRUE,
                    nonuniform_sampled_texture_and_storage_buffer_indexing: enabled12
                        .shader_sampled_image_array_non_uniform_indexing
                        == vk::TRUE
                        && enabled12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE,
                    nonuniform_uniform_buffer_indexing: enabled12
                        .shader_uniform_buffer_array_non_uniform_indexing
                        == vk::TRUE,
                    nonuniform_storage_buffer_indexing: enabled12
                        .shader_storage_buffer_array_non_uniform_indexing
                        == vk::TRUE,
                    nonuniform_sampled_texture_indexing: enabled12
                        .shader_sampled_image_array_non_uniform_indexing
                        == vk::TRUE,
                    nonuniform_storage_texture_indexing: enabled12
                        .shader_storage_image_array_non_uniform_indexing
                        == vk::TRUE,
                    nonuniform_sampler_indexing: enabled12
                        .shader_sampled_image_array_non_uniform_indexing
                        == vk::TRUE,
                    storage_textures: rgba8_features
                        .contains(vk::FormatFeatureFlags::STORAGE_IMAGE),
                    sampled_texture_component_mapping: true,
                    texture_view_usage: true,
                    texture_3d_attachment_slice: true,
                    push_constants: limits.max_push_constants_size != 0,
                    wgsl_immediate_data: limits.max_push_constants_size >= 64,
                    // Vulkan 1.3 dynamic rendering supplies the inherited
                    // rendering-info path used by `secondary.rs`.
                    secondary_commands: true,
                    lanes: if has_compute_queue {
                        let graphics = LaneId { device, ordinal: 0 };
                        let compute = LaneId { device, ordinal: 1 };
                        Arc::from([
                            LaneInfo {
                                id: graphics,
                                class: LaneClass::Graphics,
                                routes: vec![(compute, WaitRoute::NativeGpuWait)],
                            },
                            LaneInfo {
                                id: compute,
                                class: LaneClass::Compute,
                                routes: vec![(graphics, WaitRoute::NativeGpuWait)],
                            },
                        ])
                    } else {
                        Arc::from([LaneInfo {
                            id: LaneId { device, ordinal: 0 },
                            class: LaneClass::Graphics,
                            routes: Vec::new(),
                        }])
                    },
                    limits: DeviceLimits {
                        // The Vulkan AS property values fit u32 by specification.
                        // The probe leaves them zero when acceleration is unavailable.
                        max_blas_primitive_count: ray_support.max_primitive_count as u32,
                        max_blas_geometry_count: ray_support.max_geometry_count as u32,
                        max_tlas_instance_count: ray_support.max_instance_count as u32,
                        max_ray_dispatch_count: if ray_pipeline {
                            ray_support.max_dispatch_invocations
                        } else {
                            0
                        },
                        max_ray_recursion_depth: if ray_pipeline {
                            ray_support.max_recursion_depth
                        } else {
                            0
                        },
                        max_bind_groups: limits.max_bound_descriptor_sets,
                        max_bindings_per_group: core11_properties.max_per_set_descriptors,
                        max_dynamic_uniform_buffers_per_pipeline_layout: limits
                            .max_descriptor_set_uniform_buffers_dynamic,
                        max_dynamic_storage_buffers_per_pipeline_layout: limits
                            .max_descriptor_set_storage_buffers_dynamic,
                        max_color_attachments: limits.max_color_attachments,
                        max_texture_dimension_1d: limits.max_image_dimension1_d,
                        max_texture_dimension_2d: limits.max_image_dimension2_d,
                        max_texture_dimension_3d: limits.max_image_dimension3_d,
                        max_texture_array_layers: limits.max_image_array_layers,
                        max_buffer_bytes: maintenance4_properties.max_buffer_size,
                        max_vertex_buffers: limits.max_vertex_input_bindings,
                        max_vertex_buffer_array_stride: limits.max_vertex_input_binding_stride,
                        max_compute_workgroups: limits.max_compute_work_group_count,
                        max_compute_workgroup_size: limits.max_compute_work_group_size,
                        max_compute_invocations_per_workgroup: limits
                            .max_compute_work_group_invocations,
                        max_compute_workgroup_storage_size: limits.max_compute_shared_memory_size,
                        max_vertex_attributes: limits.max_vertex_input_attributes,
                        max_push_constant_bytes: limits.max_push_constants_size,
                        max_multiview_views,
                        max_mesh_indirect_count: if mesh_available && multi_draw_indirect {
                            limits.max_draw_indirect_count
                        } else {
                            0
                        },
                        mesh_workgroup_limits: mesh_available
                            .then(|| super::mesh::workgroup_limits(&mesh_properties, task_available)),
                        mesh_shader_limits: mesh_available
                            .then(|| super::mesh::shader_limits(&mesh_properties, task_available)),
                        uniform_offset_alignment: limits.min_uniform_buffer_offset_alignment,
                        max_uniform_buffer_binding_size: u64::from(limits.max_uniform_buffer_range),
                        storage_offset_alignment: limits.min_storage_buffer_offset_alignment,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            caps.require_named_features(&request.required_features)?;
            Ok((native, caps))
        })())
    }
}

fn query_cooperative_matrix_configurations(
    instance: &VulkanInstance,
    physical: vk::PhysicalDevice,
) -> Result<Vec<api::CooperativeMatrixConfiguration>> {
    let extension =
        ash::khr::cooperative_matrix::Instance::new(&instance.0.entry, &instance.0.instance);
    let mut supported_stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut supported_stages);
    // SAFETY: `physical` belongs to the retained instance and the output chain
    // remains live for this synchronous properties query.
    unsafe {
        instance
            .0
            .instance
            .get_physical_device_properties2(physical, &mut properties)
    };
    if !supported_stages
        .cooperative_matrix_supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
    {
        return Ok(Vec::new());
    }

    let query = extension
        .fp()
        .get_physical_device_cooperative_matrix_properties_khr;
    let mut count = 0;
    // SAFETY: null properties is the Vulkan count-query form; both handles are
    // owned by the live Vulkan instance/device selection.
    let result = unsafe { query(physical, &mut count, std::ptr::null_mut()) };
    if result != vk::Result::SUCCESS {
        return Err(super::vk_error(result));
    }
    let mut raw = vec![vk::CooperativeMatrixPropertiesKHR::default(); count as usize];
    if count != 0 {
        // SAFETY: `raw` contains `count` initialized writable property structs.
        let result = unsafe { query(physical, &mut count, raw.as_mut_ptr()) };
        if result != vk::Result::SUCCESS && result != vk::Result::INCOMPLETE {
            return Err(super::vk_error(result));
        }
        raw.truncate(count as usize);
    }
    Ok(raw
        .into_iter()
        .filter_map(|property| {
            Some(api::CooperativeMatrixConfiguration {
                m: property.m_size,
                n: property.n_size,
                k: property.k_size,
                a_type: cooperative_matrix_component_type(property.a_type)?,
                b_type: cooperative_matrix_component_type(property.b_type)?,
                c_type: cooperative_matrix_component_type(property.c_type)?,
                result_type: cooperative_matrix_component_type(property.result_type)?,
                saturating_accumulation: property.saturating_accumulation == vk::TRUE,
                scope: cooperative_matrix_scope(property.scope)?,
            })
        })
        .collect())
}

fn cooperative_matrix_component_type(
    ty: vk::ComponentTypeKHR,
) -> Option<api::CooperativeMatrixComponentType> {
    use api::CooperativeMatrixComponentType as C;
    Some(match ty {
        vk::ComponentTypeKHR::FLOAT16 => C::Float16,
        vk::ComponentTypeKHR::FLOAT32 => C::Float32,
        vk::ComponentTypeKHR::FLOAT64 => C::Float64,
        vk::ComponentTypeKHR::SINT8 => C::Sint8,
        vk::ComponentTypeKHR::SINT16 => C::Sint16,
        vk::ComponentTypeKHR::SINT32 => C::Sint32,
        vk::ComponentTypeKHR::SINT64 => C::Sint64,
        vk::ComponentTypeKHR::UINT8 => C::Uint8,
        vk::ComponentTypeKHR::UINT16 => C::Uint16,
        vk::ComponentTypeKHR::UINT32 => C::Uint32,
        vk::ComponentTypeKHR::UINT64 => C::Uint64,
        _ => return None,
    })
}

fn cooperative_matrix_scope(scope: vk::ScopeKHR) -> Option<api::CooperativeMatrixScope> {
    use api::CooperativeMatrixScope as S;
    Some(match scope {
        vk::ScopeKHR::SUBGROUP => S::Subgroup,
        vk::ScopeKHR::WORKGROUP => S::Workgroup,
        vk::ScopeKHR::DEVICE => S::Device,
        vk::ScopeKHR::QUEUE_FAMILY => S::QueueFamily,
        _ => return None,
    })
}
