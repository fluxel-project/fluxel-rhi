//! Cold presentation qualification for the same graphics family used by open.

use std::ffi::CStr;

use fluxel_rhi_core::{
    api::{AdapterId, Result, SurfaceCompatibility},
    backend::SurfaceProbeBackend,
};
use raw_window_handle::{DisplayHandle, WindowHandle};

use super::{
    super::{Vulkan, VulkanInstance, instance, vk_error},
    native,
};

impl SurfaceProbeBackend for Vulkan {
    type Target<'a> = (WindowHandle<'a>, DisplayHandle<'a>);

    fn probe_surface(
        instance: &VulkanInstance,
        adapter: AdapterId,
        (window, display): Self::Target<'_>,
    ) -> Result<SurfaceCompatibility> {
        let state = &instance.0;
        let physical = instance::physical_adapter(state, adapter.ordinal)?;
        let Some(family) = instance::graphics_family(state, physical) else {
            return Ok(SurfaceCompatibility::Incompatible(
                "a Vulkan graphics queue",
            ));
        };
        // SAFETY: physical was enumerated from the retained instance.
        let extensions = unsafe {
            state
                .instance
                .enumerate_device_extension_properties(physical)
        }
        .map_err(vk_error)?;
        if !extensions.iter().any(|extension| {
            // SAFETY: Vulkan returns a NUL-terminated extension name.
            unsafe {
                CStr::from_ptr(extension.extension_name.as_ptr()) == ash::khr::swapchain::NAME
            }
        }) {
            return Ok(SurfaceCompatibility::Incompatible("VK_KHR_swapchain"));
        }

        let loader = ash::khr::surface::Instance::new(&state.entry, &state.instance);
        // SAFETY: both host handles are borrowed for the complete lifetime of
        // this temporary surface, which is destroyed before the call returns.
        let surface = unsafe { native::create(state, window.as_raw(), display.as_raw())? };
        // SAFETY: all handles belong to state; family is in physical's list.
        let supported =
            unsafe { loader.get_physical_device_surface_support(physical, family, surface) };
        // SAFETY: the probe alone owns the surface and has no swapchain or queue users.
        unsafe { loader.destroy_surface(surface, None) };
        Ok(if supported.map_err(vk_error)? {
            SurfaceCompatibility::Compatible
        } else {
            SurfaceCompatibility::Incompatible("Vulkan graphics queue presentation to this surface")
        })
    }
}
