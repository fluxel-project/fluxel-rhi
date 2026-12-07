//! Native window-surface creation shared by probing and device-bound WSI.

use super::super::{InstanceState, vk_error};
use ash::vk;
use fluxel_rhi_core::api::{Error, Result};
#[cfg(target_os = "android")]
use raw_window_handle::AndroidNdkWindowHandle;
#[cfg(windows)]
use raw_window_handle::Win32WindowHandle;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

/// Creates a surface owned by the caller on the supplied instance.
///
/// SAFETY: the window and display must remain valid while the surface is live.
pub(super) unsafe fn create(
    instance: &InstanceState,
    window: RawWindowHandle,
    display: RawDisplayHandle,
) -> Result<vk::SurfaceKHR> {
    Ok(match (window, display) {
        #[cfg(windows)]
        (
            RawWindowHandle::Win32(Win32WindowHandle {
                hwnd, hinstance, ..
            }),
            RawDisplayHandle::Windows(_),
        ) => {
            let win32 = ash::khr::win32_surface::Instance::new(&instance.entry, &instance.instance);
            let info = vk::Win32SurfaceCreateInfoKHR::default()
                .hwnd(hwnd.get() as vk::HWND)
                .hinstance(hinstance.map_or(0, |v| v.get()) as vk::HINSTANCE);
            // SAFETY: the caller retains this validated live HWND/HINSTANCE pair.
            unsafe { win32.create_win32_surface(&info, None) }.map_err(vk_error)?
        }
        #[cfg(target_os = "android")]
        (
            RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle {
                a_native_window, ..
            }),
            RawDisplayHandle::Android(_),
        ) => {
            let android =
                ash::khr::android_surface::Instance::new(&instance.entry, &instance.instance);
            let info =
                vk::AndroidSurfaceCreateInfoKHR::default().window(a_native_window.as_ptr().cast());
            // SAFETY: the caller retains the ANativeWindow until SurfaceState is dropped.
            unsafe { android.create_android_surface(&info, None) }.map_err(vk_error)?
        }
        #[cfg(all(unix, not(target_os = "android")))]
        (RawWindowHandle::Xlib(window), RawDisplayHandle::Xlib(display)) => {
            if !instance.surface_extensions[0] {
                return Err(Error::Unsupported("Vulkan Xlib surface extension"));
            }
            let display = display.display.ok_or(Error::InvalidState)?;
            if window.window == 0 {
                return Err(Error::InvalidRange);
            }
            let loader = ash::khr::xlib_surface::Instance::new(&instance.entry, &instance.instance);
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(display.as_ptr())
                .window(window.window);
            // SAFETY: the caller retains the Xlib display and window for the surface lifetime.
            unsafe { loader.create_xlib_surface(&info, None) }.map_err(vk_error)?
        }
        #[cfg(all(unix, not(target_os = "android")))]
        (RawWindowHandle::Xcb(window), RawDisplayHandle::Xcb(display)) => {
            if !instance.surface_extensions[1] {
                return Err(Error::Unsupported("Vulkan Xcb surface extension"));
            }
            let connection = display.connection.ok_or(Error::InvalidState)?;
            let loader = ash::khr::xcb_surface::Instance::new(&instance.entry, &instance.instance);
            let info = vk::XcbSurfaceCreateInfoKHR::default()
                .connection(connection.as_ptr())
                .window(window.window.get());
            // SAFETY: the caller retains the XCB connection and window for the surface lifetime.
            unsafe { loader.create_xcb_surface(&info, None) }.map_err(vk_error)?
        }
        #[cfg(all(unix, not(target_os = "android")))]
        (RawWindowHandle::Wayland(window), RawDisplayHandle::Wayland(display)) => {
            if !instance.surface_extensions[2] {
                return Err(Error::Unsupported("Vulkan Wayland surface extension"));
            }
            let loader =
                ash::khr::wayland_surface::Instance::new(&instance.entry, &instance.instance);
            let info = vk::WaylandSurfaceCreateInfoKHR::default()
                .display(display.display.as_ptr())
                .surface(window.surface.as_ptr());
            // SAFETY: the caller retains the Wayland display and surface for the surface lifetime.
            unsafe { loader.create_wayland_surface(&info, None) }.map_err(vk_error)?
        }
        _ => {
            return Err(Error::Unsupported(
                "a Vulkan window handle for this platform",
            ));
        }
    })
}
