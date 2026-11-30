//! Instance-scoped surface probing and post-open raw-handle rejection.

use super::*;
#[cfg(feature = "hardware-tests")]
use fluxel_rhi_core::api::AdapterPreference;
use fluxel_rhi_core::api::Error;
use raw_window_handle::{RawWindowHandle, Win32WindowHandle, XlibWindowHandle};
use std::num::NonZeroIsize;
#[cfg(feature = "hardware-tests")]
use windows::{
    Win32::{
        Foundation::HWND,
        UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
        },
    },
    core::w,
};

#[cfg(feature = "hardware-tests")]
struct Window(HWND);

#[cfg(feature = "hardware-tests")]
impl Window {
    fn new() -> Self {
        // SAFETY: STATIC is a predefined class. This test owns the HWND and
        // keeps it live while any borrowed WindowHandle is used.
        Self(
            unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    w!("STATIC"),
                    w!("Fluxel DX12 surface probe"),
                    WS_OVERLAPPEDWINDOW,
                    0,
                    0,
                    32,
                    32,
                    None,
                    None,
                    None,
                    None,
                )
            }
            .expect("create probe HWND"),
        )
    }

    fn raw(&self) -> RawWindowHandle {
        let hwnd = self.0;
        RawWindowHandle::Win32(Win32WindowHandle::new(
            NonZeroIsize::new(hwnd.0 as isize).expect("live HWND is nonzero"),
        ))
    }
}

#[cfg(feature = "hardware-tests")]
impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: this fixture owns the still-live HWND and has released all
        // temporary WindowHandle borrows before destruction.
        let _ = unsafe { DestroyWindow(self.0) };
    }
}

fn invalid_win32() -> RawWindowHandle {
    // `1` is not a valid HWND; `live_hwnd` may safely query arbitrary values.
    RawWindowHandle::Win32(Win32WindowHandle::new(NonZeroIsize::new(1).unwrap()))
}

#[cfg(feature = "hardware-tests")]
#[test]
fn probe_surface_rejects_foreign_instance_before_examining_live_target() {
    let source_native = Dx12Instance::new().unwrap();
    let source = source_native.instance().unwrap();
    let adapter = source.request_adapter(AdapterPreference::Default).unwrap();
    let foreign_native = Dx12Instance::new().unwrap();
    let foreign = foreign_native.instance().unwrap();
    let window = Window::new();
    // SAFETY: `window` owns a live HWND for this complete borrow.
    let target = unsafe { WindowHandle::borrow_raw(window.raw()) };
    assert_eq!(
        foreign.probe_surface(adapter.id, target),
        Err(Error::WrongDevice)
    );
    let stale = AdapterId {
        ordinal: u64::MAX,
        ..adapter.id
    };
    assert_eq!(
        source.probe_surface(stale, target),
        Err(Error::Unsupported("the requested DXGI adapter"))
    );
}

#[test]
fn only_an_explicit_native_feature_level_rejection_is_incompatible() {
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
    let native_error = windows::core::Error::from_hresult;
    assert_eq!(
        feature_level_failure(native_error(DXGI_ERROR_UNSUPPORTED)),
        Ok(SurfaceCompatibility::Incompatible(
            "D3D12 feature level 11_0"
        ))
    );
    assert_eq!(
        feature_level_failure(native_error(DXGI_ERROR_DEVICE_REMOVED)),
        Err(Error::DeviceLost)
    );
    assert!(matches!(
        feature_level_failure(native_error(DXGI_ERROR_NOT_CURRENTLY_AVAILABLE)),
        Err(Error::Backend(_))
    ));
}

#[test]
fn probe_and_raw_surface_creation_reject_invalid_or_foreign_platform_handles() {
    assert!(matches!(
        crate::backend::surface::live_hwnd(invalid_win32()),
        Err(Error::SurfaceLost)
    ));
    assert!(matches!(
        crate::backend::surface::live_hwnd(RawWindowHandle::Xlib(XlibWindowHandle::new(1))),
        Err(Error::Unsupported("a Win32 window handle"))
    ));
}

#[cfg(feature = "hardware-tests")]
#[path = "../support.rs"]
mod support;

#[cfg(feature = "hardware-tests")]
#[test]
fn opened_device_rejects_invalid_and_foreign_platform_raw_surface_handles() {
    let device = support::block(Dx12Instance::new().unwrap().open_default()).unwrap();
    // SAFETY: no surface is created for these rejected handles, so there is no
    // host lifetime obligation beyond the call itself.
    assert!(matches!(
        unsafe { Dx12::surface_from_raw_window_handle(&device, invalid_win32()) },
        Err(Error::SurfaceLost)
    ));
    // SAFETY: the platform tag is rejected without dereferencing its payload.
    assert!(matches!(
        unsafe {
            Dx12::surface_from_raw_window_handle(
                &device,
                RawWindowHandle::Xlib(XlibWindowHandle::new(1)),
            )
        },
        Err(Error::Unsupported("a Win32 window handle"))
    ));
}
