//! Pre-device output hints and device-bound DXGI qualification on a real HWND.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::{api::*, backend::NativeImageLease};
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use raw_window_handle::{RawWindowHandle, Win32WindowHandle, WindowHandle};
use std::num::NonZeroIsize;
use windows::{
    Win32::{
        Foundation::{HWND, POINT},
        Graphics::{
            Dxgi::{
                CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_ERROR_NOT_CURRENTLY_AVAILABLE,
                DXGI_ERROR_NOT_FOUND, DXGI_OUTPUT_DESC, IDXGIAdapter1, IDXGIFactory4,
            },
            Gdi::{
                GetMonitorInfoW, HMONITOR, MONITOR_DEFAULTTONULL, MONITOR_DEFAULTTOPRIMARY,
                MONITORINFO, MonitorFromPoint, MonitorFromWindow,
            },
        },
        UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, GetSystemMetrics, SM_CXVIRTUALSCREEN,
            SM_XVIRTUALSCREEN, SWP_NOACTIVATE, SWP_NOSIZE, SWP_NOZORDER, SetWindowPos,
            WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
        },
    },
    core::w,
};

#[path = "support/mod.rs"]
mod support;
use support::block;

struct Window(HWND);

impl Window {
    fn new(x: i32, y: i32) -> Self {
        // SAFETY: STATIC is a predefined class. This fixture owns the new HWND
        // on this thread and keeps it live through each query and surface.
        Self(
            unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    w!("STATIC"),
                    w!("Fluxel DX12 pre-device Surface probe"),
                    WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                    x,
                    y,
                    180,
                    120,
                    None,
                    None,
                    None,
                    None,
                )
            }
            .unwrap(),
        )
    }

    fn move_to(&self, x: i32, y: i32) {
        // SAFETY: moving the live test HWND does not change its identity.
        unsafe {
            SetWindowPos(
                self.0,
                None,
                x,
                y,
                0,
                0,
                SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
            )
        }
        .unwrap();
    }

    fn monitor(&self) -> HMONITOR {
        // SAFETY: the test keeps this HWND live.
        unsafe { MonitorFromWindow(self.0, MONITOR_DEFAULTTONULL) }
    }

    fn raw(&self) -> RawWindowHandle {
        RawWindowHandle::Win32(Win32WindowHandle::new(
            NonZeroIsize::new(self.0.0 as isize).unwrap(),
        ))
    }

    fn target(&self) -> WindowHandle<'_> {
        // SAFETY: the borrow is tied to the owner of the live HWND.
        unsafe { WindowHandle::borrow_raw(self.raw()) }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: no surface or window-handle borrow outlives this owner.
        unsafe { DestroyWindow(self.0) }.unwrap();
    }
}

fn primary_origin() -> (i32, i32) {
    // SAFETY: MonitorFromPoint has no borrowed arguments and the output of
    // GetMonitorInfoW is a live structure with the specified size.
    let primary = unsafe { MonitorFromPoint(POINT::default(), MONITOR_DEFAULTTOPRIMARY) };
    assert!(
        !primary.is_invalid(),
        "fixture requires an interactive desktop"
    );
    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    assert!(unsafe { GetMonitorInfoW(primary, &mut info) }.as_bool());
    (info.rcMonitor.left + 16, info.rcMonitor.top + 16)
}

fn output_hint(adapter: &IDXGIAdapter1, monitor: HMONITOR) -> SurfaceProbeUncertainty {
    // Native output membership is an oracle for the reported hint. It does
    // not attempt to configure or create any swap chain at this point.
    for ordinal in 0.. {
        // SAFETY: adapter owns the native enumerator for this bounded ordinal.
        match unsafe { adapter.EnumOutputs(ordinal) } {
            Ok(output) => {
                // SAFETY: the owned output remains live for this observation.
                let info = unsafe { output.GetDesc() }.unwrap();
                if info.AttachedToDesktop.as_bool() && info.Monitor == monitor {
                    return SurfaceProbeUncertainty::OutputOnAdapter;
                }
            }
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => {
                return SurfaceProbeUncertainty::OutputNotReportedOnAdapter;
            }
            Err(error) if error.code() == DXGI_ERROR_NOT_CURRENTLY_AVAILABLE => {
                return SurfaceProbeUncertainty::OutputUnavailable;
            }
            Err(error) => panic!("could not observe DXGI output membership: {error}"),
        }
    }
    unreachable!("DXGI output enumeration is finite")
}

fn open_device(instance: &Instance<Dx12>, adapter: AdapterId) -> Device<Dx12> {
    let device = block(instance.open(DeviceRequest {
        adapter,
        required_features: vec![],
    }))
    .unwrap();
    assert_eq!(device.adapter_id(), Some(adapter));
    device
}

fn create_surface(device: &Device<Dx12>, window: &Window) -> Surface<Dx12> {
    // SAFETY: the window outlives the new Surface and its acquired image.
    unsafe { Dx12::surface_from_raw_window_handle(device, window.raw()) }.unwrap()
}

fn qualify_fifo(device: &Device<Dx12>, surface: &mut Surface<Dx12>) {
    let config = SurfaceConfig {
        extent: [96, 64],
        format: TextureFormat::Rgba8Unorm,
        present_mode: PresentMode::Fifo,
        alpha_mode: CompositeAlphaMode::Opaque,
        color_space: ColorSpace::Srgb,
        usage: SurfaceUsage::RENDER_ATTACHMENT,
        maximum_frame_latency: 2,
    };
    assert!(matches!(
        surface.configuration_support(&config),
        Support::Supported(())
    ));
    block(surface.configure(&config)).unwrap();
    let image = block(surface.acquire()).unwrap();
    assert_eq!(image.device(), device.id());
    assert_eq!(image.generation(), surface.generation());
    assert_eq!(image.extent(), config.extent);
    let generation = image.generation();
    // SAFETY: this fixture hands off the single unrendered image once. The
    // swapchain image is still in its initial COMMON/PRESENT state.
    let mut native = unsafe { image.into_native() };
    native.try_handoff(generation).unwrap();
    block(device.wait_idle()).unwrap();
}

fn another_attached_output(factory: &IDXGIFactory4, current: HMONITOR) -> Option<DXGI_OUTPUT_DESC> {
    for index in 0.. {
        // SAFETY: the test owns this factory and its enumerated interfaces.
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => return None,
            Err(error) => panic!("could not enumerate adapters for the display fixture: {error}"),
        };
        for output_index in 0.. {
            // SAFETY: the adapter is live and every returned output is owned.
            let output = match unsafe { adapter.EnumOutputs(output_index) } {
                Ok(output) => output,
                Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(error) if error.code() == DXGI_ERROR_NOT_CURRENTLY_AVAILABLE => break,
                Err(error) => panic!("could not enumerate displays for the fixture: {error}"),
            };
            // SAFETY: the live output supplies immutable monitor metadata.
            let desc = unsafe { output.GetDesc() }.unwrap();
            if desc.AttachedToDesktop.as_bool() && desc.Monitor != current {
                return Some(desc);
            }
        }
    }
    unreachable!("DXGI adapter enumeration is finite")
}

#[test]
fn physical_probe_tracks_window_movement_and_requalifies_on_open_device() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapter = instance
        .request_adapter(AdapterPreference::Default)
        .unwrap();
    // SAFETY: the factory has no borrowed inputs and owns its DXGI adapter.
    let factory =
        unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) }.unwrap();
    // SAFETY: the live factory enumerates the selected ordinal.
    let native =
        unsafe { factory.EnumAdapters1(u32::try_from(adapter.id.ordinal).unwrap()) }.unwrap();
    let (x, y) = primary_origin();
    let window = Window::new(x, y);
    let monitor = window.monitor();
    assert!(!monitor.is_invalid());
    let baseline = instance.probe_surface(adapter.id, window.target()).unwrap();
    assert_eq!(
        baseline,
        SurfaceCompatibility::Unknown(output_hint(&native, monitor))
    );
    if let Some(separate) = another_attached_output(&factory, monitor) {
        window.move_to(
            separate.DesktopCoordinates.left + 16,
            separate.DesktopCoordinates.top + 16,
        );
        assert_eq!(window.monitor(), separate.Monitor);
        let observed = instance.probe_surface(adapter.id, window.target()).unwrap();
        assert_eq!(
            observed,
            SurfaceCompatibility::Unknown(output_hint(&native, separate.Monitor))
        );
        println!("A second physical output reported {observed:?} after moving the same HWND");
    } else {
        println!("No second attached physical output was available");
    }

    // SAFETY: each metric is simply a synchronous integer desktop query.
    let right =
        unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) + GetSystemMetrics(SM_CXVIRTUALSCREEN) };
    window.move_to(right + 256, y);
    assert!(
        window.monitor().is_invalid(),
        "fixture must leave the entire display desktop"
    );
    assert_eq!(
        instance.probe_surface(adapter.id, window.target()),
        Ok(SurfaceCompatibility::Unknown(
            SurfaceProbeUncertainty::OutputUnavailable
        ))
    );
    let device = open_device(&instance, adapter.id);
    let mut surface = create_surface(&device, &window);
    assert!(surface.output_info().unwrap().is_none());
    window.move_to(x, y);
    assert_eq!(window.monitor(), monitor);
    qualify_fifo(&device, &mut surface);
    assert_eq!(
        instance.probe_surface(adapter.id, window.target()),
        Ok(baseline)
    );
    println!(
        "{} reported {baseline:?}, then no output offscreen, and qualified FIFO after return",
        adapter.name
    );
}

#[test]
fn software_output_absence_leaves_live_surface_qualification_to_dxgi() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let Ok(adapter) = instance.request_adapter(AdapterPreference::Software) else {
        println!("DXGI software adapter unavailable");
        return;
    };
    let (x, y) = primary_origin();
    let window = Window::new(x, y);
    assert!(!window.monitor().is_invalid());
    assert_eq!(
        instance.probe_surface(adapter.id, window.target()),
        Ok(SurfaceCompatibility::Unknown(
            SurfaceProbeUncertainty::OutputNotReportedOnAdapter
        ))
    );
    let device = open_device(&instance, adapter.id);
    let mut surface = create_surface(&device, &window);
    qualify_fifo(&device, &mut surface);
    println!(
        "{} reported no desktop output and qualified a device-bound FIFO Surface",
        adapter.name
    );
}
