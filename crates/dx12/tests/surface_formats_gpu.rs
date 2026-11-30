//! DXGI presentation smoke covers FIFO/immediate selection and reconfiguration.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_core::backend::ExecutionOutcome;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use raw_window_handle::{RawWindowHandle, Win32WindowHandle};
use std::{num::NonZeroIsize, sync::Arc};
use windows::{
    Win32::{
        Foundation::HWND,
        UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
        },
    },
    core::w,
};

#[path = "support/mod.rs"]
mod support;
use support::block;

struct Window(HWND);
impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the fixture owns this HWND and drops its surface first.
        unsafe { DestroyWindow(self.0) }.unwrap();
    }
}

#[test]
fn flip_formats_configure_acquire_and_present() {
    // SAFETY: STATIC is a predefined Win32 class. This test owns the returned
    // window on this thread and keeps it alive until all surface leases drop.
    let window = Window(
        unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("Fluxel DX12 surface smoke"),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                40,
                40,
                256,
                192,
                None,
                None,
                None,
                None,
            )
        }
        .unwrap(),
    );
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let handle = RawWindowHandle::Win32(Win32WindowHandle::new(
        NonZeroIsize::new(window.0.0 as isize).unwrap(),
    ));
    // SAFETY: window outlives the surface and every acquired image.
    let mut surface = unsafe { Dx12::surface_from_raw_window_handle(&device, handle) }.unwrap();
    let modes = surface.capabilities().unwrap().present_modes;
    assert!(modes.contains(&PresentMode::Fifo));
    for (format, color_space) in [
        (TextureFormat::Rgb10a2Unorm, ColorSpace::Srgb),
        (TextureFormat::Rgba16Float, ColorSpace::ExtendedLinearSrgb),
    ] {
        assert!(surface.capabilities().unwrap().formats.contains(&format));
        for mode in modes.iter().copied() {
            let config = SurfaceConfig {
                extent: [128, 96],
                format,
                present_mode: mode,
                alpha_mode: CompositeAlphaMode::Opaque,
                color_space,
                usage: SurfaceUsage::RENDER_ATTACHMENT,
                maximum_frame_latency: 2,
            };
            assert!(matches!(
                surface.configuration_support(&config),
                Support::Supported(())
            ));
            block(surface.configure(&config)).unwrap();
            let incompatible = SurfaceConfig {
                color_space: match color_space {
                    ColorSpace::Srgb => ColorSpace::ExtendedLinearSrgb,
                    _ => ColorSpace::Srgb,
                },
                ..config.clone()
            };
            let generation = surface.generation();
            assert!(matches!(
                surface.configuration_support(&incompatible),
                Support::Unsupported(_)
            ));
            assert!(matches!(
                block(surface.configure(&incompatible)),
                Err(Error::Unsupported(_))
            ));
            assert_eq!(surface.generation(), generation);
            assert_eq!(surface.configuration().unwrap().color_space, color_space);
            let abandoned = block(surface.acquire()).unwrap();
            assert_eq!(abandoned.format(), config.format);
            assert_eq!(abandoned.extent(), config.extent);
            assert!(matches!(
                block(surface.configure(&config)),
                Err(Error::InvalidState)
            ));
            drop(abandoned);
            for _ in 0..2 {
                let image = block(surface.acquire()).unwrap();
                let lane = device
                    .lanes()
                    .iter()
                    .find(|lane| lane.class == LaneClass::Graphics)
                    .unwrap()
                    .id;
                let id = PlanId {
                    device: device.id(),
                    ordinal: 831,
                };
                // SAFETY: both steps use this device's graphics lane and present waits for the clear.
                let plan = unsafe {
                    SubmissionPlan::from_compiled(
                        id,
                        Arc::from([
                            StepDesc {
                                lane,
                                kind: StepKind::Commands,
                                waits: vec![],
                            },
                            StepDesc {
                                lane,
                                kind: StepKind::Present,
                                waits: vec![StepWait {
                                    previous: StepId { plan: id, index: 0 },
                                    destination: AccessScope {
                                        stages: StageMask::COLOR_OUTPUT,
                                        accesses: AccessMask::COLOR_WRITE,
                                    },
                                }],
                            },
                        ]),
                    )
                };
                // SAFETY: the surface and image remain alive through completion.
                let mut execution =
                    unsafe { device.begin_execution(plan.clone(), CompletionRequest::End) }
                        .unwrap();
                execution
                    .commands(plan.step(0), |encoder| {
                        let colors = [Some(ColorAttachment {
                            view: AttachmentView::Surface(&image),
                            resolve_target: None,
                            load: LoadOp::Clear(ClearColor::Float([0.1, 0.3, 0.6, 1.0])),
                            store: StoreOp::Store,
                        })];
                        encoder
                            .begin_raster(&RasterPassDesc {
                                label: None,
                                colors: &colors,
                                depth_stencil: None,
                                render_area: Rect {
                                    x: 0,
                                    y: 0,
                                    width: 128,
                                    height: 96,
                                },
                                multiview_mask: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                                secondary_inheritance: None,
                            })?
                            .finish()
                    })
                    .unwrap();
                execution
                    .present(plan.step(1), PresentBinding::new(image))
                    .map_err(|e| e.error)
                    .unwrap();
                // SAFETY: the submitted resources stay alive through the wait below.
                let result = unsafe { execution.finish() };
                assert_eq!(result.facts().status, ExecutionStatus::Accepted);
                block(device.wait_idle()).unwrap();
            }
        }
    }
}

#[test]
fn hdr10_metadata_admission_tracks_the_active_output() {
    // SAFETY: STATIC is a predefined Win32 class. This fixture owns the HWND,
    // changes only its own swapchain, and never changes global display mode.
    let window = Window(
        unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("Fluxel DX12 HDR metadata admission"),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                72,
                72,
                256,
                192,
                None,
                None,
                None,
                None,
            )
        }
        .unwrap(),
    );
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let handle = RawWindowHandle::Win32(Win32WindowHandle::new(
        NonZeroIsize::new(window.0.0 as isize).unwrap(),
    ));
    // SAFETY: this fixture owns `window` until `surface` and all leases drop.
    let mut surface = unsafe { Dx12::surface_from_raw_window_handle(&device, handle) }.unwrap();
    let Some(output) = surface.output_info().unwrap() else {
        eprintln!("SKIP: DXGI could not identify the fixture window's active output");
        return;
    };
    assert!(output.bits_per_color > 0);
    assert!(output.min_luminance_nits.is_finite());
    assert!(output.max_luminance_nits.is_finite());
    assert!(output.max_full_frame_luminance_nits.is_finite());
    eprintln!(
        "surface HDR output: color_space={:?} bits={} peak_nits={} headroom={:?}",
        output.color_space,
        output.bits_per_color,
        output.max_luminance_nits,
        output.hdr_headroom(),
    );

    let hdr_config = SurfaceConfig {
        extent: [128, 96],
        format: TextureFormat::Rgb10a2Unorm,
        present_mode: PresentMode::Fifo,
        alpha_mode: CompositeAlphaMode::Opaque,
        color_space: ColorSpace::Hdr10,
        usage: SurfaceUsage::RENDER_ATTACHMENT,
        maximum_frame_latency: 2,
    };
    let metadata = Hdr10Metadata {
        primaries: [[32_000, 16_500], [15_000, 30_000], [7_500, 3_000]],
        white_point: [15_635, 16_450],
        max_mastering_nits: 1_000,
        min_mastering_nits_x10000: 1,
        max_content_nits: 1_000,
        max_frame_average_nits: 400,
    };

    if output.color_space != Some(ColorSpace::Hdr10) {
        assert!(matches!(
            surface.configuration_support(&hdr_config),
            Support::Unsupported(_)
        ));
        assert!(matches!(
            block(surface.configure(&hdr_config)),
            Err(Error::Unsupported(_))
        ));
        let sdr_config = SurfaceConfig {
            color_space: ColorSpace::Srgb,
            ..hdr_config
        };
        block(surface.configure(&sdr_config)).unwrap();
        assert!(matches!(
            surface.hdr10_metadata_support(),
            Support::Unsupported(_)
        ));
        assert!(matches!(
            surface.set_hdr10_metadata(Some(&metadata)),
            Err(Error::Unsupported(_))
        ));
        eprintln!("SKIP: active output is SDR; HDR10 configure and metadata were rejected early");
        return;
    }

    assert!(surface
        .capabilities()
        .unwrap()
        .formats
        .contains(&TextureFormat::Rgb10a2Unorm));
    assert!(surface
        .capabilities()
        .unwrap()
        .color_spaces
        .contains(&ColorSpace::Hdr10));
    assert!(matches!(
        surface.configuration_support(&hdr_config),
        Support::Supported(())
    ));
    block(surface.configure(&hdr_config)).unwrap();
    let first_generation = surface.generation();
    let configured = surface.configuration().unwrap();
    assert_eq!(configured.extent, hdr_config.extent);
    assert_eq!(configured.format, hdr_config.format);
    assert_eq!(configured.color_space, hdr_config.color_space);
    assert!(matches!(
        surface.hdr10_metadata_support(),
        Support::Supported(())
    ));
    surface.set_hdr10_metadata(Some(&metadata)).unwrap();
    let first_lease = block(surface.acquire()).unwrap();
    assert_eq!(first_lease.generation(), first_generation);
    assert_eq!(first_lease.format(), TextureFormat::Rgb10a2Unorm);
    assert_eq!(first_lease.extent(), hdr_config.extent);
    drop(first_lease);
    surface.set_hdr10_metadata(None).unwrap();

    // A successful reconfigure is required to clear prior metadata and mint a
    // fresh lease generation. Write once more first so the reset is exercised.
    surface.set_hdr10_metadata(Some(&metadata)).unwrap();
    block(surface.configure(&hdr_config)).unwrap();
    let second_generation = surface.generation();
    assert!(second_generation > first_generation);
    let configured = surface.configuration().unwrap();
    assert_eq!(configured.extent, hdr_config.extent);
    assert_eq!(configured.format, hdr_config.format);
    assert_eq!(configured.color_space, hdr_config.color_space);
    assert!(matches!(
        surface.hdr10_metadata_support(),
        Support::Supported(())
    ));
    surface.set_hdr10_metadata(None).unwrap();
    let second_lease = block(surface.acquire()).unwrap();
    assert_eq!(second_lease.generation(), second_generation);
    assert_eq!(second_lease.format(), TextureFormat::Rgb10a2Unorm);
    assert_eq!(second_lease.extent(), hdr_config.extent);
    drop(second_lease);
}
