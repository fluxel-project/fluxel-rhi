//! DXGI flip-sequential damage through the public API and desktop compositor.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::{api::*, backend::ExecutionOutcome};
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use raw_window_handle::{RawWindowHandle, Win32WindowHandle};
use std::{num::NonZeroIsize, path::PathBuf, sync::Arc, time::Duration};
use windows::{
    Win32::{
        Foundation::HWND,
        UI::{
            HiDpi::{
                DPI_AWARENESS_CONTEXT, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
                SetThreadDpiAwarenessContext,
            },
            WindowsAndMessaging::{
                CreateWindowExW, DestroyWindow, HWND_BOTTOM, SWP_NOACTIVATE, SWP_NOMOVE,
                SWP_NOSIZE, SWP_SHOWWINDOW, SetWindowPos, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
            },
        },
    },
    core::w,
};

#[path = "surface_damage_gpu/capture.rs"]
mod capture;
#[path = "support/mod.rs"]
mod support;
use support::block;

const HEIGHT: u32 = 96;
const RED: [u8; 3] = [255, 0, 0];
const GREEN: [u8; 3] = [0, 255, 0];
const BLUE: [u8; 3] = [0, 0, 255];
const YELLOW: [u8; 3] = [255, 255, 0];
const MAGENTA: [u8; 3] = [255, 0, 255];
const CYAN: [u8; 3] = [0, 255, 255];
const WHITE: [u8; 3] = [255; 3];
const GRAY: [u8; 3] = [128; 3];

struct Window(HWND);

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the test thread owns this HWND and its surface has been dropped.
        unsafe { DestroyWindow(self.0) }.unwrap();
    }
}

struct DpiContext(DPI_AWARENESS_CONTEXT);

impl DpiContext {
    fn enter() -> Self {
        // SAFETY: this switches only the current window thread and restores its
        // previous context when the last fixture window has been destroyed.
        let previous =
            unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
        assert!(!previous.0.is_null(), "set per-monitor DPI awareness");
        Self(previous)
    }
}

impl Drop for DpiContext {
    fn drop(&mut self) {
        // SAFETY: this value is the context returned for this same thread.
        let _ = unsafe { SetThreadDpiAwarenessContext(self.0) };
    }
}

#[test]
fn preserved_damage_requires_full_present_after_resize() {
    let _dpi = DpiContext::enter();
    let evidence = std::env::var_os("FLUXEL_DX12_DAMAGE_EVIDENCE_DIR").map(PathBuf::from);
    // SAFETY: STATIC is a predefined Win32 class and the test owns the HWND.
    let window = Window(
        unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("Fluxel DX12 preserved damage"),
                WS_OVERLAPPEDWINDOW,
                48,
                48,
                384,
                270,
                None,
                None,
                None,
                None,
            )
        }
        .unwrap(),
    );
    if evidence.is_some() {
        // SAFETY: the test owns this HWND and shows it without activating it.
        unsafe {
            SetWindowPos(
                window.0,
                Some(HWND_BOTTOM),
                0,
                0,
                0,
                0,
                SWP_SHOWWINDOW | SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE,
            )
        }
        .unwrap();
    }
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let handle = RawWindowHandle::Win32(Win32WindowHandle::new(
        NonZeroIsize::new(window.0.0 as isize).unwrap(),
    ));
    // SAFETY: window outlives its surface, frames, and submission completion.
    let mut surface = unsafe { Dx12::surface_from_raw_window_handle(&device, handle) }.unwrap();
    let output = surface
        .output_info()
        .unwrap()
        .expect("fixture window needs a live desktop");
    if evidence.is_some() {
        assert_eq!(
            output.color_space,
            Some(ColorSpace::Srgb),
            "exact desktop pixel capture requires SDR sRGB"
        );
    } else {
        eprintln!(
            "SKIP: desktop pixels require an unlocked, unobscured SDR window and FLUXEL_DX12_DAMAGE_EVIDENCE_DIR"
        );
    }
    let caps = surface.capabilities().unwrap();
    for (case, (label, format, present_mode)) in [
        ("rgba8-fifo", TextureFormat::Rgba8Unorm, PresentMode::Fifo),
        (
            "bgra8-immediate",
            TextureFormat::Bgra8Unorm,
            PresentMode::Immediate,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        if present_mode == PresentMode::Immediate && !caps.present_modes.contains(&present_mode) {
            eprintln!("SKIP: DXGI tearing is unavailable for the Immediate case");
            continue;
        }
        let config = SurfaceConfig {
            extent: [128, HEIGHT],
            format,
            present_mode,
            alpha_mode: CompositeAlphaMode::Opaque,
            color_space: ColorSpace::Srgb,
            usage: SurfaceUsage::RENDER_ATTACHMENT,
            maximum_frame_latency: 2,
        };
        block(surface.configure(&config)).unwrap();
        let image = block(surface.acquire()).unwrap();
        let mut discard = PresentBinding::new(image);
        assert!(matches!(
            discard.set_damage(vec![region(0, 32)]),
            Err(Error::Unsupported(_))
        ));
        drop(discard);
        assert!(matches!(
            surface.preserved_configuration_support(&config),
            Support::Supported(())
        ));
        block(surface.configure_preserved(&config)).unwrap();
        let initial_generation = surface.generation();

        let frames = [
            (0, 128, RED, [RED; 4]),
            (0, 64, GREEN, [GREEN, GREEN, RED, RED]),
            (64, 64, BLUE, [GREEN, GREEN, BLUE, BLUE]),
            (32, 64, YELLOW, [GREEN, YELLOW, YELLOW, BLUE]),
            (0, 128, MAGENTA, [MAGENTA; 4]),
            (0, 160, CYAN, [CYAN; 4]),
            (80, 80, WHITE, [CYAN, CYAN, WHITE, WHITE]),
            (0, 80, GRAY, [GRAY, GRAY, WHITE, WHITE]),
        ];
        for (frame, (x, width, rgb, expected)) in frames.into_iter().enumerate() {
            if frame == 5 {
                let resized = SurfaceConfig {
                    extent: [160, HEIGHT],
                    ..config.clone()
                };
                block(surface.configure_preserved(&resized)).unwrap();
                assert!(surface.generation() > initial_generation);
            }
            let area = region(x, width);
            let image = block(surface.acquire()).unwrap();
            assert_eq!(image.generation(), surface.generation());
            assert_eq!(image.extent(), [if frame < 5 { 128 } else { 160 }, HEIGHT]);
            let mut binding = PresentBinding::new(image);
            if frame == 0 || frame == 5 {
                assert_eq!(
                    binding.set_damage(vec![region(0, 32)]),
                    Err(Error::InvalidState)
                );
            }
            if width < binding.image().extent()[0] {
                binding.set_damage(vec![area]).unwrap();
                for invalid in [region(x, 0), region(u32::MAX, 2), region(0, 161)] {
                    assert_eq!(
                        binding.set_damage(vec![area, invalid]),
                        Err(Error::InvalidRange)
                    );
                }
            } else {
                binding.set_damage(Vec::new()).unwrap();
            }
            present(
                &device,
                binding,
                area,
                rgb,
                (case * frames.len() + frame) as u64,
            );
            let label = format!("{label}-{frame:02}");
            println!(
                "{label}: present accepted, generation {}",
                surface.generation()
            );
            if let Some(directory) = evidence.as_deref() {
                capture::assert_frame(window.0, &label, expected, directory);
            }
        }

        block(surface.configure(&config)).unwrap();
        let image = block(surface.acquire()).unwrap();
        assert!(matches!(
            PresentBinding::new(image).set_damage(vec![region(0, 32)]),
            Err(Error::Unsupported(_))
        ));
    }
}

fn region(x: u32, width: u32) -> Rect {
    Rect {
        x,
        y: 0,
        width,
        height: HEIGHT,
    }
}

fn present(
    device: &Device<Dx12>,
    binding: PresentBinding<Dx12>,
    area: Rect,
    rgb: [u8; 3],
    ordinal: u64,
) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let id = PlanId {
        device: device.id(),
        ordinal: 790_000 + ordinal,
    };
    // SAFETY: the plan records a color clear on the graphics lane before presenting its image.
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
    // SAFETY: the fixture owns this image and waits before acquiring or resizing.
    let mut execution =
        unsafe { device.begin_execution(plan.clone(), CompletionRequest::End) }.unwrap();
    let [r, g, b] = rgb.map(|component| f32::from(component) / 255.0);
    execution
        .commands(plan.step(0), |encoder| {
            let colors = [Some(ColorAttachment {
                view: AttachmentView::Surface(binding.image()),
                resolve_target: None,
                load: LoadOp::Clear(ClearColor::Float([r, g, b, 1.0])),
                store: StoreOp::Store,
            })];
            encoder
                .begin_raster(&RasterPassDesc {
                    label: None,
                    colors: &colors,
                    depth_stencil: None,
                    render_area: area,
                    multiview_mask: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    secondary_inheritance: None,
                })?
                .finish()
        })
        .unwrap();
    execution
        .present(plan.step(1), binding)
        .map_err(|failure| failure.error)
        .unwrap();
    // SAFETY: the ordered clear and present consume this image once on its own lane.
    let outcome = unsafe { execution.finish() };
    let facts = outcome.facts();
    assert_eq!(facts.status, ExecutionStatus::Accepted);
    assert_eq!(facts.presents.unwrap().len(), 1);
    let point = &facts.checkpoints.unwrap().last().unwrap().point;
    block(device.wait_completion_timeout(point, Duration::from_secs(5))).unwrap();
}
