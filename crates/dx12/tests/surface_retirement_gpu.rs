//! Surface generations retire independently at their actual Direct queue fences.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use raw_window_handle::{RawWindowHandle, Win32WindowHandle};
use std::{num::NonZeroIsize, sync::Arc, time::Duration};
use windows::{
    Win32::{
        Foundation::HWND,
        UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
        },
    },
    core::w,
};

#[path = "surface_retirement_gpu/gate.rs"]
mod gate;
#[path = "support/mod.rs"]
mod support;
use gate::Gate;
use support::block;

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const EXTENT: [u32; 2] = [64, 64];

struct Window(HWND);

impl Window {
    fn new(x: i32) -> Self {
        // SAFETY: STATIC is a predefined class and this test owns the window.
        Self(
            unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    w!("STATIC"),
                    w!("Fluxel DX12 Surface retirement"),
                    WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                    x,
                    100,
                    200,
                    168,
                    None,
                    None,
                    None,
                    None,
                )
            }
            .unwrap(),
        )
    }

    fn surface(&self, device: &Device<Dx12>) -> Surface<Dx12> {
        let handle = RawWindowHandle::Win32(Win32WindowHandle::new(
            NonZeroIsize::new(self.0.0 as isize).unwrap(),
        ));
        // SAFETY: both windows outlive their surfaces and submitted image work.
        unsafe { Dx12::surface_from_raw_window_handle(device, handle) }.unwrap()
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the fixture opens and destroys this HWND on the same thread.
        let _ = unsafe { DestroyWindow(self.0) };
    }
}

#[test]
fn surface_reconfiguration_requires_only_its_own_attachment_and_resolve_retirement() {
    let first_window = Window::new(100);
    let second_window = Window::new(320);
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut first = first_window.surface(&device);
    let mut second = second_window.surface(&device);
    let config = SurfaceConfig {
        extent: EXTENT,
        format: FORMAT,
        present_mode: PresentMode::Fifo,
        alpha_mode: CompositeAlphaMode::Opaque,
        color_space: ColorSpace::Srgb,
        usage: SurfaceUsage::RENDER_ATTACHMENT,
        maximum_frame_latency: 2,
    };
    block(first.configure(&config)).unwrap();
    block(second.configure(&config)).unwrap();
    let first_resize = SurfaceConfig {
        extent: [72, 64],
        ..config.clone()
    };
    let second_resize = SurfaceConfig {
        extent: [64, 72],
        ..config.clone()
    };
    let first_generation = first.generation();
    let second_generation = second.generation();

    let acquired = block(first.acquire()).unwrap();
    assert_pending_reconfigure(&mut first, &first_resize, first_generation);
    drop(acquired);

    let mut first_gate = Gate::new(&device);
    let mut second_gate = Gate::new(&device);
    let first_point = render(&device, lane, &mut first, &mut first_gate, false);
    let second_point = render(&device, lane, &mut second, &mut second_gate, true);
    assert!(matches!(
        device.completion_status(&first_point),
        Ok(CompletionState::Pending)
    ));
    assert!(matches!(
        device.completion_status(&second_point),
        Ok(CompletionState::Pending)
    ));
    assert_pending_reconfigure(&mut first, &first_resize, first_generation);
    assert_pending_reconfigure(&mut second, &second_resize, second_generation);
    println!("both leases dropped, both incomplete generations reject reconfigure");

    first_gate.release();
    block(device.wait_completion_timeout(&first_point, Duration::from_secs(4))).unwrap();
    assert!(matches!(
        device.completion_status(&second_point),
        Ok(CompletionState::Pending)
    ));
    assert_new_generation(&mut first, &first_resize, first_generation);
    assert!(matches!(
        device.completion_status(&second_point),
        Ok(CompletionState::Pending)
    ));
    assert_pending_reconfigure(&mut second, &second_resize, second_generation);
    println!("attachment generation advanced while another Surface's resolve was pending");

    second_gate.release();
    block(device.wait_completion_timeout(&second_point, Duration::from_secs(4))).unwrap();
    assert_new_generation(&mut second, &second_resize, second_generation);
    println!("resolve generation advanced after its fence retired");
}

fn assert_pending_reconfigure(
    surface: &mut Surface<Dx12>,
    config: &SurfaceConfig,
    generation: u64,
) {
    assert_eq!(block(surface.configure(config)), Err(Error::InvalidState));
    assert_eq!(surface.generation(), generation);
    assert_eq!(surface.configuration().unwrap().extent, EXTENT);
}

fn assert_new_generation(surface: &mut Surface<Dx12>, config: &SurfaceConfig, generation: u64) {
    block(surface.configure(config)).unwrap();
    let image = block(surface.acquire()).unwrap();
    assert_ne!(image.generation(), generation);
    assert_eq!(image.generation(), surface.generation());
    assert_eq!(image.extent(), config.extent);
    assert_eq!(image.format(), FORMAT);
    println!(
        "Surface generation {generation} -> {}, extent {:?}",
        image.generation(),
        image.extent()
    );
}

fn render(
    device: &Device<Dx12>,
    lane: LaneId,
    surface: &mut Surface<Dx12>,
    gate: &mut Gate,
    resolve: bool,
) -> CompletionPoint<Dx12> {
    let image = block(surface.acquire()).unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    gate.record_wait(device, &mut encoder);
    let multisample = resolve.then(|| multisample_view(device, &mut encoder));
    let colors = [Some(ColorAttachment {
        view: match &multisample {
            Some(view) => AttachmentView::Texture(view),
            None => AttachmentView::Surface(&image),
        },
        resolve_target: resolve.then_some(AttachmentView::Surface(&image)),
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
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
                width: EXTENT[0],
                height: EXTENT[1],
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap()
        .finish()
        .unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: the plan has one command step on the work's recording lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: if resolve { 74_022 } else { 74_021 },
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the recorded work only uses this device's resources and lane.
    let receipt = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = receipt else {
        panic!("held Surface work rejected")
    };
    // Release the application lease. The only remaining backing-image holders
    // are the Surface itself and the accepted native work until completion.
    drop(image);
    receipt.checkpoints.into_iter().next().unwrap().point
}

fn multisample_view(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
) -> TextureView<Dx12> {
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [EXTENT[0], EXTENT[1], 1],
            array_layers: 1,
            format: FORMAT,
            mip_levels: 1,
            samples: 4,
            usage: TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &texture,
            &TextureViewDesc {
                format: FORMAT,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: TextureUses {
                    stages: StageMask::COLOR_OUTPUT,
                    accesses: AccessMask::COLOR_WRITE,
                },
            },
            layout: Some((ImageLayout::Undefined, ImageLayout::ColorAttachment)),
            ownership: None,
        })])
        .unwrap();
    view
}
