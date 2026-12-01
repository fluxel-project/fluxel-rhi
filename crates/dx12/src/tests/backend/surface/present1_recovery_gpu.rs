//! Recovery from a failed damage-qualified DXGI Present1 handoff.
//!
//! A test hook intercepts the failed call immediately before `Present1`.
//! The fixture uses ordinary SurfaceState, command submission, image leases
//! and native full and partial presents to prove the recovery contract.

use super::*;
use crate::{Dx12, Dx12Instance};
use fluxel_rhi_core::api::*;
use raw_window_handle::{RawWindowHandle, Win32WindowHandle};
use std::{num::NonZeroIsize, sync::Arc, time::Duration};
use windows::{
    core::w,
    Win32::{
        Foundation::HWND,
        UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
        },
    },
};

#[path = "../support.rs"]
mod support;
use support::block;

const EXTENT: [u32; 2] = [128, 96];
const PARTIAL: Rect = Rect {
    x: 24,
    y: 18,
    width: 48,
    height: 32,
};

struct Window(HWND);

impl Window {
    fn new() -> Self {
        // SAFETY: STATIC is predefined; this fixture owns the HWND until all
        // surface leases and their submitted GPU work are complete.
        Self(
            unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    w!("STATIC"),
                    w!("Fluxel Present1 recovery"),
                    WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                    96,
                    96,
                    EXTENT[0] as i32,
                    EXTENT[1] as i32,
                    None,
                    None,
                    None,
                    None,
                )
            }
            .expect("create Present1 recovery window"),
        )
    }

    fn raw_handle(&self) -> RawWindowHandle {
        RawWindowHandle::Win32(Win32WindowHandle::new(
            NonZeroIsize::new(self.0 .0 as isize).expect("non-null fixture HWND"),
        ))
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the fixture owns the HWND after surface and GPU work drain.
        unsafe { DestroyWindow(self.0) }.expect("destroy Present1 recovery window");
    }
}

fn config() -> SurfaceConfig {
    SurfaceConfig {
        extent: EXTENT,
        format: TextureFormat::Rgba8Unorm,
        present_mode: PresentMode::Fifo,
        alpha_mode: CompositeAlphaMode::Opaque,
        color_space: ColorSpace::Srgb,
        usage: SurfaceUsage::RENDER_ATTACHMENT,
        maximum_frame_latency: 2,
    }
}

fn graphics_lane(device: &Device<Dx12>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id
}

fn plan(device: &Device<Dx12>, lane: LaneId, ordinal: u64) -> SubmissionPlan<Dx12> {
    let id = PlanId {
        device: device.id(),
        ordinal,
    };
    // SAFETY: the two same-lane steps have an explicit command-to-Present
    // dependency and the fixture retains both work and image through submit.
    unsafe {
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
    }
}

fn paint(
    device: &Device<Dx12>,
    lane: LaneId,
    image: &SurfaceImage<Dx12>,
    area: Rect,
    color: [f32; 4],
) -> RecordedWork<Dx12> {
    let mut encoder = device.encoder(lane).expect("surface encoder");
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Surface(image),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float(color)),
        store: StoreOp::Store,
    })];
    let pass = encoder
        .begin_raster(&RasterPassDesc {
            label: Some("Present1 recovery paint"),
            colors: &colors,
            depth_stencil: None,
            render_area: area,
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .expect("begin surface clear pass");
    pass.finish().expect("finish surface clear pass");
    encoder.finish().expect("finish surface clear work")
}

fn submit(
    device: &Device<Dx12>,
    plan: SubmissionPlan<Dx12>,
    binding: PresentBinding<Dx12>,
    work: RecordedWork<Dx12>,
    completion: CompletionRequest,
) -> SubmitOutcome<Dx12> {
    // SAFETY: this fixture owns the one-shot work and current exclusive image;
    // the plan gives Present its required same-lane producer dependency.
    unsafe {
        device.queue().submit(SubmitPacket {
            steps: vec![
                BoundStep {
                    step: plan.step(0),
                    payload: StepPayload::Commands(vec![work]),
                },
                BoundStep {
                    step: plan.step(1),
                    payload: StepPayload::Present(binding),
                },
            ],
            plan,
            completion,
        })
    }
}

fn wait_bounded(device: &Device<Dx12>, point: &CompletionPoint<Dx12>) {
    block(device.wait_completion_timeout(point, Duration::from_secs(5)))
        .expect("bounded Present completion");
}

fn submit_painted_full(
    device: &Device<Dx12>,
    surface: &mut Surface<Dx12>,
    lane: LaneId,
    ordinal: u64,
    color: [f32; 4],
) {
    let image = block(surface.acquire()).expect("acquire full-present image");
    let work = paint(
        device,
        lane,
        &image,
        Rect {
            x: 0,
            y: 0,
            width: EXTENT[0],
            height: EXTENT[1],
        },
        color,
    );
    let plan = plan(device, lane, ordinal);
    let SubmitOutcome::Accepted(receipt) = submit(
        device,
        plan,
        PresentBinding::new(image),
        work,
        CompletionRequest::End,
    ) else {
        panic!("whole-image Present must be accepted")
    };
    assert_eq!(receipt.presents.len(), 1);
    let point = receipt
        .checkpoints
        .last()
        .expect("end completion for full Present")
        .point
        .clone();
    wait_bounded(device, &point);
}

#[test]
fn failed_present1_requires_a_new_full_painted_present_before_damage_recovers() {
    let window = Window::new();
    let device =
        block(Dx12Instance::new().expect("DX12 instance").open_default()).expect("DX12 device");
    assert!(device.capabilities().completion_timeout);
    // SAFETY: `window` remains live through the returned surface and all image leases.
    let mut surface = unsafe { Dx12::surface_from_raw_window_handle(&device, window.raw_handle()) }
        .expect("create DX12 surface");
    block(surface.configure_preserved(&config())).expect("configure preserved surface");
    let lane = graphics_lane(&device);

    submit_painted_full(
        &device,
        &mut surface,
        lane,
        984_000,
        [0.15, 0.25, 0.55, 1.0],
    );

    let image = block(surface.acquire()).expect("acquire damaged image before failure");
    let work = paint(&device, lane, &image, PARTIAL, [0.9, 0.1, 0.2, 1.0]);
    let failed_plan = plan(&device, lane, 984_001);
    let command = failed_plan.step(0);
    let mut binding = PresentBinding::new(image);
    binding
        .set_damage(vec![PARTIAL])
        .expect("damage after first full Present");
    let failure = super::super::submit_test_hook::fail_next_present1();
    let outcome = submit(
        &device,
        failed_plan,
        binding,
        work,
        CompletionRequest::Steps(Arc::from([command])),
    );
    let SubmitOutcome::Indeterminate { error, uncertain } = outcome else {
        panic!("intercepted Present1 must pass through the native handoff failure path")
    };
    assert_eq!(
        error,
        Error::Backend("injected DXGI Present1 failure".into())
    );
    let point = uncertain
        .native
        .checkpoints
        .first()
        .expect("paint prefix completion after failed Present1")
        .point
        .clone();
    wait_bounded(&device, &point);
    drop(uncertain);
    drop(failure);

    let image = block(surface.acquire()).expect("lease released after failed Present1");
    let mut damage = PresentBinding::new(image);
    assert_eq!(damage.set_damage(vec![PARTIAL]), Err(Error::InvalidState));
    drop(damage);

    submit_painted_full(
        &device,
        &mut surface,
        lane,
        984_002,
        [0.05, 0.65, 0.25, 1.0],
    );

    let image = block(surface.acquire()).expect("acquire recovered damaged image");
    let work = paint(&device, lane, &image, PARTIAL, [0.1, 0.8, 0.85, 1.0]);
    let plan = plan(&device, lane, 984_003);
    let mut binding = PresentBinding::new(image);
    binding
        .set_damage(vec![PARTIAL])
        .expect("damage restored by full Present");
    let SubmitOutcome::Accepted(receipt) =
        submit(&device, plan, binding, work, CompletionRequest::End)
    else {
        panic!("recovered painted damage Present1 must be accepted")
    };
    let point = receipt
        .checkpoints
        .last()
        .expect("end completion for recovered Present1")
        .point
        .clone();
    wait_bounded(&device, &point);
    println!(
        "Present1 failure intercepted before DXGI; full paints restored damage, then {:?} painted and presented",
        PARTIAL
    );
}
