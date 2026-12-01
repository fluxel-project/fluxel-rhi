//! Configuration provenance for surface leases and explicit HDR10 metadata.

use super::*;
use std::{
    future::{Ready, ready},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

struct State {
    generation: AtomicU64,
    fail_configure: AtomicBool,
    invalidate_on_configure_failure: AtomicBool,
    acquires: AtomicU64,
    hdr_output: AtomicBool,
    metadata_calls: Mutex<Vec<(u64, Option<Hdr10Metadata>)>>,
    damage_supported: AtomicBool,
    damage_calls: Mutex<Vec<(u64, Vec<Rect>)>>,
}

struct Lease {
    state: Arc<State>,
    generation: u64,
}

// SAFETY: the test lease compares its captured generation to the one mutable
// native surface state, and has no external native side effects.
unsafe impl NativeImageLease for Lease {
    fn try_handoff(&mut self, generation: u64) -> Result<()> {
        if self.is_current(generation) {
            self.state
                .damage_calls
                .lock()
                .unwrap()
                .push((generation, Vec::new()));
            Ok(())
        } else {
            Err(Error::SurfaceOutdated)
        }
    }

    fn damage_support(&self, generation: u64) -> Result<()> {
        if !self.is_current(generation) {
            return Err(Error::SurfaceOutdated);
        }
        if self.state.damage_supported.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(Error::Unsupported("test surface damage"))
        }
    }

    fn try_handoff_with_damage(&mut self, generation: u64, damage: &[Rect]) -> Result<()> {
        self.damage_support(generation)?;
        self.state
            .damage_calls
            .lock()
            .unwrap()
            .push((generation, damage.to_vec()));
        Ok(())
    }

    fn is_current(&self, generation: u64) -> bool {
        self.generation == generation && self.state.generation.load(Ordering::Acquire) == generation
    }
}

struct SurfaceTest;

impl Backend for SurfaceTest {
    type NativeDevice = Arc<State>;
    type NativeBuffer = ();
    type NativeTexture = ();
    type NativeTextureView = ();
    type NativeVideoFrame = ();
    type NativeSampler = ();
    type NativeBindGroupLayout = ();
    type NativePipelineLayout = ();
    type NativeBindGroup = ();
    type NativeShader = ();
    type NativeRasterPipeline = ();
    type NativeComputePipeline = ();
    type NativeMeshPipeline = ();
    type NativeRayPipeline = ();
    type NativePipelineCache = ();
    type NativeAcceleration = ();
    type NativeSparseAllocation = ();
    type NativeQuerySet = ();
    type NativeEncoder = ();
    type NativeCompletion = ();
    type NativeSurface = Arc<State>;
    type NativeSurfaceImage = Lease;
    type NativeUncertainty = ();
    type Compute = Unavailable;
    type Mesh = Unavailable;
    type Ray = Unavailable;
    type Extras = Unavailable;
    type MemoryObservation = Unavailable;
}

impl SurfaceBackend for SurfaceTest {
    type ConfigureFuture<'a> = Ready<Result<()>>;
    type AcquireFuture<'a> = Ready<Result<Lease>>;

    fn generation(surface: &Arc<State>) -> u64 {
        surface.generation.load(Ordering::Acquire)
    }

    fn capabilities(_: &Arc<State>) -> Result<SurfaceCapabilities> {
        Ok(SurfaceCapabilities {
            formats: vec![
                TextureFormat::Rgba8Unorm,
                TextureFormat::Bgra8Unorm,
                TextureFormat::Rgb10a2Unorm,
            ],
            present_modes: vec![PresentMode::Fifo],
            alpha_modes: vec![CompositeAlphaMode::Opaque],
            color_spaces: vec![ColorSpace::Srgb, ColorSpace::Hdr10],
            usages: SurfaceUsage::RENDER_ATTACHMENT,
            min_extent: [1, 1],
            max_extent: [4096, 4096],
        })
    }

    fn supports_config(_: &Arc<State>, desc: &SurfaceConfig) -> Support<()> {
        if desc.extent.contains(&0)
            || !matches!(
                (desc.format, desc.color_space),
                (
                    TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm,
                    ColorSpace::Srgb
                ) | (TextureFormat::Rgb10a2Unorm, ColorSpace::Hdr10)
            )
        {
            Support::Unsupported("surface test configuration")
        } else {
            Support::Supported(())
        }
    }

    fn configure<'a>(
        surface: &'a mut Arc<State>,
        _: &'a SurfaceConfig,
    ) -> Self::ConfigureFuture<'a> {
        if surface.fail_configure.load(Ordering::Acquire) {
            if surface
                .invalidate_on_configure_failure
                .load(Ordering::Acquire)
            {
                surface.generation.fetch_add(1, Ordering::AcqRel);
            }
            return ready(Err(Error::InvalidState));
        }
        surface.generation.fetch_add(1, Ordering::AcqRel);
        ready(Ok(()))
    }

    fn acquire<'a>(surface: &'a mut Arc<State>) -> Self::AcquireFuture<'a> {
        surface.acquires.fetch_add(1, Ordering::AcqRel);
        ready(Ok(Lease {
            state: surface.clone(),
            generation: Self::generation(surface),
        }))
    }

    fn hdr10_metadata_support(surface: &Arc<State>, generation: u64) -> Support<()> {
        assert_eq!(generation, Self::generation(surface));
        if surface.hdr_output.load(Ordering::Acquire) {
            Support::Supported(())
        } else {
            Support::Unsupported("test output is SDR")
        }
    }

    fn set_hdr10_metadata(
        surface: &mut Arc<State>,
        generation: u64,
        metadata: Option<&Hdr10Metadata>,
    ) -> Result<()> {
        assert_eq!(generation, Self::generation(surface));
        surface
            .metadata_calls
            .lock()
            .unwrap()
            .push((generation, metadata.copied()));
        if metadata.is_some() && !surface.hdr_output.load(Ordering::Acquire) {
            return Err(Error::Unsupported("test output is SDR"));
        }
        Ok(())
    }
}

fn state() -> Arc<State> {
    Arc::new(State {
        generation: AtomicU64::new(0),
        fail_configure: AtomicBool::new(false),
        invalidate_on_configure_failure: AtomicBool::new(false),
        acquires: AtomicU64::new(0),
        hdr_output: AtomicBool::new(true),
        metadata_calls: Mutex::new(Vec::new()),
        damage_supported: AtomicBool::new(true),
        damage_calls: Mutex::new(Vec::new()),
    })
}

fn hdr10_metadata() -> Hdr10Metadata {
    Hdr10Metadata {
        primaries: [[34_000, 16_000], [13_250, 34_500], [7_500, 3_000]],
        white_point: [15_635, 16_450],
        max_mastering_nits: 1_000,
        min_mastering_nits_x10000: 10,
        max_content_nits: 2_000,
        max_frame_average_nits: 500,
    }
}

fn hdr10_configuration() -> SurfaceConfig {
    SurfaceConfig {
        color_space: ColorSpace::Hdr10,
        ..configuration(TextureFormat::Rgb10a2Unorm, [64, 48])
    }
}

#[test]
fn hdr10_metadata_forwards_only_valid_payloads() {
    let state = state();
    let mut surface = surface(state.clone());
    poll_ready(surface.configure(&hdr10_configuration())).unwrap();
    let valid = hdr10_metadata();
    for metadata in [
        Hdr10Metadata {
            primaries: [[34_000, 16_001], valid.primaries[1], valid.primaries[2]],
            ..valid
        },
        Hdr10Metadata {
            white_point: [25_000, 25_001],
            ..valid
        },
        Hdr10Metadata {
            min_mastering_nits_x10000: 10_000_001,
            ..valid
        },
        Hdr10Metadata {
            max_frame_average_nits: 2_001,
            ..valid
        },
    ] {
        assert_eq!(
            surface.set_hdr10_metadata(Some(&metadata)),
            Err(Error::InvalidRange)
        );
    }
    assert!(state.metadata_calls.lock().unwrap().is_empty());

    let unspecified_content = Hdr10Metadata {
        max_content_nits: 0,
        ..valid
    };
    surface.set_hdr10_metadata(Some(&valid)).unwrap();
    surface
        .set_hdr10_metadata(Some(&unspecified_content))
        .unwrap();
    let generation = surface.generation();
    assert_eq!(
        *state.metadata_calls.lock().unwrap(),
        [
            (generation, Some(valid)),
            (generation, Some(unspecified_content))
        ]
    );
}

#[test]
fn hdr10_metadata_obeys_surface_generation_and_separates_write_from_clear() {
    let state = state();
    let mut surface = surface(state.clone());
    let metadata = hdr10_metadata();
    assert_eq!(
        surface.set_hdr10_metadata(Some(&metadata)),
        Err(Error::InvalidState)
    );
    poll_ready(surface.configure(&configuration(TextureFormat::Rgba8Unorm, [64, 48]))).unwrap();
    assert_eq!(
        surface.set_hdr10_metadata(None),
        Err(Error::Unsupported("configured HDR10 surface"))
    );
    assert!(state.metadata_calls.lock().unwrap().is_empty());

    let hdr = hdr10_configuration();
    poll_ready(surface.configure(&hdr)).unwrap();
    let first = surface.generation();
    assert!(matches!(
        surface.hdr10_metadata_support(),
        Support::Supported(())
    ));
    surface.set_hdr10_metadata(Some(&metadata)).unwrap();
    state.hdr_output.store(false, Ordering::Release);
    assert!(matches!(
        surface.hdr10_metadata_support(),
        Support::Unsupported("test output is SDR")
    ));
    assert_eq!(
        surface.set_hdr10_metadata(Some(&metadata)),
        Err(Error::Unsupported("test output is SDR"))
    );
    surface.set_hdr10_metadata(None).unwrap();
    state.generation.fetch_add(1, Ordering::AcqRel);
    assert!(matches!(
        surface.hdr10_metadata_support(),
        Support::Unsupported("configured HDR10 surface")
    ));
    assert_eq!(
        surface.set_hdr10_metadata(Some(&metadata)),
        Err(Error::SurfaceOutdated)
    );
    assert_eq!(
        surface.set_hdr10_metadata(None),
        Err(Error::SurfaceOutdated)
    );

    state.hdr_output.store(true, Ordering::Release);
    poll_ready(surface.configure(&hdr)).unwrap();
    let new = surface.generation();
    assert!(new > first);
    surface.set_hdr10_metadata(Some(&metadata)).unwrap();
    surface.set_hdr10_metadata(None).unwrap();
    assert_eq!(
        *state.metadata_calls.lock().unwrap(),
        [
            (first, Some(metadata)),
            (first, Some(metadata)),
            (first, None),
            (new, Some(metadata)),
            (new, None),
        ]
    );
}

fn configuration(format: TextureFormat, extent: [u32; 2]) -> SurfaceConfig {
    SurfaceConfig {
        extent,
        format,
        present_mode: PresentMode::Fifo,
        alpha_mode: CompositeAlphaMode::Opaque,
        color_space: ColorSpace::Srgb,
        usage: SurfaceUsage::RENDER_ATTACHMENT,
        maximum_frame_latency: 1,
    }
}

fn poll_ready<T>(future: impl std::future::Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    match future
        .as_mut()
        .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
    {
        std::task::Poll::Ready(value) => value,
        std::task::Poll::Pending => panic!("surface test future unexpectedly pending"),
    }
}

fn surface(state: Arc<State>) -> Surface<SurfaceTest> {
    // SAFETY: the test device and surface use the same synthetic native state.
    let device = unsafe {
        Device::<SurfaceTest>::from_native(
            DeviceId::allocate().unwrap(),
            state.clone(),
            DeviceCapabilities::default(),
        )
    };
    // SAFETY: the test surface belongs to the device created above.
    unsafe { Surface::from_native(&device, SurfaceId::allocate().unwrap(), state) }
}

#[test]
fn present_damage_validates_without_replacing_prior_rectangles() {
    let state = state();
    let mut surface = surface(state.clone());
    poll_ready(surface.configure(&configuration(TextureFormat::Rgba8Unorm, [64, 48]))).unwrap();
    let generation = surface.generation();
    let image = poll_ready(surface.acquire()).unwrap();
    let mut binding = PresentBinding::new(image);
    let valid = Rect {
        x: 4,
        y: 6,
        width: 16,
        height: 12,
    };
    binding.set_damage(vec![valid]).unwrap();
    for invalid in [
        Rect { width: 0, ..valid },
        Rect {
            x: 63,
            width: 2,
            ..valid
        },
        Rect {
            x: u32::MAX,
            width: 1,
            ..valid
        },
    ] {
        assert_eq!(binding.set_damage(vec![invalid]), Err(Error::InvalidRange));
    }
    // SAFETY: this mock lease is current and this test observes the forwarded payload.
    unsafe { binding.try_handoff() }.unwrap();
    let calls = state.damage_calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, generation);
    assert_eq!(calls[0].1.len(), 1);
    let forwarded = calls[0].1[0];
    assert_eq!(
        (forwarded.x, forwarded.y, forwarded.width, forwarded.height),
        (valid.x, valid.y, valid.width, valid.height)
    );
}

#[test]
fn present_damage_empty_stale_and_unsupported_follow_lease_contract() {
    let state = state();
    let mut surface = surface(state.clone());
    poll_ready(surface.configure(&configuration(TextureFormat::Rgba8Unorm, [64, 48]))).unwrap();
    let generation = surface.generation();
    let rect = Rect {
        x: 0,
        y: 0,
        width: 1,
        height: 1,
    };

    let image = poll_ready(surface.acquire()).unwrap();
    let mut empty = PresentBinding::new(image);
    empty.set_damage(vec![rect]).unwrap();
    empty.set_damage(Vec::new()).unwrap();
    // SAFETY: the empty declaration is a full current-image present.
    unsafe { empty.try_handoff() }.unwrap();
    let calls = state.damage_calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, generation);
    assert!(calls[0].1.is_empty());
    drop(calls);

    let image = poll_ready(surface.acquire()).unwrap();
    let mut unsupported = PresentBinding::new(image);
    state.damage_supported.store(false, Ordering::Release);
    assert_eq!(
        unsupported.set_damage(vec![rect]),
        Err(Error::Unsupported("test surface damage"))
    );
    // Rejected nonempty damage leaves the default empty declaration intact.
    // SAFETY: the image remains current and therefore can still full-present.
    unsafe { unsupported.try_handoff() }.unwrap();
    state.damage_supported.store(true, Ordering::Release);

    let image = poll_ready(surface.acquire()).unwrap();
    let mut stale = PresentBinding::new(image);
    state.generation.fetch_add(1, Ordering::AcqRel);
    assert_eq!(stale.set_damage(vec![rect]), Err(Error::SurfaceOutdated));
    // SAFETY: the native mock rejects the stale lease before any handoff.
    assert_eq!(unsafe { stale.try_handoff() }, Err(Error::SurfaceOutdated));
    let calls = state.damage_calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1].0, generation);
    assert!(calls[1].1.is_empty());
}

#[test]
fn acquired_lease_carries_exact_successful_configuration() {
    let state = state();
    let mut surface = surface(state);
    let first = configuration(TextureFormat::Rgba8Unorm, [64, 32]);
    poll_ready(surface.configure(&first)).unwrap();
    let old = poll_ready(surface.acquire()).unwrap();
    assert_eq!(old.format(), TextureFormat::Rgba8Unorm);
    assert_eq!(old.extent(), [64, 32]);

    let second = configuration(TextureFormat::Bgra8Unorm, [128, 48]);
    poll_ready(surface.configure(&second)).unwrap();
    let new = poll_ready(surface.acquire()).unwrap();
    assert_eq!(new.format(), TextureFormat::Bgra8Unorm);
    assert_eq!(new.extent(), [128, 48]);
    assert!(!old.is_current());
}

#[test]
fn failed_configure_preserves_last_committed_lease_facts() {
    let state = state();
    let mut surface = surface(state.clone());
    let config = configuration(TextureFormat::Rgba8Unorm, [16, 16]);
    poll_ready(surface.configure(&config)).unwrap();
    state.fail_configure.store(true, Ordering::Release);
    assert_eq!(
        poll_ready(surface.configure(&configuration(TextureFormat::Bgra8Unorm, [32, 32])),),
        Err(Error::InvalidState)
    );
    let image = poll_ready(surface.acquire()).unwrap();
    assert_eq!(image.format(), TextureFormat::Rgba8Unorm);
    assert_eq!(image.extent(), [16, 16]);
}

#[test]
fn failed_configure_that_invalidates_native_state_cannot_mint_old_facts() {
    let state = state();
    let mut surface = surface(state.clone());
    let config = configuration(TextureFormat::Rgba8Unorm, [16, 16]);
    poll_ready(surface.configure(&config)).unwrap();
    state.fail_configure.store(true, Ordering::Release);
    state
        .invalidate_on_configure_failure
        .store(true, Ordering::Release);
    assert_eq!(
        poll_ready(surface.configure(&configuration(TextureFormat::Bgra8Unorm, [32, 32])),),
        Err(Error::InvalidState)
    );

    // The Core cache intentionally retains the last successful facts, but a
    // backend generation transition makes them ineligible for a new lease.
    assert!(matches!(
        poll_ready(surface.acquire()),
        Err(Error::SurfaceOutdated)
    ));
}

#[test]
fn acquire_rejects_native_generation_that_no_longer_matches_config() {
    let state = state();
    let mut surface = surface(state.clone());
    poll_ready(surface.configure(&configuration(TextureFormat::Rgba8Unorm, [16, 16]))).unwrap();
    state.generation.fetch_add(1, Ordering::AcqRel);
    assert!(matches!(
        poll_ready(surface.acquire()),
        Err(Error::SurfaceOutdated)
    ));
    assert_eq!(state.acquires.load(Ordering::Acquire), 1);
}
