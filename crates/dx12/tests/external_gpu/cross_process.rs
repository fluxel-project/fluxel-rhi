//! Separate-process ownership transfer for Core-created shared resources.
//!
//! The child receives duplicated NT handles only after it has started. It
//! imports the buffer, texture, and two release fences into its own Core
//! device, then proves the producer's writes with GPU readback. This keeps
//! handle transfer, native queue ordering, and process-local ownership in one
//! bounded hardware fixture.

use super::*;
use fluxel_rhi_dx12::Dx12ExternalHandle;
use std::{
    io::{Read, Write},
    os::windows::{
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::CommandExt,
    },
    process::{Child, Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};
use windows::Win32::{
    Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE},
    System::Threading::{CREATE_NO_WINDOW, GetCurrentProcess},
};

const CHILD_ENV: &str = "FLUXEL_DX12_EXTERNAL_CROSS_PROCESS_CHILD";
const PROCESS_TIMEOUT: Duration = Duration::from_secs(15);
const GPU_TIMEOUT: Duration = Duration::from_secs(5);
const BUFFER_BYTES: [u8; 8] = [1, 3, 5, 7, 9, 11, 13, 15];
const CHILD_SUCCESS_MARKER: &str = "cross-process external child readback: buffer=[1, 3, 5, 7, 9, 11, 13, 15] row0=[33, 33, 33, 33, 33, 33, 33, 33] row1=[67, 67, 67, 67, 67, 67, 67, 67]";

struct ChildCleanup {
    child: Option<Child>,
}

impl ChildCleanup {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn child_mut(&mut self) -> &mut Child {
        self.child
            .as_mut()
            .expect("child must remain owned until collected")
    }

    fn wait_output(&mut self, timeout: Duration) -> Output {
        let deadline = Instant::now() + timeout;
        loop {
            match self.child_mut().try_wait().expect("poll child process") {
                Some(_) => {
                    let child = self.child.take().expect("completed child remains owned");
                    return child.wait_with_output().expect("collect child output");
                }
                None if Instant::now() >= deadline => {
                    let mut child = self.child.take().expect("timed-out child remains owned");
                    let _ = child.kill();
                    let output = child
                        .wait_with_output()
                        .expect("collect timed-out child output");
                    panic!(
                        "cross-process external consumer exceeded {timeout:?}\nstdout:\n{}\nstderr:\n{}",
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    );
                }
                None => thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}

impl Drop for ChildCleanup {
    fn drop(&mut self) {
        let Some(child) = self.child.as_mut() else {
            return;
        };
        if child.try_wait().ok().flatten().is_none() {
            let _ = child.kill();
        }
        let _ = child.wait();
    }
}

fn graphics_lane(device: &Device<fluxel_rhi_dx12::Dx12>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id
}

fn buffer_desc() -> BufferDesc {
    BufferDesc {
        label: Some("cross-process shared buffer".into()),
        size: 16,
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        memory: MemoryClass::Device,
    }
}

fn texture_desc() -> TextureDesc {
    TextureDesc {
        label: Some("cross-process shared texture".into()),
        dimension: TextureDimension::D2,
        extent: [2, 2, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        view_formats: vec![],
    }
}

fn common_transition() -> ExternalTextureTransition {
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    ExternalTextureTransition {
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
        usage: StateTransition {
            from: empty,
            to: empty,
        },
        layout: (ImageLayout::Common, ImageLayout::Common),
    }
}

fn duplicate_to_child(handle: &OwnedHandle, child: HANDLE) -> u64 {
    let mut remote = HANDLE::default();
    // SAFETY: `handle` is an owned local NT handle and `child` names the live
    // process started below. The returned handle belongs to the child process.
    unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            HANDLE(handle.as_raw_handle().cast()),
            child,
            &mut remote,
            0,
            false,
            DUPLICATE_SAME_ACCESS,
        )
    }
    .expect("duplicate shared handle into child");
    remote.0 as usize as u64
}

fn child_test_name() -> String {
    let (_, module) = module_path!()
        .split_once("::")
        .expect("integration test module path");
    format!("{module}::shared_resources_cross_process_readback")
}

unsafe fn child_handle(value: u64) -> OwnedHandle {
    // SAFETY: the parent duplicated this exact handle into this process and
    // transferred unique ownership to the child through its private stdin
    // payload. The child consumes each payload field exactly once.
    unsafe { OwnedHandle::from_raw_handle(value as usize as *mut _) }
}

fn consume_child_payload() -> [u64; 6] {
    let mut payload = String::new();
    std::io::stdin()
        .read_to_string(&mut payload)
        .expect("read parent handle payload");
    let values: Vec<_> = payload
        .split_whitespace()
        .map(|value| value.parse::<u64>().expect("numeric child handle payload"))
        .collect();
    values
        .try_into()
        .expect("exactly four handles and two fence values")
}

fn child_consumer() {
    let [
        buffer_handle,
        texture_handle,
        buffer_fence,
        texture_fence,
        buffer_value,
        texture_value,
    ] = consume_child_payload();
    let importer = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let external = importer.external().expect("DX12 external domain");
    let buffer_desc = buffer_desc();
    let texture_desc = texture_desc();
    let memory = unsafe {
        external.import_memory(
            Dx12ExternalHandle::Resource(child_handle(buffer_handle)),
            &ExternalResourceDesc {
                size: buffer_desc.size,
                offset: 0,
                usage: buffer_desc.usage,
            },
        )
    }
    .expect("import producer buffer");
    let texture = unsafe {
        external.import_texture(
            Dx12ExternalHandle::Resource(child_handle(texture_handle)),
            &texture_desc,
        )
    }
    .expect("import producer texture");
    let buffer_sync = unsafe {
        external.import_sync(Dx12ExternalHandle::Fence {
            handle: child_handle(buffer_fence),
            value: buffer_value,
        })
    }
    .expect("import producer buffer fence");
    let texture_sync = unsafe {
        external.import_sync(Dx12ExternalHandle::Fence {
            handle: child_handle(texture_fence),
            value: texture_value,
        })
    }
    .expect("import producer texture fence");

    let buffer = external.buffer(&memory).expect("external buffer");
    let image = external.texture(&texture).expect("external texture");
    let buffer_readback = importer
        .create_buffer(&BufferDesc {
            label: None,
            size: BUFFER_BYTES.len() as u64,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let texture_readback = importer
        .create_buffer(&BufferDesc {
            label: None,
            size: 512,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = importer.encoder(graphics_lane(&importer)).unwrap();
    external
        .acquire(&mut encoder, &memory, buffer_sync)
        .unwrap();
    external
        .acquire_texture(&mut encoder, &texture, texture_sync, &common_transition())
        .unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &buffer,
                    range: 0..buffer_desc.size,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: BufferUses {
                        stages: StageMask::COPY,
                        accesses: AccessMask::COPY_READ,
                    },
                },
                ownership: None,
            }),
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &image,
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
                        stages: StageMask::COPY,
                        accesses: AccessMask::COPY_READ,
                    },
                },
                layout: Some((ImageLayout::Common, ImageLayout::CopySrc)),
                ownership: None,
            }),
        ])
        .unwrap();
    encoder
        .copy_buffer(&buffer, 0, &buffer_readback, 0, BUFFER_BYTES.len() as u64)
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &image,
                mip: 0,
                origin: [0; 3],
                extent: [2, 2, 1],
                aspect: TextureAspects::COLOR,
            },
            &texture_readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 2,
            },
        )
        .unwrap();
    let buffer_ticket = encoder
        .readback_buffer(&buffer_readback, 0..BUFFER_BYTES.len() as u64)
        .unwrap();
    let texture_ticket = encoder.readback_buffer(&texture_readback, 0..512).unwrap();
    drop((buffer, image, memory, texture));
    let point = submit(
        &importer,
        graphics_lane(&importer),
        9_942,
        encoder.finish().unwrap(),
    );
    block(importer.wait_completion_timeout(&point, GPU_TIMEOUT)).unwrap();
    assert_eq!(
        unsafe {
            block(importer.read_after(buffer_ticket, &point))
                .unwrap()
                .bytes
        },
        BUFFER_BYTES
    );
    let pixels = unsafe {
        block(importer.read_after(texture_ticket, &point))
            .unwrap()
            .bytes
    };
    assert_eq!(&pixels[..8], &[0x21; 8]);
    assert_eq!(&pixels[256..264], &[0x43; 8]);
    eprintln!("{CHILD_SUCCESS_MARKER}");
}

#[test]
fn shared_resources_cross_process_readback() {
    if std::env::var_os(CHILD_ENV).is_some() {
        child_consumer();
        return;
    }

    let producer = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let external = producer.external().expect("DX12 external domain");
    let buffer_desc = buffer_desc();
    let texture_desc = texture_desc();
    let (memory, buffer_handle) = external.create_shared_buffer(&buffer_desc).unwrap();
    let (texture, texture_handle) = external.create_shared_texture(&texture_desc).unwrap();
    let buffer = external.buffer(&memory).unwrap();
    let image = external.texture(&texture).unwrap();
    let producer_lane = graphics_lane(&producer);
    let mut encoder = producer.encoder(producer_lane).unwrap();
    encoder.write_buffer(&buffer, 0, &BUFFER_BYTES).unwrap();
    let mut texels = [0u8; 512];
    texels[..8].copy_from_slice(&[0x21; 8]);
    texels[256..264].copy_from_slice(&[0x43; 8]);
    encoder
        .write_texture(
            TextureRegion {
                texture: &image,
                mip: 0,
                origin: [0; 3],
                extent: [2, 2, 1],
                aspect: TextureAspects::COLOR,
            },
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 2,
            },
            &texels,
        )
        .unwrap();
    let buffer_fence = external
        .release(&mut encoder, &memory)
        .unwrap()
        .into_native();
    let texture_fence = external
        .release_texture(&mut encoder, &texture, &common_transition())
        .unwrap()
        .into_native();
    drop((buffer, image, memory, texture));

    let Dx12ExternalHandle::Resource(buffer_handle) = buffer_handle else {
        unreachable!("shared buffer exports a resource handle");
    };
    let Dx12ExternalHandle::Resource(texture_handle) = texture_handle else {
        unreachable!("shared texture exports a resource handle");
    };
    let Some(Dx12ExternalHandle::Fence {
        handle: buffer_fence,
        value: buffer_value,
    }) = buffer_fence.into_handle()
    else {
        unreachable!("release exports a fence handle");
    };
    let Some(Dx12ExternalHandle::Fence {
        handle: texture_fence,
        value: texture_value,
    }) = texture_fence.into_handle()
    else {
        unreachable!("texture release exports a fence handle");
    };

    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            &child_test_name(),
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW.0);
    let mut child = ChildCleanup::new(command.spawn().expect("start external consumer child"));
    let target = HANDLE(child.child_mut().as_raw_handle().cast());
    let payload = [
        duplicate_to_child(&buffer_handle, target),
        duplicate_to_child(&texture_handle, target),
        duplicate_to_child(&buffer_fence, target),
        duplicate_to_child(&texture_fence, target),
        buffer_value,
        texture_value,
    ];
    drop((buffer_handle, texture_handle, buffer_fence, texture_fence));
    let mut stdin = child
        .child_mut()
        .stdin
        .take()
        .expect("child stdin remains owned by parent");
    writeln!(
        stdin,
        "{} {} {} {} {} {}",
        payload[0], payload[1], payload[2], payload[3], payload[4], payload[5]
    )
    .expect("send child handle payload");
    drop(stdin);

    let point = submit(&producer, producer_lane, 9_941, encoder.finish().unwrap());
    let output = child.wait_output(PROCESS_TIMEOUT);
    assert!(
        output.status.success(),
        "external child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(CHILD_SUCCESS_MARKER),
        "external child exited successfully without the readback marker:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    eprintln!(
        "cross-process external child diagnostics:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    block(producer.wait_completion_timeout(&point, GPU_TIMEOUT)).unwrap();
}
