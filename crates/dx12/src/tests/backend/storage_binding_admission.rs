//! Native storage-buffer descriptor admission before table reservation.
//!
//! These checks open a D3D12 device but submit no GPU work. They inspect the
//! shader-visible heap around each rejected group so the error boundary stays
//! ahead of descriptor-table allocation.

use super::*;
use crate::backend::Dx12Instance;
use std::{
    future::Future,
    task::{Context, Poll, Waker},
};

fn block<T>(future: impl Future<Output = api::Result<T>>) -> api::Result<T> {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match future.as_mut().poll(&mut context) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("DX12 device opening must be immediately ready"),
    }
}

fn free_ranges(device: &api::Device<Dx12>) -> Vec<std::ops::Range<u32>> {
    // SAFETY: `device` owns this immutable native handle for the duration of
    // the observation, and the test only reads the heap's bookkeeping mutex.
    let native = unsafe { device.native_ref() };
    native.0.descriptors.views.free.lock().unwrap().clone()
}

fn storage_layout(device: &api::Device<Dx12>, dynamic_offset: bool) -> api::BindGroupLayout<Dx12> {
    device
        .create_bind_group_layout(&api::BindGroupLayoutDesc {
            label: Some("storage-buffer admission layout".into()),
            entries: vec![api::BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![api::ShaderStage::Compute],
                ty: api::BindingType::StorageBuffer {
                    dynamic_offset,
                    min_size: 16,
                    access: api::StorageAccess::ReadWrite,
                },
                count: api::BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap()
}

fn buffer(device: &api::Device<Dx12>, usage: api::BufferUsage) -> api::Buffer<Dx12> {
    device
        .create_buffer(&api::BufferDesc {
            label: Some("storage-buffer admission input".into()),
            size: 64,
            usage,
            memory: api::MemoryClass::Device,
        })
        .unwrap()
}

fn storage<'a>(
    buffer: &'a api::Buffer<Dx12>,
    range: std::ops::Range<u64>,
    view: api::StorageBufferView,
) -> api::BindingResource<'a, Dx12> {
    api::BindingResource::StorageBufferView {
        buffer,
        range,
        view,
    }
}

#[test]
fn storage_binding_rejections_precede_descriptor_table_reservation() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let layout = storage_layout(&device, false);
    let storage_buffer = buffer(
        &device,
        api::BufferUsage::STORAGE | api::BufferUsage::COPY_SRC,
    );
    let copy_buffer = buffer(&device, api::BufferUsage::COPY_SRC);
    let baseline = free_ranges(&device);
    // Exhaust the actual shader-visible table before attempting any invalid
    // bind groups. A validation result while this lease is held distinguishes
    // admission-before-reservation from reserve-then-rollback.
    // SAFETY: the device retains its native descriptor heaps for this test.
    let views = unsafe { device.native_ref() }.0.descriptors.views.clone();
    let held_start = views.allocate(VIEW_CAPACITY).unwrap();
    assert!(free_ranges(&device).is_empty());

    let plain = device.create_bind_group(&api::BindGroupDesc {
        label: Some("plain buffer must not reserve descriptors".into()),
        layout: &layout,
        entries: &[api::BindGroupEntry {
            binding: 0,
            resource: api::BindingResource::Buffer {
                buffer: &storage_buffer,
                range: 0..16,
            },
        }],
    });
    assert!(matches!(
        plain,
        Err(api::Error::Unsupported(
            "DX12 storage binding requires a raw or structured view"
        ))
    ));
    assert!(
        free_ranges(&device).is_empty(),
        "plain buffer released a table"
    );

    let bad_range = device.create_bind_group(&api::BindGroupDesc {
        label: Some("unaligned storage view must not reserve descriptors".into()),
        layout: &layout,
        entries: &[api::BindGroupEntry {
            binding: 0,
            // Core accepts 4-byte alignment. DX12 raw bases require 16.
            resource: storage(&storage_buffer, 4..20, api::StorageBufferView::Raw),
        }],
    });
    assert!(matches!(bad_range, Err(api::Error::InvalidRange)));
    assert!(
        free_ranges(&device).is_empty(),
        "invalid range released a table"
    );

    let past_end = device.create_bind_group(&api::BindGroupDesc {
        label: Some("out-of-bounds structured storage view".into()),
        layout: &layout,
        entries: &[api::BindGroupEntry {
            binding: 0,
            resource: storage(
                &storage_buffer,
                64..80,
                api::StorageBufferView::Structured { stride: 16 },
            ),
        }],
    });
    assert!(matches!(past_end, Err(api::Error::InvalidRange)));
    assert!(free_ranges(&device).is_empty());

    let wrong_usage = device.create_bind_group(&api::BindGroupDesc {
        label: Some("copy-only storage view must not reserve descriptors".into()),
        layout: &layout,
        entries: &[api::BindGroupEntry {
            binding: 0,
            resource: storage(&copy_buffer, 0..16, api::StorageBufferView::Raw),
        }],
    });
    assert!(matches!(wrong_usage, Err(api::Error::InvalidRange)));
    assert!(
        free_ranges(&device).is_empty(),
        "wrong usage released a table"
    );

    let exhausted_valid = device.create_bind_group(&api::BindGroupDesc {
        label: Some("valid storage view must observe exhausted descriptors".into()),
        layout: &layout,
        entries: &[api::BindGroupEntry {
            binding: 0,
            resource: storage(&storage_buffer, 0..16, api::StorageBufferView::Raw),
        }],
    });
    assert!(matches!(
        exhausted_valid,
        Err(api::Error::Unsupported("DX12 descriptor heap capacity"))
    ));

    views.release(held_start, VIEW_CAPACITY);
    assert_eq!(free_ranges(&device), baseline);
    let group = device
        .create_bind_group(&api::BindGroupDesc {
            label: Some("valid storage view reserves after release".into()),
            layout: &layout,
            entries: &[api::BindGroupEntry {
                binding: 0,
                resource: storage(&storage_buffer, 0..16, api::StorageBufferView::Raw),
            }],
        })
        .unwrap();
    drop(group);
    assert_eq!(free_ranges(&device), baseline);
}

#[test]
fn raw_and_structured_static_and_dynamic_storage_views_reserve_and_release() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let storage_buffer = buffer(
        &device,
        api::BufferUsage::STORAGE | api::BufferUsage::COPY_SRC,
    );
    let baseline = free_ranges(&device);

    for (dynamic_offset, view) in [
        (false, api::StorageBufferView::Raw),
        (false, api::StorageBufferView::Structured { stride: 4 }),
        (true, api::StorageBufferView::Raw),
        (true, api::StorageBufferView::Structured { stride: 4 }),
    ] {
        let layout = storage_layout(&device, dynamic_offset);
        let group = device
            .create_bind_group(&api::BindGroupDesc {
                label: Some("valid storage view reserves a table".into()),
                layout: &layout,
                entries: &[api::BindGroupEntry {
                    binding: 0,
                    resource: storage(&storage_buffer, 0..16, view),
                }],
            })
            .unwrap();
        assert_ne!(
            free_ranges(&device),
            baseline,
            "valid view did not reserve a table"
        );
        drop(group);
        assert_eq!(
            free_ranges(&device),
            baseline,
            "{view:?} dynamic={dynamic_offset} did not release its table"
        );
    }
}
