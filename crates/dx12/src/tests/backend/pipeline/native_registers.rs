//! Native-register assignment admission and reflected-range regressions.
//!
//! These cases deliberately stop at layout creation or retained layout
//! metadata. They prove that malformed explicit maps are rejected before a
//! pipeline can consume them; the separate integration fixture covers valid
//! cross-class and cross-space mappings.

use super::*;
use crate::{Dx12, Dx12Instance};

#[path = "../support.rs"]
mod support;

fn storage(binding: u32, count: api::BindingCount) -> api::BindGroupLayoutEntry {
    api::BindGroupLayoutEntry {
        binding,
        visibility: vec![api::ShaderStage::Compute],
        ty: api::BindingType::StorageBuffer {
            dynamic_offset: false,
            min_size: 16,
            access: api::StorageAccess::Read,
        },
        count,
        partially_bound: false,
        nonuniform_indexing: false,
    }
}

fn native(group: u32, binding: u32, register: u32) -> api::NativeBindingRegister {
    api::NativeBindingRegister {
        group,
        binding,
        register,
    }
}

fn open_device() -> api::Device<Dx12> {
    support::block(Dx12Instance::new().unwrap().open_default()).unwrap()
}

fn assert_layout_rejected(
    device: &api::Device<Dx12>,
    desc: &api::PipelineLayoutDesc<'_, Dx12>,
    registers: &[api::NativeBindingRegister],
    expected: api::Error,
) {
    assert_eq!(
        device.pipeline_layout_native_register_support(desc, registers),
        Err(expected.clone())
    );
    assert_eq!(
        device
            .create_pipeline_layout_with_native_registers(desc, registers)
            .map(drop),
        Err(expected)
    );
}

#[test]
fn explicit_native_register_map_rejects_duplicate_missing_unknown_overlap_and_overflow() {
    let device = open_device();
    assert!(device.capabilities().native_binding_registers);
    let group = device
        .create_bind_group_layout(&api::BindGroupLayoutDesc {
            label: None,
            entries: vec![
                storage(0, api::BindingCount::One),
                storage(1, api::BindingCount::One),
            ],
        })
        .unwrap();
    let groups = [&group];
    let desc = api::PipelineLayoutDesc {
        label: None,
        groups: &groups,
        push_constants: &[],
    };

    for registers in [
        vec![native(0, 0, 4), native(0, 0, 5), native(0, 1, 6)],
        vec![native(0, 0, 4)],
        vec![native(0, 0, 4), native(0, 1, 6), native(0, 9, 7)],
    ] {
        assert_layout_rejected(&device, &desc, &registers, api::Error::InvalidState);
    }
    assert_layout_rejected(
        &device,
        &desc,
        &[native(0, 0, 4), native(0, 1, 4)],
        api::Error::Unsupported("DX12 native register ranges overlap"),
    );
    assert_layout_rejected(
        &device,
        &desc,
        &[native(0, 0, u32::MAX), native(0, 1, 4)],
        api::Error::InvalidRange,
    );
}

#[test]
fn explicit_native_register_map_reserves_immediate_cbv_register() {
    let device = open_device();
    assert!(device.capabilities().native_binding_registers);
    let group = device
        .create_bind_group_layout(&api::BindGroupLayoutDesc {
            label: None,
            entries: vec![api::BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![api::ShaderStage::Compute],
                ty: api::BindingType::UniformBuffer {
                    dynamic_offset: false,
                    min_size: 16,
                },
                count: api::BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let groups = [&group];
    let constants = [api::PushConstantRange {
        stages: vec![api::ShaderStage::Compute],
        range: 0..4,
    }];
    let desc = api::PipelineLayoutDesc {
        label: None,
        groups: &groups,
        push_constants: &constants,
    };

    assert_layout_rejected(
        &device,
        &desc,
        &[native(0, 0, IMMEDIATE_REGISTER)],
        api::Error::Unsupported("DX12 immediate register overlaps a uniform binding"),
    );
}

#[test]
fn explicit_native_runtime_capacity_requires_exact_start_and_fixed_ranges_stay_bounded() {
    let device = open_device();
    assert!(device.capabilities().native_binding_registers);
    if !device.capabilities().runtime_sized_binding_arrays {
        println!("SKIP: DX12 adapter does not advertise runtime-sized binding arrays");
        return;
    }
    let group = device
        .create_bind_group_layout(&api::BindGroupLayoutDesc {
            label: None,
            entries: vec![
                storage(0, api::BindingCount::Fixed(2)),
                storage(1, api::BindingCount::RuntimeSized { max_count: 3 }),
            ],
        })
        .unwrap();
    let groups = [&group];
    let desc = api::PipelineLayoutDesc {
        label: None,
        groups: &groups,
        push_constants: &[],
    };
    let layout = device
        .create_pipeline_layout_with_native_registers(&desc, &[native(0, 0, 12), native(0, 1, 5)])
        .unwrap();
    // SAFETY: `layout` remains live and its immutable native state is only
    // consulted by this test; no native object is mutated or retained.
    let state = unsafe { layout.native_ref() };
    let unbounded = 5..u64::from(u32::MAX) + 1;
    assert_eq!(
        state
            .0
            .validate_native_binding(api::ShaderStage::Compute, 0, 1, unbounded),
        Ok(())
    );
    assert!(matches!(
        state.0.validate_native_binding(
            api::ShaderStage::Compute,
            0,
            1,
            6..u64::from(u32::MAX) + 1,
        ),
        Err(api::Error::Shader(message))
            if message == "DX12 native runtime register range requires a mapped capacity"
    ));
    assert!(matches!(
        state.0.validate_native_binding(
            api::ShaderStage::Compute,
            0,
            1,
            12..u64::from(u32::MAX) + 1,
        ),
        Err(api::Error::Shader(message))
            if message == "DX12 native runtime register range requires a mapped capacity"
    ));
    assert_eq!(
        state
            .0
            .validate_native_binding(api::ShaderStage::Compute, 0, 1, 12..14),
        Ok(())
    );
    assert!(matches!(
        state
            .0
            .validate_native_binding(api::ShaderStage::Compute, 0, 1, 12..15),
        Err(api::Error::Shader(message)) if message.contains("is not fully mapped")
    ));
}
