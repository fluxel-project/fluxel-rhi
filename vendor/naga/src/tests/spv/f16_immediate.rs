//! SPIR-V lowering checks for `f16` immediate data and storage classes.

use super::{Options, PipelineOptions, Writer};
use alloc::vec::Vec;

fn write_wgsl(source: &str, stage: crate::ShaderStage) -> Writer {
    let mut parse_options = crate::front::wgsl::Options::new();
    parse_options.immediate_data = true;
    let module = crate::front::wgsl::Frontend::new_with_options(parse_options)
        .parse(source)
        .unwrap();
    let info = crate::valid::Validator::new(
        crate::valid::ValidationFlags::all(),
        crate::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();

    let mut options = Options::default();
    options.lang_version = (1, 3);
    let mut writer = Writer::new(&options).unwrap();
    writer
        .write(
            &module,
            &info,
            Some(&PipelineOptions {
                shader_stage: stage,
                entry_point: "selected".into(),
            }),
            &None,
            &mut Vec::new(),
        )
        .unwrap();
    writer
}

#[test]
fn immediate_uses_only_push_constant_f16_storage_and_outer_block() {
    let writer = write_wgsl(
        r#"
        enable f16;

        struct Nested {
            transform: mat2x2<f16>,
            factor: f16,
        }

        struct Immediates {
            prefix: f32,
            nested: Nested,
        }

        var<immediate> data: Immediates;

        @compute @workgroup_size(1)
        fn selected() {
            let value = data.prefix + f32(data.nested.factor);
        }
    "#,
        crate::ShaderStage::Compute,
    );

    let capabilities = writer.get_capabilities_used();
    assert!(capabilities.contains(&spirv::Capability::Float16));
    assert!(capabilities.contains(&spirv::Capability::StoragePushConstant16));
    assert!(!capabilities.contains(&spirv::Capability::StorageBuffer16BitAccess));
    assert!(!capabilities.contains(&spirv::Capability::UniformAndStorageBuffer16BitAccess));
    assert!(!capabilities.contains(&spirv::Capability::StorageInputOutput16));

    let mut annotations = Vec::new();
    for instruction in &writer.annotations {
        instruction.to_words(&mut annotations);
    }
    let mut block_count = 0;
    let mut saw_nested_offset = false;
    let mut saw_matrix_stride = false;
    let mut cursor = 0;
    while cursor < annotations.len() {
        let header = annotations[cursor];
        let count = (header >> 16) as usize;
        let opcode = header & 0xffff;
        if opcode == 71 && count >= 3 && annotations[cursor + 2] == spirv::Decoration::Block as u32
        {
            block_count += 1;
        }
        if opcode == 72 && count >= 5 {
            let decoration = annotations[cursor + 3];
            let value = annotations[cursor + 4];
            saw_nested_offset |= decoration == spirv::Decoration::Offset as u32 && value == 8;
            saw_matrix_stride |= decoration == spirv::Decoration::MatrixStride as u32 && value == 4;
        }
        cursor += count;
    }
    assert_eq!(
        block_count, 1,
        "only the generated outer wrapper is a Block"
    );
    assert!(saw_nested_offset);
    assert!(saw_matrix_stride);
}

#[test]
fn f16_buffer_capabilities_match_the_used_storage_classes() {
    let writer = write_wgsl(
        r#"
        enable f16;

        struct Values { value: f16 }
        @group(0) @binding(0) var<uniform> uniform_values: Values;
        @group(0) @binding(1) var<storage, read> storage_values: Values;

        @compute @workgroup_size(1)
        fn selected() {
            let value = uniform_values.value + storage_values.value;
        }
    "#,
        crate::ShaderStage::Compute,
    );

    let capabilities = writer.get_capabilities_used();
    assert!(capabilities.contains(&spirv::Capability::StorageBuffer16BitAccess));
    assert!(capabilities.contains(&spirv::Capability::UniformAndStorageBuffer16BitAccess));
    assert!(!capabilities.contains(&spirv::Capability::StoragePushConstant16));
    assert!(!capabilities.contains(&spirv::Capability::StorageInputOutput16));
}

#[test]
fn selected_entry_omits_an_unused_f16_immediate_capability() {
    let writer = write_wgsl(
        r#"
        enable f16;

        var<immediate> f16_data: f16;
        var<immediate> f32_data: f32;

        @compute @workgroup_size(1)
        fn skipped() {
            let value = f16_data;
        }

        @compute @workgroup_size(1)
        fn selected() {
            let value = f32_data;
        }
    "#,
        crate::ShaderStage::Compute,
    );

    let capabilities = writer.get_capabilities_used();
    assert!(capabilities.contains(&spirv::Capability::Float16));
    assert!(!capabilities.contains(&spirv::Capability::StoragePushConstant16));
}

#[test]
fn local_and_interface_f16_do_not_request_unrelated_storage_capabilities() {
    let local_writer = write_wgsl(
        r#"
        enable f16;

        @compute @workgroup_size(1)
        fn selected() {
            let value: f16 = 1.0h;
        }
    "#,
        crate::ShaderStage::Compute,
    );
    let local_capabilities = local_writer.get_capabilities_used();
    assert!(local_capabilities.contains(&spirv::Capability::Float16));
    assert!(!local_capabilities.contains(&spirv::Capability::StorageBuffer16BitAccess));
    assert!(!local_capabilities.contains(&spirv::Capability::UniformAndStorageBuffer16BitAccess));
    assert!(!local_capabilities.contains(&spirv::Capability::StoragePushConstant16));
    assert!(!local_capabilities.contains(&spirv::Capability::StorageInputOutput16));

    let interface_writer = write_wgsl(
        r#"
        enable f16;

        struct VertexOutput {
            @builtin(position) position: vec4<f32>,
            @location(0) value: f16,
        }

        @vertex
        fn selected() -> VertexOutput {
            return VertexOutput(vec4<f32>(), 1.0h);
        }
    "#,
        crate::ShaderStage::Vertex,
    );
    let interface_capabilities = interface_writer.get_capabilities_used();
    assert!(interface_capabilities.contains(&spirv::Capability::StorageInputOutput16));
    assert!(!interface_capabilities.contains(&spirv::Capability::StorageBuffer16BitAccess));
    assert!(
        !interface_capabilities.contains(&spirv::Capability::UniformAndStorageBuffer16BitAccess)
    );
    assert!(!interface_capabilities.contains(&spirv::Capability::StoragePushConstant16));
}
