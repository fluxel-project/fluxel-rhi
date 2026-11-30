//! Reconstructed CBV-array coverage for native declarations and divergent indexing.

use super::*;
use std::sync::Arc;

#[test]
fn uniform_binding_array_emits_native_cbv_array_and_nonuniform_selector() {
    let source = include_str!("../../../tests/assets/uniform_buffer_nonuniform.wgsl");
    for source in [
        source.to_owned(),
        source.replace(
            "output[i] = values[i].value.x;",
            "let item = values[i]; output[i] = item.value.x;",
        ),
    ] {
        let desc = api::ShaderDesc {
            label: Some("reconstructed uniform buffer array".into()),
            format: api::ShaderFormat::Wgsl,
            bytes: Arc::from(source.as_bytes()),
            entries: vec![api::ShaderEntryPoint {
                name: "main".into(),
                stage: api::ShaderStage::Compute,
                workgroup_size: Some([2, 1, 1]),
            }],
            required_features: vec![],
        };
        let binding = api::BindingType::UniformBuffer {
            dynamic_offset: false,
            min_size: 32,
        };
        let entry = api::BindGroupLayoutEntry {
            binding: 0,
            visibility: vec![api::ShaderStage::Compute],
            ty: binding.clone(),
            count: api::BindingCount::Fixed(2),
            partially_bound: false,
            nonuniform_indexing: true,
        };
        let compile = |entry| {
            compile_variant_with_typed_map(
                &desc,
                &desc.entries[0],
                &[],
                &[(0, 0, 0, 0, 2), (0, 2, 2, 2, 1)],
                &[
                    (0, 0, binding.clone()),
                    (
                        0,
                        2,
                        api::BindingType::StorageBuffer {
                            dynamic_offset: false,
                            min_size: 8,
                            access: api::StorageAccess::ReadWrite,
                        },
                    ),
                ],
                &[],
                &[(0, entry)],
                None,
            )
        };
        let compiled = compile(entry.clone()).unwrap();
        eprintln!("{}", compiled.hlsl);
        assert!(
            compiled
                .hlsl
                .contains("ConstantBuffer<Value> values[2] : register(b0)")
        );
        assert!(compiled.hlsl.contains("values[NonUniformResourceIndex(i)]"));
        assert!(compiled.hlsl.contains("register(u2)"));
        assert!(!compiled.hlsl.contains("cbuffer values[2]"));
        assert!(!compiled.bytes.is_empty());
        for invalid in [
            api::BindGroupLayoutEntry {
                nonuniform_indexing: false,
                ..entry.clone()
            },
            api::BindGroupLayoutEntry {
                partially_bound: true,
                ..entry.clone()
            },
            api::BindGroupLayoutEntry {
                count: api::BindingCount::RuntimeSized { max_count: 2 },
                ..entry.clone()
            },
            api::BindGroupLayoutEntry {
                ty: api::BindingType::UniformBuffer {
                    dynamic_offset: true,
                    min_size: 32,
                },
                ..entry.clone()
            },
        ] {
            assert!(matches!(compile(invalid), Err(api::Error::Unsupported(_))));
        }
    }
}

#[test]
fn uniform_binding_array_helper_accepts_uniform_and_constant_selectors_without_marker() {
    let source = r#"
struct Selector { index: u32, }
struct Value { value: vec4<u32>, }
@group(0) @binding(0) var<uniform> selector: Selector;
@group(0) @binding(1) var<uniform> values: binding_array<Value, 2>;
@group(0) @binding(2) var<storage, read_write> output: array<u32, 1>;
fn select_value() -> u32 { return values[selector.index].value.x; }
@compute @workgroup_size(1) fn main() { output[0] = select_value(); }
"#;
    let desc = api::ShaderDesc {
        label: Some("uniform buffer array uniform selector".into()),
        format: api::ShaderFormat::Wgsl,
        bytes: Arc::from(source.as_bytes()),
        entries: vec![api::ShaderEntryPoint {
            name: "main".into(),
            stage: api::ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    };
    let value_entry = api::BindGroupLayoutEntry {
        binding: 1,
        visibility: vec![api::ShaderStage::Compute],
        ty: api::BindingType::UniformBuffer {
            dynamic_offset: false,
            min_size: 16,
        },
        count: api::BindingCount::Fixed(2),
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let compile = |source: &str| {
        let mut desc = desc.clone();
        desc.bytes = Arc::from(source.as_bytes());
        compile_variant_with_typed_map(
            &desc,
            &desc.entries[0],
            &[],
            &[(0, 0, 0, 0, 1), (0, 1, 1, 0, 2), (0, 2, 2, 2, 1)],
            &[
                (
                    0,
                    0,
                    api::BindingType::UniformBuffer {
                        dynamic_offset: false,
                        min_size: 4,
                    },
                ),
                (0, 1, value_entry.ty.clone()),
                (
                    0,
                    2,
                    api::BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 4,
                        access: api::StorageAccess::ReadWrite,
                    },
                ),
            ],
            &[],
            &[(0, value_entry.clone())],
            None,
        )
    };
    let constant_source = source.replace("selector.index", "1u");
    for source in [source, constant_source.as_str()] {
        let compiled = compile(source).unwrap();
        assert!(compiled.hlsl.contains("ConstantBuffer<Value> values[2]"));
        assert!(!compiled.hlsl.contains("NonUniformResourceIndex"));
        assert!(!compiled.bytes.is_empty());
    }
}
