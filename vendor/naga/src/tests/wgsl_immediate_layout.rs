//! Tests for standard WGSL immediate-data layouts.

use alloc::vec;

use crate::{
    span::Span,
    valid::{wgsl_immediate_word_mask, WgslImmediateLayoutError},
    ArraySize, Handle, Module, Scalar, StructMember, Type, TypeInner, VectorSize,
};

fn insert(module: &mut Module, inner: TypeInner) -> Handle<Type> {
    module
        .types
        .insert(Type { name: None, inner }, Span::UNDEFINED)
}

#[test]
fn matrix_mask_excludes_column_padding() {
    let mut module = Module::default();
    let matrix = insert(
        &mut module,
        TypeInner::Matrix {
            columns: VectorSize::Quad,
            rows: VectorSize::Tri,
            scalar: Scalar::F32,
        },
    );

    assert_eq!(wgsl_immediate_word_mask(&module, matrix), Ok(0x7777));
}

#[test]
fn nested_array_is_rejected() {
    let mut module = Module::default();
    let scalar = insert(&mut module, TypeInner::Scalar(Scalar::F32));
    let array = insert(
        &mut module,
        TypeInner::Array {
            base: scalar,
            size: ArraySize::Constant(core::num::NonZeroU32::new(2).unwrap()),
            stride: 4,
        },
    );
    let structure = insert(
        &mut module,
        TypeInner::Struct {
            members: vec![StructMember {
                name: None,
                ty: array,
                binding: None,
                offset: 0,
            }],
            span: 8,
        },
    );

    assert_eq!(
        wgsl_immediate_word_mask(&module, structure),
        Err(WgslImmediateLayoutError::Array)
    );
}
