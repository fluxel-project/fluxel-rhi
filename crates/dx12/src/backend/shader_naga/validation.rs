//! Naga capabilities admitted by the DX12 WGSL route.

use fluxel_rhi_core::api::{self, Error, Result};

pub(in crate::backend) fn requires_f16(desc: &api::ShaderDesc) -> bool {
    desc.required_features
        .iter()
        .any(|feature| feature == api::SHADER_FEATURE_F16)
}

pub(super) fn requires_view_index(desc: &api::ShaderDesc) -> bool {
    desc.required_features
        .iter()
        .any(|feature| feature == api::SHADER_FEATURE_VIEW_INDEX)
}

pub(super) fn uses_entry_builtin(
    module: &naga::Module,
    entry: &naga::EntryPoint,
    builtins: &[naga::BuiltIn],
) -> bool {
    fn uses(
        module: &naga::Module,
        ty: naga::Handle<naga::Type>,
        binding: Option<&naga::Binding>,
        builtins: &[naga::BuiltIn],
    ) -> bool {
        if matches!(binding, Some(naga::Binding::BuiltIn(builtin)) if builtins.contains(builtin)) {
            return true;
        }
        matches!(&module.types[ty].inner, naga::TypeInner::Struct { members, .. }
            if members.iter().any(|member| uses(module, member.ty, member.binding.as_ref(), builtins)))
    }
    entry
        .function
        .arguments
        .iter()
        .any(|arg| uses(module, arg.ty, arg.binding.as_ref(), builtins))
}

pub(super) fn validate_uniform_sizes(module: &naga::Module) -> Result<()> {
    for (_, global) in module
        .global_variables
        .iter()
        .filter(|(_, global)| global.space == naga::AddressSpace::Uniform)
    {
        let ty = match module.types[global.ty].inner {
            naga::TypeInner::BindingArray { base, .. } => base,
            _ => global.ty,
        };
        let size = module.types[ty]
            .inner
            .try_size(module.to_ctx())
            .map(u64::from)
            .ok_or(Error::Unsupported("DX12 WGSL uniform size overflow"))?;
        if size > super::super::descriptor::MAX_UNIFORM_BUFFER_BINDING_SIZE {
            return Err(Error::Unsupported(
                "DX12 WGSL uniform exceeds the constant buffer size",
            ));
        }
    }
    Ok(())
}

pub(super) fn uses_packed_dot(module: &naga::Module) -> bool {
    let uses_dot = |arena: &naga::Arena<naga::Expression>| {
        arena.iter().any(|(_, expr)| {
            matches!(
                expr,
                naga::Expression::Math {
                    fun: naga::MathFunction::Dot4I8Packed | naga::MathFunction::Dot4U8Packed,
                    ..
                }
            )
        })
    };
    uses_dot(&module.global_expressions)
        || module
            .functions
            .iter()
            .any(|(_, function)| uses_dot(&function.expressions))
        || module
            .entry_points
            .iter()
            .any(|entry| uses_dot(&entry.function.expressions))
}

pub(super) fn validation_capabilities(desc: &api::ShaderDesc) -> naga::valid::Capabilities {
    let mut caps = naga::valid::Capabilities::MULTISAMPLED_SHADING
        | naga::valid::Capabilities::DUAL_SOURCE_BLENDING
        // This gates standard f32 pack/unpack/quantize builtins, not the
        // WGSL f16 extension. DXC provides the corresponding operations on
        // every DX12 shader-model route we admit.
        | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
        | naga::valid::Capabilities::UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | naga::valid::Capabilities::SAMPLER_NON_UNIFORM_INDEXING
        | naga::valid::Capabilities::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | naga::valid::Capabilities::STORAGE_TEXTURE_ARRAY_NON_UNIFORM_INDEXING;
    if desc.required_features.iter().any(|feature| {
        matches!(
            feature.as_str(),
            api::SHADER_FEATURE_PUSH_CONSTANTS | api::SHADER_FEATURE_IMMEDIATE_DATA
        )
    }) {
        caps |= naga::valid::Capabilities::PUSH_CONSTANT;
    }
    if requires_f16(desc) {
        caps |= naga::valid::Capabilities::SHADER_FLOAT16;
        if super::immediates::required(desc) {
            caps |= naga::valid::Capabilities::FLOAT16_IMMEDIATE_DATA;
        }
    }
    if requires_view_index(desc) {
        caps |= naga::valid::Capabilities::MULTIVIEW;
    }
    if desc
        .required_features
        .iter()
        .any(|x| x == api::SHADER_FEATURE_RAY_QUERY)
    {
        caps |= naga::valid::Capabilities::RAY_QUERY;
    }
    if desc
        .required_features
        .iter()
        .any(|x| x == "shaderClipDistance")
    {
        caps |= naga::valid::Capabilities::CLIP_DISTANCE;
    }
    if desc
        .required_features
        .iter()
        .any(|feature| feature == api::SHADER_FEATURE_PRIMITIVE_INDEX)
    {
        caps |= naga::valid::Capabilities::PRIMITIVE_INDEX;
    }
    if desc
        .required_features
        .iter()
        .any(|feature| feature == api::SHADER_FEATURE_EARLY_DEPTH_TEST)
    {
        caps |= naga::valid::Capabilities::EARLY_DEPTH_TEST;
    }
    if desc
        .required_features
        .iter()
        .any(|feature| feature == super::super::SUBGROUP_FEATURE)
    {
        caps |= naga::valid::Capabilities::SUBGROUP;
    }
    if desc.required_features.iter().any(|x| {
        x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_ADD
            || x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_ADD
            || x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_MIN
            || x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32SINT_MAX
            || x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_MIN
            || x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_MAX
            || x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_XOR
            || x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_AND
            || x == api::SHADER_FEATURE_TEXTURE_ATOMIC_R32UINT_OR
    }) {
        caps |= naga::valid::Capabilities::TEXTURE_ATOMIC;
    }
    caps
}

pub(super) fn validate_entry(module: &naga::Module, entry: &naga::EntryPoint) -> Result<()> {
    if matches!(
        entry.early_depth_test,
        Some(naga::EarlyDepthTest::Allow { .. })
    ) {
        return Err(Error::Unsupported("DX12 WGSL conservative fragment depth"));
    }
    // A compute wave need not contain consecutive local invocation indices.
    // Naga's formulas based on a contiguous partition cannot identify waves.
    if entry
        .function
        .arguments
        .iter()
        .any(|arg| uses_workgroup_subgroup_identity(module, arg.ty, arg.binding.as_ref()))
    {
        return Err(Error::Unsupported("DX12 WGSL subgroup ID and count"));
    }
    // Radeon 780M driver 32.0.31056.16 can turn WaveReadLaneAt into a
    // self-read when its index is WaveReadLaneFirst(WaveGetLaneIndex()).
    // Refuse this direct WGSL form until there is a qualified native route.
    if uses_entry_builtin(module, entry, &[naga::BuiltIn::SubgroupInvocationId])
        && shuffles_broadcast_lane(
            module,
            &entry.function,
            &entry.function.body,
            &mut Vec::new(),
        )
    {
        return Err(Error::Unsupported(
            "DX12 WGSL shuffle with broadcast-first lane index",
        ));
    }
    Ok(())
}

fn shuffles_broadcast_lane(
    module: &naga::Module,
    function: &naga::Function,
    block: &naga::Block,
    broadcast_lanes: &mut Vec<naga::Handle<naga::Expression>>,
) -> bool {
    use naga::{GatherMode, Statement};
    block.iter().any(|statement| match statement {
        Statement::SubgroupGather {
            mode: GatherMode::BroadcastFirst,
            argument,
            result,
        } if is_subgroup_lane_input(module, function, *argument) => {
            broadcast_lanes.push(*result);
            false
        }
        Statement::SubgroupGather {
            mode: GatherMode::Shuffle(index),
            ..
        } => broadcast_lanes.contains(index),
        Statement::Block(block) => {
            shuffles_broadcast_lane(module, function, block, broadcast_lanes)
        }
        Statement::If { accept, reject, .. } => {
            shuffles_broadcast_lane(module, function, accept, broadcast_lanes)
                || shuffles_broadcast_lane(module, function, reject, broadcast_lanes)
        }
        Statement::Switch { cases, .. } => cases
            .iter()
            .any(|case| shuffles_broadcast_lane(module, function, &case.body, broadcast_lanes)),
        Statement::Loop {
            body, continuing, ..
        } => {
            shuffles_broadcast_lane(module, function, body, broadcast_lanes)
                || shuffles_broadcast_lane(module, function, continuing, broadcast_lanes)
        }
        _ => false,
    })
}

fn is_subgroup_lane_input(
    module: &naga::Module,
    function: &naga::Function,
    value: naga::Handle<naga::Expression>,
) -> bool {
    use naga::{Binding, BuiltIn, Expression, TypeInner};
    let binding = match function.expressions[value] {
        Expression::FunctionArgument(index) => &function.arguments[index as usize].binding,
        Expression::AccessIndex { base, index } => {
            let Expression::FunctionArgument(argument) = function.expressions[base] else {
                return false;
            };
            let TypeInner::Struct { members, .. } =
                &module.types[function.arguments[argument as usize].ty].inner
            else {
                return false;
            };
            &members[index as usize].binding
        }
        _ => return false,
    };
    matches!(
        binding,
        Some(Binding::BuiltIn(BuiltIn::SubgroupInvocationId))
    )
}

fn uses_workgroup_subgroup_identity(
    module: &naga::Module,
    ty: naga::Handle<naga::Type>,
    binding: Option<&naga::Binding>,
) -> bool {
    if matches!(
        binding,
        Some(naga::Binding::BuiltIn(
            naga::BuiltIn::SubgroupId | naga::BuiltIn::NumSubgroups
        ))
    ) {
        return true;
    }
    if let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner {
        return members.iter().any(|member| {
            uses_workgroup_subgroup_identity(module, member.ty, member.binding.as_ref())
        });
    }
    false
}

pub(super) fn texture_atomic_only(
    module: &naga::Module,
    expected: naga::AtomicFunction,
    expected_format: naga::StorageFormat,
) -> bool {
    module.functions.iter().all(|(_, function)| {
        atomic_only_block(
            module,
            &function.expressions,
            &function.arguments,
            &function.body,
            expected,
            expected_format,
        )
    }) && module.entry_points.iter().all(|entry| {
        atomic_only_block(
            module,
            &entry.function.expressions,
            &entry.function.arguments,
            &entry.function.body,
            expected,
            expected_format,
        )
    })
}

fn atomic_only_block(
    module: &naga::Module,
    expressions: &naga::Arena<naga::Expression>,
    arguments: &[naga::FunctionArgument],
    block: &naga::Block,
    expected: naga::AtomicFunction,
    expected_format: naga::StorageFormat,
) -> bool {
    block.iter().all(|statement| match statement {
        naga::Statement::ImageAtomic { image, fun, .. } => {
            *fun == expected
                && image_storage_format(module, expressions, arguments, *image)
                    == Some(expected_format)
        }
        // Buffer and workgroup atomics require a different public route.
        naga::Statement::Atomic { .. } => false,
        naga::Statement::Block(block) => atomic_only_block(
            module,
            expressions,
            arguments,
            block,
            expected,
            expected_format,
        ),
        naga::Statement::If { accept, reject, .. } => {
            atomic_only_block(
                module,
                expressions,
                arguments,
                accept,
                expected,
                expected_format,
            ) && atomic_only_block(
                module,
                expressions,
                arguments,
                reject,
                expected,
                expected_format,
            )
        }
        naga::Statement::Switch { cases, .. } => cases.iter().all(|case| {
            atomic_only_block(
                module,
                expressions,
                arguments,
                &case.body,
                expected,
                expected_format,
            )
        }),
        naga::Statement::Loop {
            body, continuing, ..
        } => {
            atomic_only_block(
                module,
                expressions,
                arguments,
                body,
                expected,
                expected_format,
            ) && atomic_only_block(
                module,
                expressions,
                arguments,
                continuing,
                expected,
                expected_format,
            )
        }
        _ => true,
    })
}

fn image_storage_format(
    module: &naga::Module,
    expressions: &naga::Arena<naga::Expression>,
    arguments: &[naga::FunctionArgument],
    image: naga::Handle<naga::Expression>,
) -> Option<naga::StorageFormat> {
    image_storage_type(module, expressions, arguments, image)
        .and_then(|ty| storage_format(module, ty))
}

fn image_storage_type(
    module: &naga::Module,
    expressions: &naga::Arena<naga::Expression>,
    arguments: &[naga::FunctionArgument],
    image: naga::Handle<naga::Expression>,
) -> Option<naga::Handle<naga::Type>> {
    use naga::Expression as E;
    let ty = match &expressions[image] {
        E::GlobalVariable(global) => module.global_variables[*global].ty,
        E::FunctionArgument(index) => arguments.get(*index as usize)?.ty,
        E::Access { base, .. } | E::AccessIndex { base, .. } => {
            let ty = image_storage_type(module, expressions, arguments, *base)?;
            return Some(match &module.types[ty].inner {
                naga::TypeInner::BindingArray { base, .. } => *base,
                _ => ty,
            });
        }
        _ => return None,
    };
    match &module.types[ty].inner {
        naga::TypeInner::BindingArray { base, .. } => Some(*base),
        _ => Some(ty),
    }
}

fn storage_format(
    module: &naga::Module,
    ty: naga::Handle<naga::Type>,
) -> Option<naga::StorageFormat> {
    match module.types[ty].inner {
        naga::TypeInner::Image {
            class: naga::ImageClass::Storage { format, .. },
            ..
        } => Some(format),
        _ => None,
    }
}

#[cfg(test)]
#[path = "../../tests/shader_naga/validation.rs"]
mod tests;
