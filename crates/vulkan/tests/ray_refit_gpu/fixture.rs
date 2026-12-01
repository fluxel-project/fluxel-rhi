//! Shared geometry and synchronization helpers for refit hardware cases.

use fluxel_rhi_core::api::*;

#[derive(Clone, Copy)]
pub(super) enum FixtureGeometry {
    Triangles,
    Aabbs,
}

impl FixtureGeometry {
    pub(super) fn byte_len(self) -> u64 {
        match self {
            Self::Triangles => 36,
            Self::Aabbs => 24,
        }
    }

    pub(super) fn data_at(self, x: f32) -> Vec<u8> {
        let values = match self {
            Self::Triangles => vec![x - 1.0, -1.0, 0.0, x + 1.0, -1.0, 0.0, x, 1.0, 0.0],
            Self::Aabbs => vec![x - 1.0, -1.0, -0.25, x + 1.0, 1.0, 0.25],
        };
        values.into_iter().flat_map(f32::to_ne_bytes).collect()
    }

    pub(super) fn blas_desc(
        self,
        data: &Buffer<fluxel_rhi_vulkan::Vulkan>,
        opaque: bool,
    ) -> AccelerationDesc<fluxel_rhi_vulkan::Vulkan> {
        let geometry = match self {
            Self::Triangles => AccelerationGeometry::Triangles {
                vertices: data.clone(),
                vertex_offset: 0,
                vertex_count: 3,
                vertex_format: VertexFormat::Float32(3),
                stride: 12,
                indices: None,
                opaque,
            },
            Self::Aabbs => AccelerationGeometry::Aabbs {
                data: data.clone(),
                offset: 0,
                stride: 24,
                count: 1,
                opaque,
            },
        };
        AccelerationDesc {
            input: AccelerationInput::Blas(vec![geometry]),
            fast_trace: true,
            allow_update: true,
        }
    }
}

pub(super) fn dispatch(
    compute: &ComputeDomain<'_, fluxel_rhi_vulkan::Vulkan>,
    encoder: &mut CommandEncoder<fluxel_rhi_vulkan::Vulkan>,
    pipeline: &ComputePipeline<fluxel_rhi_vulkan::Vulkan>,
    group: &BindGroup<fluxel_rhi_vulkan::Vulkan>,
) {
    let mut pass = compute.begin(encoder).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.set_bind_group(0, group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
}

pub(super) fn texture_to_compute(
    texture: &Texture<fluxel_rhi_vulkan::Vulkan>,
) -> ResourceTransition<'_, fluxel_rhi_vulkan::Vulkan> {
    texture_transition(
        texture,
        ImageLayout::Undefined,
        ImageLayout::General,
        StageMask::EMPTY,
        AccessMask::EMPTY,
        StageMask::COMPUTE,
        AccessMask::SHADER_WRITE,
    )
}

pub(super) fn texture_to_copy(
    texture: &Texture<fluxel_rhi_vulkan::Vulkan>,
) -> ResourceTransition<'_, fluxel_rhi_vulkan::Vulkan> {
    texture_transition(
        texture,
        ImageLayout::General,
        ImageLayout::CopySrc,
        StageMask::COMPUTE,
        AccessMask::SHADER_WRITE,
        StageMask::COPY,
        AccessMask::COPY_READ,
    )
}

fn texture_transition(
    texture: &Texture<fluxel_rhi_vulkan::Vulkan>,
    old_layout: ImageLayout,
    new_layout: ImageLayout,
    from_stages: StageMask,
    from_accesses: AccessMask,
    to_stages: StageMask,
    to_accesses: AccessMask,
) -> ResourceTransition<'_, fluxel_rhi_vulkan::Vulkan> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition {
            from: TextureUses {
                stages: from_stages,
                accesses: from_accesses,
            },
            to: TextureUses {
                stages: to_stages,
                accesses: to_accesses,
            },
        },
        layout: Some((old_layout, new_layout)),
        ownership: None,
    })
}
