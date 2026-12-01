//! Immutable input shapes for native in-place acceleration updates.

use super::super::Vulkan;
use super::prepared_input::PreparedInputId;
use fluxel_rhi_core::api;

#[derive(Eq, PartialEq)]
pub(super) struct RefitSignature {
    fast_trace: bool,
    compactable: bool,
    shape: Shape,
}

#[derive(Eq, PartialEq)]
enum Shape {
    Tlas { count: usize, all_null: bool },
    Blas(Vec<Geometry>),
}

#[derive(Eq, PartialEq)]
enum Geometry {
    Triangles {
        vertices: u32,
        format: api::VertexFormat,
        stride: u64,
        opaque: bool,
        indices: Option<PreparedInputId>,
        // Vulkan retains transform presence across an update. The buffer and
        // matrix values can change.
        transformed: bool,
    },
    Aabbs {
        count: u32,
        stride: u64,
        opaque: bool,
    },
}

impl RefitSignature {
    pub(super) fn from_desc(
        desc: &api::AccelerationDesc<Vulkan>,
        compactable: bool,
    ) -> Option<Self> {
        if !desc.allow_update {
            return None;
        }
        let shape = match &desc.input {
            api::AccelerationInput::Tlas(instances) => Shape::Tlas {
                count: instances.len(),
                all_null: false,
            },
            api::AccelerationInput::Blas(geometries) => Shape::Blas(
                geometries
                    .iter()
                    .map(Geometry::from_geometry)
                    .collect::<Option<_>>()?,
            ),
            api::AccelerationInput::PackedTlas(instances) => {
                // SAFETY: Core validated the packed input's device identity.
                let packed = unsafe { instances.native_ref() };
                Shape::Tlas {
                    count: instances.count() as usize,
                    all_null: packed.blas.is_empty(),
                }
            }
        };
        Some(Self {
            fast_trace: desc.fast_trace,
            compactable,
            shape,
        })
    }
}

impl Geometry {
    fn from_geometry(geometry: &api::AccelerationGeometry<Vulkan>) -> Option<Self> {
        match geometry {
            api::AccelerationGeometry::Triangles {
                vertex_count,
                vertex_format,
                stride,
                opaque,
                indices: None,
                ..
            }
            | api::AccelerationGeometry::TransformedTriangles {
                vertex_count,
                vertex_format,
                stride,
                opaque,
                indices: None,
                ..
            } => Some(Self::Triangles {
                vertices: *vertex_count,
                format: *vertex_format,
                stride: *stride,
                opaque: *opaque,
                indices: None,
                transformed: matches!(
                    geometry,
                    api::AccelerationGeometry::TransformedTriangles { .. }
                ),
            }),
            api::AccelerationGeometry::SnapshotTriangles {
                vertex_count,
                vertex_format,
                stride,
                opaque,
                indices,
                transform,
                ..
            } => {
                // SAFETY: Core validated the snapshot identity. The signature
                // retains only the token, which does not expose the storage.
                let id = unsafe { indices.native_ref() }.id.clone();
                Some(Self::Triangles {
                    vertices: *vertex_count,
                    format: *vertex_format,
                    stride: *stride,
                    opaque: *opaque,
                    indices: Some(id),
                    transformed: transform.is_some(),
                })
            }
            api::AccelerationGeometry::Aabbs {
                count,
                stride,
                opaque,
                ..
            } => Some(Self::Aabbs {
                count: *count,
                stride: *stride,
                opaque: *opaque,
            }),
            // Vulkan requires unchanged index values, which ordinary mutable
            // index buffers cannot guarantee across builds.
            _ => None,
        }
    }
}
