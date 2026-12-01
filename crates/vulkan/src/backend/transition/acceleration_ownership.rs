//! Lower explicitly supplied AS ownership barriers to exclusive Vulkan storage.

use super::{
    Error, Result, Vulkan, VulkanEncoder, accesses, api, ownership, pipeline_barrier, stages, vk,
};

pub(super) fn record(
    encoder: &mut VulkanEncoder,
    target: &api::AccelerationStructure<Vulkan>,
    before: api::AccessScope,
    after: api::AccessScope,
    endpoints: api::OwnershipTransfer,
) -> Result<()> {
    let transfer = ownership(encoder, Some(endpoints))?.expect("explicit ownership transfer");
    if transfer.src == vk::QUEUE_FAMILY_IGNORED {
        return Err(Error::Unsupported(
            "Vulkan distinct acceleration queue families",
        ));
    }
    let scope = if transfer.release { before } else { after };
    let native_stages = acceleration_transfer_stages(encoder, scope)?;
    let native_access = accesses(scope.accesses)?;
    let (from_stage, to_stage, source_access, destination_access) = if transfer.release {
        (
            native_stages,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            native_access,
            vk::AccessFlags::empty(),
        )
    } else {
        (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            native_stages,
            vk::AccessFlags::empty(),
            native_access,
        )
    };
    // SAFETY: Core checked target provenance. Retain the acceleration that
    // owns this buffer through both native barriers' respective completions.
    let acceleration = unsafe { target.native_ref() };
    let barrier = vk::BufferMemoryBarrier::default()
        .src_access_mask(source_access)
        .dst_access_mask(destination_access)
        .src_queue_family_index(transfer.src)
        .dst_queue_family_index(transfer.dst)
        .buffer(acceleration.backing_buffer())
        .offset(0)
        .size(vk::WHOLE_SIZE);
    pipeline_barrier(encoder, from_stage, to_stage, &[], &[barrier], &[]);
    encoder.accelerations.push(acceleration.clone());
    Ok(())
}

fn acceleration_transfer_stages(
    encoder: &VulkanEncoder,
    scope: api::AccessScope,
) -> Result<vk::PipelineStageFlags> {
    use api::{AccessMask as Access, StageMask as Stage};
    let compute = encoder.lane.ordinal == 1 || encoder.device.graphics_compute;
    let acceleration_access = Access::ACCEL_READ | Access::ACCEL_WRITE;
    if scope.accesses == Access::ALL && scope.stages == Stage::ALL_COMMANDS {
        return Ok(vk::PipelineStageFlags::ALL_COMMANDS);
    }
    if !acceleration_access.contains(scope.accesses) {
        return Err(Error::Unsupported("Vulkan acceleration ownership access"));
    }
    let mut shader_stages = Stage::EMPTY;
    if encoder.lane.ordinal == 0 {
        shader_stages |= Stage::VERTEX | Stage::FRAGMENT | Stage::TASK | Stage::MESH;
    }
    let mut supported = shader_stages;
    if compute {
        shader_stages |= Stage::COMPUTE;
        supported |= Stage::ACCELERATION | Stage::COMPUTE | Stage::RAY;
    }
    if scope.stages != Stage::ALL_COMMANDS && !supported.contains(scope.stages) {
        return Err(Error::Unsupported(
            "Vulkan acceleration ownership stage on lane",
        ));
    }
    if scope.accesses.contains(Access::ACCEL_WRITE)
        && (!compute || !scope.stages.contains(Stage::ACCELERATION))
    {
        return Err(Error::Unsupported(
            "Vulkan acceleration ownership write stage",
        ));
    }
    let mut readable = supported.0 & (Stage::ACCELERATION | Stage::RAY).0;
    if encoder.device.ray_support.query {
        readable |= shader_stages.0;
    }
    if scope.accesses.contains(Access::ACCEL_READ) && scope.stages.0 & readable == 0 {
        return Err(Error::Unsupported(
            "Vulkan acceleration ownership read stage",
        ));
    }
    stages(scope.stages)
}
