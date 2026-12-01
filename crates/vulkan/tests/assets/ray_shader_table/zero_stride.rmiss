#version 460
#extension GL_EXT_ray_tracing : require

// glslangValidator --target-env vulkan1.2 -V zero_stride.rmiss -o zero_stride.rmiss.spv
layout(location = 0) rayPayloadInEXT uint ray_value;
layout(shaderRecordEXT, std430) buffer Record {
    uint value;
} shader_record;

void main() {
    ray_value = shader_record.value;
}
