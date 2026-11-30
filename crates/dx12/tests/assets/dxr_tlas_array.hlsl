// dxc -T lib_6_3 -Qstrip_reflect -Fo dxr_tlas_array.dxil dxr_tlas_array.hlsl
RWStructuredBuffer<uint> result : register(u0, space0);
RaytracingAccelerationStructure fixed_scenes[3] : register(t1, space0);
RaytracingAccelerationStructure runtime_scenes[] : register(t4, space0);

struct Payload {
    uint value;
};

uint trace_scene(RaytracingAccelerationStructure scene) {
    RayDesc ray;
    ray.Origin = float3(0.0, 0.0, -1.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.0;
    ray.TMax = 2.0;
    Payload payload;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 0xff, 0, 0, 0, ray, payload);
    return payload.value;
}

[shader("raygeneration")]
void runtime_raygen() {
    uint index = DispatchRaysIndex().x;
    result[index] = trace_scene(runtime_scenes[NonUniformResourceIndex(index)]);
}

[shader("raygeneration")]
void fixed_raygen() {
    uint index = DispatchRaysIndex().x;
    result[index] = trace_scene(fixed_scenes[NonUniformResourceIndex(index)]);
}

[shader("miss")]
void miss(inout Payload payload) {
    payload.value = 253;
}

[shader("closesthit")]
void closest_hit(inout Payload payload, BuiltInTriangleIntersectionAttributes attributes) {
    payload.value = InstanceID();
}
