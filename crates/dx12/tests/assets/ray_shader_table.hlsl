// dxc -T lib_6_3 -Qstrip_reflect -Fo ray_shader_table.dxil ray_shader_table.hlsl
RWByteAddressBuffer result : register(u0, space0);
RaytracingAccelerationStructure scene : register(t1, space0);

struct Payload {
    uint index;
    uint value;
};

RayDesc ray_at(float x) {
    RayDesc ray;
    ray.Origin = float3(x, 0.0, -1.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.0;
    ray.TMax = 2.0;
    return ray;
}

[shader("raygeneration")]
void callable_raygen() {
    uint index = DispatchRaysIndex().x;
    Payload data;
    data.index = index;
    data.value = 0;
    CallShader(index, data);
    result.Store(4 * index, data.value);
}

[shader("callable")]
void callable_record(inout Payload data) {
    data.value = 0xc001 + data.index;
}

[shader("raygeneration")]
void nested_raygen() {
    uint index = DispatchRaysIndex().x;
    Payload payload;
    payload.index = index;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 0xff, index, 0, index, ray_at(0.0), payload);
    result.Store(4 * index, payload.value);
}

[shader("closesthit")]
void nested_hit(inout Payload payload, BuiltInTriangleIntersectionAttributes attributes) {
    uint instance = InstanceID();
    uint index = payload.index;
    TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 0xff, index, 0, index, ray_at(6.0), payload);
    payload.value += 100 + instance;
}

[shader("miss")]
void nested_miss(inout Payload payload) {
    payload.value = 37 + payload.index;
}
