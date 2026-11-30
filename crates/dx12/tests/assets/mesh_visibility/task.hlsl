// Regenerate with:
// dxc -T as_6_5 -E main -Qstrip_debug -Qstrip_reflect -Fo task.dxil task.hlsl

struct Payload {
    uint value;
};

ByteAddressBuffer values : register(t0);

[numthreads(1, 1, 1)]
void main() {
    Payload payload;
    payload.value = values.Load(0);
    DispatchMesh(1, 1, 1, payload);
}
