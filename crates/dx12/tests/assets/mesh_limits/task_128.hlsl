// Regenerate with:
// dxc -T as_6_5 -E main -Qstrip_debug -Qstrip_reflect -Fo task_128.dxil task_128.hlsl

struct Payload {
    uint value;
};

[numthreads(128, 1, 1)]
void main() {
    Payload payload;
    payload.value = 1;
    DispatchMesh(1, 1, 1, payload);
}
