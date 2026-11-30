// Native storage layout-inference fixture.
//
// Regenerate the retained-reflection artifacts with:
// dxc -T cs_6_0 -E main -D DOMAIN_RAW=1 -Qstrip_debug -Fo raw.dxil storage.hlsl
// dxc -T cs_6_0 -E main -D DOMAIN_STRUCTURED=1 -Qstrip_debug -Fo structured.dxil storage.hlsl
// Regenerate the stripped artifact used to check optional DXC reflection:
// dxc -T cs_6_0 -E main -D DOMAIN_RAW=1 -Qstrip_debug -Qstrip_reflect -Fo raw_stripped.dxil storage.hlsl

#if defined(DOMAIN_RAW)
ByteAddressBuffer input : register(t0);
RWByteAddressBuffer output : register(u1);

[numthreads(1, 1, 1)]
void main() {
    output.Store(0, input.Load(0) + 17u);
}
#elif defined(DOMAIN_STRUCTURED)
struct Record {
    uint value;
    uint pad0;
    uint pad1;
    uint pad2;
};

StructuredBuffer<Record> input : register(t0);
RWStructuredBuffer<Record> output : register(u1);

[numthreads(1, 1, 1)]
void main() {
    output[0].value = input[0].value + 29u;
}
#else
#error Define DOMAIN_RAW or DOMAIN_STRUCTURED.
#endif
