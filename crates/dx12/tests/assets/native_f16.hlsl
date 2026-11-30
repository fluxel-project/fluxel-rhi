// dxc -T cs_6_2 -E main -enable-16bit-types -Qstrip_debug -Fo native_f16.dxil native_f16.hlsl
#ifndef BIAS
#define BIAS 0.00048828125h
#endif

RWByteAddressBuffer values : register(u0);
groupshared half2 staged[2];

[numthreads(2, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    uint offset = lane * 4;
    half low = values.Load<half>(offset);
    half high = values.Load<half>(offset + 2);
    staged[lane] = half2(low + BIAS, high * 0.5h);
    GroupMemoryBarrierWithGroupSync();
    uint peer = 1 - lane;
    half2 other = staged[peer];
    uint output = (2 + lane) * 4;
    values.Store<half>(output, other.x - values.Load<half>(peer * 4));
    values.Store<half>(output + 2, other.y);
}
