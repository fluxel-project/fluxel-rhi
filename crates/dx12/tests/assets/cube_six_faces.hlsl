#ifdef SAMPLE_TWO_CUBES
TextureCubeArray<float4> image : register(t0);
#else
TextureCube<float4> image : register(t0);
#endif
RWByteAddressBuffer result : register(u1);
SamplerState sampler0 : register(s2);

[numthreads(1,1,1)] void main() {
    const float3 directions[6] = {
        float3( 1, 0, 0), float3(-1, 0, 0),
        float3( 0, 1, 0), float3( 0,-1, 0),
        float3( 0, 0, 1), float3( 0, 0,-1),
    };
#ifdef SAMPLE_TWO_CUBES
    for (uint cube = 0; cube < 2; ++cube) {
        for (uint face = 0; face < 6; ++face) {
            const float4 color = image.SampleLevel(sampler0, float4(directions[face], cube), 0);
            result.Store4((cube * 6 + face) * 16, asuint(color));
        }
    }
#else
    for (uint face = 0; face < 6; ++face) {
        result.Store4(face * 16, asuint(image.SampleLevel(sampler0, directions[face], 0)));
    }
#endif
}
