Texture2D<float4> input_tex[3] : register(t20);
SamplerState samplers[2] : register(s1);
RWTexture2D<float4> output_tex[2] : register(u2);

[numthreads(1, 1, 1)]
void main() {
    output_tex[0][uint2(0, 0)] = input_tex[0].SampleLevel(samplers[0], float2(0.5, 0.5), 0);
    output_tex[1][uint2(0, 0)] = input_tex[2].SampleLevel(samplers[1], float2(0.5, 0.5), 0);
}
