cbuffer First : register(b5, space0) { uint first; };
cbuffer Second : register(b6, space0) { uint second; };
Texture2D<float4> colors[2] : register(t5, space0);
SamplerState color_sampler : register(s5, space0);
RWByteAddressBuffer output_data : register(u5, space0);
ByteAddressBuffer independent_data : register(t5, space1);

[numthreads(1, 1, 1)]
void main() {
    float2 center = float2(0.5, 0.5);
    uint red = (uint)round(colors[0].SampleLevel(color_sampler, center, 0).r * 255);
    uint green = (uint)round(colors[1].SampleLevel(color_sampler, center, 0).g * 255);
    output_data.Store4(0, uint4(first, second, red, green));
    output_data.Store(16, independent_data.Load(0));
}
