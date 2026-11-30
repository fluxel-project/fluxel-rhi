// dxc -T vs_6_0 -E vs_main -Qstrip_debug -Qstrip_reflect -Fo vertex_formats.vs.dxil vertex_formats.hlsl
// dxc -T ps_6_0 -E ps_main -Qstrip_debug -Qstrip_reflect -Fo vertex_formats.ps.dxil vertex_formats.hlsl

struct Varyings {
    float4 position : SV_Position;
    float4 color : LOCATION0;
};

Varyings vs_main(float2 position : LOCATION0, float4 color : LOCATION1, uint2 flags : LOCATION2) {
    Varyings output;
    output.position = float4(position, 0.5, 1);
    output.color = flags.x == 3 && flags.y == 5 ? color : float4(0, 0, 0, 0);
    return output;
}

float4 ps_main(Varyings input) : SV_Target0 {
    return input.color;
}
