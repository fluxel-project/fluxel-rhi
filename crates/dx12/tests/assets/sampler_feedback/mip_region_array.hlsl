Texture2DArray<float4> paired : register(t0);
SamplerState samp : register(s1);
FeedbackTexture2DArray<SAMPLER_FEEDBACK_MIP_REGION_USED> feedback : register(u2);

[numthreads(1, 1, 1)]
void main() {
    feedback.WriteSamplerFeedbackLevel(
        paired, samp, float3(0.0625, 0.0625, 1.0), 0.0);
}
