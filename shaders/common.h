#pragma once

// Vertex shader boilerplate shared by all scenes.
// Included automatically by render-pipeline.cpp — do not include directly.

static const char* kCommonShaderSrc = R"(
#include <metal_stdlib>
using namespace metal;

struct Uniforms
{
    float2 resolution;
    float  time;
    float  zoom;
    float2 pan;
    float2 _pad;

};

struct v2f
{
    float4 position [[position]];
    float2 uv;

};

vertex v2f vertexMain(uint vid [[vertex_id]], constant Uniforms& uniforms [[buffer(0)]])
{
    float2 pos[3] = { float2(-1.0, -1.0),
                      float2( 3.0, -1.0),
                      float2(-1.0,  3.0) };
    v2f o;
    o.position = float4(pos[vid], 0.0, 1.0);
    o.uv       = pos[vid] * 2 + 0.5;
    return o;
}
)";
