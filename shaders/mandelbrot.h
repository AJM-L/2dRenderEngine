#pragma once

static const char* kFragmentShader = R"(
fragment half4 fragmentMain(v2f in [[stage_in]],
                            constant Uniforms& u [[buffer(0)]])
{
    float time = u.time;
    float2 c = (in.uv - 0.5) / u.zoom + 0.5 + u.pan;
    float x = 0.0, y = 0.0, x_temp = 0.0;
    int iterations = 0;
    const int max_iteration = 1000;

    for (int i = 0; i < max_iteration; ++i)
    {
        x_temp = x*x - y*y + c.x;
        y      = 2.0*x*y  + c.y;
        x      = x_temp;
        if (x*x + y*y > 4.0) break;
        iterations++;
    }

    float3 col = float3(iterations) / float(max_iteration);
    return half4(half3(col), 1.0);
}
)";
