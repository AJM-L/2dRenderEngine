#pragma once

static const char* kFragmentShader = R"(

fragment half4 fragmentMain(v2f in [[stage_in]],
                            constant Uniforms& u [[buffer(0)]])
{
    float time = u.time;
    float pi = 3.14159265358979323846;
    float2 c = float2(sin(u.zoom*pi), cos(u.zoom*pi))*0.7885;
    float2 z = ((in.uv - 0.5 + u.pan) * (u.zoom - u.pan);
    int iterations = 0;
    const int max_iteration = 1000;

    for (int i = 0; i < max_iteration; ++i)
    {
        float x_temp = z.x*z.x - z.y*z.y+ c.x;
        z.y      = 2.0*z.x*z.y  + c.y;
        z.x      = x_temp;
        if (z.x*z.x + z.y*z.y > 4.0) break;
        iterations++;
    }

    float3 col = (float3(iterations)*float3(iterations) / float(max_iteration));
    return half4(half3(col), 1.0);
}
)";
