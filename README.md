# 2D Fragment-Shader Harness
AJ Matheson-Lieber

A minimal Metal + C++ harness for 2D math visualizations. The vertex shader emits a full-screen triangle and the fragment shader does all of the work, Shadertoy-style. Iterate on visualizations by editing one string.

## Dependencies

Ships with **metal-cpp** and **metal-cpp-extensions**. Requires Apple Clang with C++17 support. macOS only.

## Build

```
make           # optimized build → build/render-pipeline
make DEBUG=1   # -g, no optimizations
make ASAN=1    # +address sanitizer
make clean
```

## Run

```
./build/render-pipeline
```

A 1024×1024 window opens with a UV gradient whose blue channel pulses on `sin(time)`.

### Write Video

Render directly to a visualization package instead of opening the window:

```
./build/render-pipeline --video output.mov
```

This creates a new folder under `visualizations/` containing `output.mov` and `shader-info.txt`.

Useful variants:

```
./build/render-pipeline --video output.mov --duration 24 --fps 60 --size 1024x1024
./build/render-pipeline --video output.mov --seconds 4 --width 1920 --height 1080
```

Video mode uses deterministic frame time (`frame / fps`). Each run creates a new timestamped folder.

### Controls

- **Scroll** — zoom in/out
- **Left-click drag** — pan
- **⌘W** — close window
- **⌘Q** — quit

## Writing a visualization

Everything relevant lives in `src/render-pipeline/render-pipeline.cpp`. Edit the `shaderSrc` string inside `Renderer::buildShaders`.

The fragment shader receives one uniform block:

```metal
struct Uniforms {
    float2 resolution;  // drawable size in pixels
    float  time;        // seconds since launch
    float  zoom;        // scroll-controlled, default 1.0
    float2 pan;         // drag-controlled, uv units
    float2 _pad;
};
```

`v2f::uv` arrives in `[0, 1]` across the visible area. For centered math coordinates with square aspect:

```metal
float2 p = (in.uv - 0.5) / u.zoom + u.pan;
p.x *= u.resolution.x / u.resolution.y;
```

To add a new uniform, extend both the C++ `Uniforms` struct and the MSL `Uniforms` struct in `buildShaders` — they must stay layout-compatible.

## Sources

- https://developer.apple.com/metal/sample-code/
- https://developer.apple.com/documentation/Metal/
