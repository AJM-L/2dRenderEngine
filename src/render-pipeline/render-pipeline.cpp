//
//  render-pipeline.cpp
//  2dRenders — a minimal 2D fragment-shader harness for Metal/C++
//
//  Based on "Learn Metal with C++" sample code
//  https://developer.apple.com/metal/sample-code/
//

#include <cassert>
#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define MTK_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>
#include <AppKit/AppKit.hpp>
#include <MetalKit/MetalKit.hpp>

#include <simd/simd.h>

#include <objc/runtime.h>
#include <objc/message.h>

#include "src/render-pipeline/video-writer.h"

// ── Scene selection ──────────────────────────────────────────────────────────
// Swap the active #include to change the rendered scene.
// Each header defines:  static const char* kFragmentShader = R"( ... )";
#include "shaders/common.h"
// #include "shaders/mandelbrot.h"
#include "shaders/julia.h"
// #include "shaders/plasma.h"
// ─────────────────────────────────────────────────────────────────────────────

static constexpr int kMaxFramesInFlight = 3;
static constexpr int kDefaultVideoWidth = 1024;
static constexpr int kDefaultVideoHeight = 1024;
static constexpr int kDefaultVideoFps = 60;
static constexpr float kDefaultVideoDuration = 10.0f;

// NSEvent type constants (from AppKit/NSEvent.h)
static constexpr unsigned long kNSEventTypeLeftMouseDragged = 6;
static constexpr unsigned long kNSEventTypeScrollWheel      = 22;
static constexpr uint64_t      kNSEventMaskLeftMouseDragged = 1ULL << kNSEventTypeLeftMouseDragged;
static constexpr uint64_t      kNSEventMaskScrollWheel      = 1ULL << kNSEventTypeScrollWheel;

// objc_msgSend returns double directly on arm64; x86_64 needs _fpret for FP returns.
#if defined(__x86_64__)
  #define MSG_SEND_DOUBLE ((double (*)(id, SEL))objc_msgSend_fpret)
#else
  #define MSG_SEND_DOUBLE ((double (*)(id, SEL))objc_msgSend)
#endif

struct Uniforms
{
    simd::float2 resolution;  // drawable size in pixels
    float        time;        // seconds since launch
    float        zoom;        // 1.0 default; scroll multiplies
    simd::float2 pan;         // added to uv inside the shader
    simd::float2 _pad;        // keep 16-byte alignment
};

struct Options
{
    bool showHelp = false;
    bool writeVideo = false;
    std::string outputPath = "render.mov";
    int width = kDefaultVideoWidth;
    int height = kDefaultVideoHeight;
    int fps = kDefaultVideoFps;
    float duration = kDefaultVideoDuration;
};

static bool parseOptions(int argc, char* argv[], Options* pOptions);
static void printUsage(const char* executableName);
static int writeVideo(const Options& options);
static std::filesystem::path createVisualizationFolder(const Options& options,
                                                       std::filesystem::path* pMoviePath,
                                                       std::string* pError);
static bool writeShaderInfo(const std::filesystem::path& infoPath,
                            const std::filesystem::path& moviePath,
                            const Options& options,
                            int totalFrames,
                            std::string* pError);

class Renderer
{
public:
    Renderer(MTL::Device* pDevice);
    ~Renderer();

    void buildShaders();
    void buildBuffers();
    void encodeFrame(MTL::CommandBuffer* pCmd,
                     MTL::RenderPassDescriptor* pRpd,
                     float width,
                     float height,
                     float time);
    void draw(MTK::View* pView);
    bool renderFrameToPixels(float width,
                             float height,
                             float time,
                             std::vector<uint8_t>* pPixels);

    // Input hooks — called from the NSEvent monitor block.
    void addScroll(float dy);
    void addDrag(float dx, float dy);
    void trackCursor(float dx, float dy);

private:
    MTL::Device*              _pDevice;
    MTL::CommandQueue*        _pCommandQueue;
    MTL::Library*             _pShaderLibrary;
    MTL::RenderPipelineState* _pPSO;
    MTL::Buffer*              _pUniformBuffer[kMaxFramesInFlight];

    int                                     _frame;
    dispatch_semaphore_t                    _semaphore;
    std::chrono::steady_clock::time_point   _startTime;

    // Input state — driven by NSEvent monitor, consumed in draw().
    float        _zoom;
    simd::float2 _pan;
    simd::float2 _lastResolution;
};

class MyMTKViewDelegate : public MTK::ViewDelegate
{
public:
    MyMTKViewDelegate(MTL::Device* pDevice);
    virtual ~MyMTKViewDelegate() override;
    virtual void drawInMTKView(MTK::View* pView) override;

    Renderer* renderer() { return _pRenderer; }

private:
    Renderer* _pRenderer;
};

class MyAppDelegate : public NS::ApplicationDelegate
{
public:
    ~MyAppDelegate();

    NS::Menu* createMenuBar();

    virtual void applicationWillFinishLaunching(NS::Notification* pNotification) override;
    virtual void applicationDidFinishLaunching(NS::Notification* pNotification) override;
    virtual bool applicationShouldTerminateAfterLastWindowClosed(NS::Application* pSender) override;

private:
    NS::Window*          _pWindow          = nullptr;
    MTK::View*           _pMtkView         = nullptr;
    MTL::Device*         _pDevice          = nullptr;
    MyMTKViewDelegate*   _pViewDelegate    = nullptr;
    id                   _pEventMonitor    = nullptr;
};

int main(int argc, char* argv[])
{
    Options options;
    if (!parseOptions(argc, argv, &options))
        return 1;
    if (options.showHelp)
        return 0;

    if (options.writeVideo)
        return writeVideo(options);

    NS::AutoreleasePool* pAutoreleasePool = NS::AutoreleasePool::alloc()->init();

    MyAppDelegate del;

    NS::Application* pSharedApplication = NS::Application::sharedApplication();
    pSharedApplication->setDelegate(&del);
    pSharedApplication->run();

    pAutoreleasePool->release();

    return 0;
}

static bool parsePositiveInt(const char* value, int* pOut)
{
    char* end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (!value[0] || *end != '\0' || parsed <= 0 || parsed > 32768)
        return false;

    *pOut = static_cast<int>(parsed);
    return true;
}

static bool parsePositiveFloat(const char* value, float* pOut)
{
    char* end = nullptr;
    float parsed = std::strtof(value, &end);
    if (!value[0] || *end != '\0' || parsed <= 0.0f)
        return false;

    *pOut = parsed;
    return true;
}

static bool parseSize(const char* value, int* pWidth, int* pHeight)
{
    const char* x = std::strchr(value, 'x');
    if (!x)
        x = std::strchr(value, 'X');
    if (!x)
        return false;

    std::string width(value, x - value);
    std::string height(x + 1);
    return parsePositiveInt(width.c_str(), pWidth) && parsePositiveInt(height.c_str(), pHeight);
}

static bool parseOptions(int argc, char* argv[], Options* pOptions)
{
    for (int i = 1; i < argc; ++i)
    {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0)
        {
            printUsage(argv[0]);
            pOptions->showHelp = true;
            return true;
        }
        else if (std::strcmp(arg, "--video") == 0)
        {
            pOptions->writeVideo = true;
            if (i + 1 < argc && argv[i + 1][0] != '-')
                pOptions->outputPath = argv[++i];
        }
        else if (std::strcmp(arg, "--output") == 0 || std::strcmp(arg, "-o") == 0)
        {
            if (++i >= argc)
            {
                std::fprintf(stderr, "Missing value for %s\n", arg);
                return false;
            }
            pOptions->outputPath = argv[i];
        }
        else if (std::strcmp(arg, "--width") == 0)
        {
            if (++i >= argc || !parsePositiveInt(argv[i], &pOptions->width))
            {
                std::fprintf(stderr, "Invalid --width value\n");
                return false;
            }
        }
        else if (std::strcmp(arg, "--height") == 0)
        {
            if (++i >= argc || !parsePositiveInt(argv[i], &pOptions->height))
            {
                std::fprintf(stderr, "Invalid --height value\n");
                return false;
            }
        }
        else if (std::strcmp(arg, "--size") == 0)
        {
            if (++i >= argc || !parseSize(argv[i], &pOptions->width, &pOptions->height))
            {
                std::fprintf(stderr, "Invalid --size value; expected WIDTHxHEIGHT\n");
                return false;
            }
        }
        else if (std::strcmp(arg, "--fps") == 0)
        {
            if (++i >= argc || !parsePositiveInt(argv[i], &pOptions->fps))
            {
                std::fprintf(stderr, "Invalid --fps value\n");
                return false;
            }
        }
        else if (std::strcmp(arg, "--duration") == 0 || std::strcmp(arg, "--seconds") == 0)
        {
            if (++i >= argc || !parsePositiveFloat(argv[i], &pOptions->duration))
            {
                std::fprintf(stderr, "Invalid duration value\n");
                return false;
            }
        }
        else
        {
            std::fprintf(stderr, "Unknown option: %s\n", arg);
            printUsage(argv[0]);
            return false;
        }
    }

    if (pOptions->writeVideo && pOptions->outputPath.empty())
    {
        std::fprintf(stderr, "Video output path cannot be empty\n");
        return false;
    }

    return true;
}

static void printUsage(const char* executableName)
{
    std::fprintf(stderr,
        "Usage:\n"
        "  %s\n"
        "  %s --video [output.mov] [--duration seconds] [--fps fps] [--size WIDTHxHEIGHT]\n"
        "\n"
        "Options:\n"
        "  --video [path]       Render a deterministic headless video package instead of opening a window.\n"
        "  -o, --output path    Movie filename for the package. Defaults to render.mov.\n"
        "  --duration seconds   Video duration. Defaults to %.1f.\n"
        "  --seconds seconds    Alias for --duration.\n"
        "  --fps fps            Frames per second. Defaults to %d.\n"
        "  --size WIDTHxHEIGHT  Output size. Defaults to %dx%d.\n"
        "  --width pixels       Output width.\n"
        "  --height pixels      Output height.\n",
        executableName,
        executableName,
        kDefaultVideoDuration,
        kDefaultVideoFps,
        kDefaultVideoWidth,
        kDefaultVideoHeight);
}

static std::string sanitizePathComponent(const std::string& value)
{
    std::string sanitized;
    for (char c : value)
    {
        if ((c >= 'a' && c <= 'z') ||
            (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') ||
            c == '-' ||
            c == '_')
        {
            sanitized.push_back(c);
        }
        else if (c == '.' || c == ' ')
        {
            sanitized.push_back('-');
        }
    }

    if (sanitized.empty())
        sanitized = "render";

    return sanitized;
}

static std::string makeTimestamp()
{
    std::time_t now = std::time(nullptr);
    std::tm localTime = {};
    localtime_r(&now, &localTime);

    std::ostringstream stream;
    stream << std::put_time(&localTime, "%Y%m%d-%H%M%S");
    return stream.str();
}

static std::filesystem::path createVisualizationFolder(const Options& options,
                                                       std::filesystem::path* pMoviePath,
                                                       std::string* pError)
{
    try
    {
        std::filesystem::path requestedMovie(options.outputPath);
        std::filesystem::path movieFilename = requestedMovie.filename();
        if (movieFilename.empty())
            movieFilename = "render.mov";

        std::string stem = sanitizePathComponent(movieFilename.stem().string());
        std::filesystem::path visualizationsRoot("visualizations");
        std::filesystem::create_directories(visualizationsRoot);

        std::filesystem::path folder;
        std::string baseFolderName = stem + "-" + makeTimestamp();
        for (int suffix = 0; suffix < 1000; ++suffix)
        {
            std::string folderName = baseFolderName;
            if (suffix > 0)
                folderName += "-" + std::to_string(suffix);

            folder = visualizationsRoot / folderName;
            if (!std::filesystem::exists(folder))
            {
                std::filesystem::create_directory(folder);
                *pMoviePath = folder / movieFilename;
                return folder;
            }
        }
    }
    catch (const std::filesystem::filesystem_error& error)
    {
        if (pError)
            *pError = error.what();
    }

    if (pError && pError->empty())
        *pError = "Failed to create unique visualization folder";
    return {};
}

static bool writeShaderInfo(const std::filesystem::path& infoPath,
                            const std::filesystem::path& moviePath,
                            const Options& options,
                            int totalFrames,
                            std::string* pError)
{
    std::ofstream out(infoPath);
    if (!out)
    {
        if (pError)
            *pError = "Failed to open shader info file for writing";
        return false;
    }

    out << "Movie: " << moviePath.filename().string() << "\n";
    out << "Size: " << options.width << "x" << options.height << "\n";
    out << "FPS: " << options.fps << "\n";
    out << "Duration: " << options.duration << " seconds\n";
    out << "Frames: " << totalFrames << "\n";
    out << "Time source: frame / fps\n";
    out << "\n";
    out << "Common Shader Source\n";
    out << "====================\n";
    out << kCommonShaderSrc << "\n";
    out << "\n";
    out << "Fragment Shader Source\n";
    out << "======================\n";
    out << kFragmentShader << "\n";

    if (!out)
    {
        if (pError)
            *pError = "Failed while writing shader info file";
        return false;
    }

    return true;
}

#pragma mark - AppDelegate

MyAppDelegate::~MyAppDelegate()
{
    if (_pEventMonitor)
    {
        Class nsEventClass = objc_getClass("NSEvent");
        SEL removeSel = sel_registerName("removeMonitor:");
        ((void (*)(id, SEL, id))objc_msgSend)((id)nsEventClass, removeSel, _pEventMonitor);
    }
    if (_pMtkView)  _pMtkView->release();
    if (_pWindow)   _pWindow->release();
    if (_pDevice)   _pDevice->release();
    delete _pViewDelegate;
}

NS::Menu* MyAppDelegate::createMenuBar()
{
    using NS::StringEncoding::UTF8StringEncoding;

    NS::Menu* pMainMenu = NS::Menu::alloc()->init();
    NS::MenuItem* pAppMenuItem = NS::MenuItem::alloc()->init();
    NS::Menu* pAppMenu = NS::Menu::alloc()->init(NS::String::string("Appname", UTF8StringEncoding));

    NS::String* appName = NS::RunningApplication::currentApplication()->localizedName();
    NS::String* quitItemName = NS::String::string("Quit ", UTF8StringEncoding)->stringByAppendingString(appName);
    SEL quitCb = NS::MenuItem::registerActionCallback("appQuit", [](void*, SEL, const NS::Object* pSender) {
        auto pApp = NS::Application::sharedApplication();
        pApp->terminate(pSender);
    });

    NS::MenuItem* pAppQuitItem = pAppMenu->addItem(quitItemName, quitCb, NS::String::string("q", UTF8StringEncoding));
    pAppQuitItem->setKeyEquivalentModifierMask(NS::EventModifierFlagCommand);
    pAppMenuItem->setSubmenu(pAppMenu);

    NS::MenuItem* pWindowMenuItem = NS::MenuItem::alloc()->init();
    NS::Menu* pWindowMenu = NS::Menu::alloc()->init(NS::String::string("Window", UTF8StringEncoding));

    SEL closeWindowCb = NS::MenuItem::registerActionCallback("windowClose", [](void*, SEL, const NS::Object*) {
        auto pApp = NS::Application::sharedApplication();
        pApp->windows()->object<NS::Window>(0)->close();
    });
    NS::MenuItem* pCloseWindowItem = pWindowMenu->addItem(
        NS::String::string("Close Window", UTF8StringEncoding),
        closeWindowCb,
        NS::String::string("w", UTF8StringEncoding));
    pCloseWindowItem->setKeyEquivalentModifierMask(NS::EventModifierFlagCommand);

    pWindowMenuItem->setSubmenu(pWindowMenu);

    pMainMenu->addItem(pAppMenuItem);
    pMainMenu->addItem(pWindowMenuItem);

    pAppMenuItem->release();
    pWindowMenuItem->release();
    pAppMenu->release();
    pWindowMenu->release();

    return pMainMenu->autorelease();
}

void MyAppDelegate::applicationWillFinishLaunching(NS::Notification* pNotification)
{
    NS::Menu* pMenu = createMenuBar();
    NS::Application* pApp = reinterpret_cast<NS::Application*>(pNotification->object());
    pApp->setMainMenu(pMenu);
    pApp->setActivationPolicy(NS::ActivationPolicy::ActivationPolicyRegular);
}

void MyAppDelegate::applicationDidFinishLaunching(NS::Notification* pNotification)
{
    CGRect frame = (CGRect){ {100.0, 100.0}, {1024.0, 1024.0} };

    _pWindow = NS::Window::alloc()->init(
        frame,
        NS::WindowStyleMaskClosable | NS::WindowStyleMaskTitled | NS::WindowStyleMaskResizable,
        NS::BackingStoreBuffered,
        false);

    _pDevice = MTL::CreateSystemDefaultDevice();

    _pMtkView = MTK::View::alloc()->init(frame, _pDevice);
    _pMtkView->setColorPixelFormat(MTL::PixelFormat::PixelFormatBGRA8Unorm_sRGB);
    _pMtkView->setClearColor(MTL::ClearColor::Make(0.0, 0.0, 0.0, 1.0));

    _pViewDelegate = new MyMTKViewDelegate(_pDevice);
    _pMtkView->setDelegate(_pViewDelegate);

    _pWindow->setContentView(_pMtkView);
    _pWindow->setTitle(NS::String::string("2D Fragment Shader", NS::StringEncoding::UTF8StringEncoding));
    _pWindow->makeKeyAndOrderFront(nullptr);

    // Install a local NSEvent monitor for scroll/drag so the fragment shader
    // can react to pan and zoom input without subclassing the MTK view.
    Renderer* pRenderer = _pViewDelegate->renderer();

    Class nsEventClass = objc_getClass("NSEvent");
    SEL   addMonitorSel = sel_registerName("addLocalMonitorForEventsMatchingMask:handler:");

    id (^handler)(id) = ^id(id event) {
        SEL typeSel = sel_registerName("type");
        unsigned long type = ((unsigned long (*)(id, SEL))objc_msgSend)(event, typeSel);

        if (type == kNSEventTypeScrollWheel)
        {
            double dy = MSG_SEND_DOUBLE(event, sel_registerName("scrollingDeltaY"));
            pRenderer->addScroll((float)dy);
        }
        else if (type == kNSEventTypeLeftMouseDragged)
        {
            double dx = MSG_SEND_DOUBLE(event, sel_registerName("deltaX"));
            double dy = MSG_SEND_DOUBLE(event, sel_registerName("deltaY"));
            pRenderer->addDrag((float)dx, (float)dy);
        }
        return event;
    };

    uint64_t mask = kNSEventMaskScrollWheel | kNSEventMaskLeftMouseDragged;
    _pEventMonitor = ((id (*)(id, SEL, uint64_t, id))objc_msgSend)(
        (id)nsEventClass, addMonitorSel, mask, (id)handler);

    NS::Application* pApp = reinterpret_cast<NS::Application*>(pNotification->object());
    pApp->activateIgnoringOtherApps(true);
}

bool MyAppDelegate::applicationShouldTerminateAfterLastWindowClosed(NS::Application* pSender)
{
    return true;
}

#pragma mark - ViewDelegate

MyMTKViewDelegate::MyMTKViewDelegate(MTL::Device* pDevice)
: MTK::ViewDelegate()
, _pRenderer(new Renderer(pDevice))
{
}

MyMTKViewDelegate::~MyMTKViewDelegate()
{
    delete _pRenderer;
}

void MyMTKViewDelegate::drawInMTKView(MTK::View* pView)
{
    _pRenderer->draw(pView);
}

#pragma mark - Renderer

Renderer::Renderer(MTL::Device* pDevice)
: _pDevice(pDevice->retain())
, _pCommandQueue(nullptr)
, _pShaderLibrary(nullptr)
, _pPSO(nullptr)
, _frame(0)
, _startTime(std::chrono::steady_clock::now())
, _zoom(1.0f)
, _pan{0.0f, 0.0f}
, _lastResolution{1.0f, 1.0f}
{
    for (int i = 0; i < kMaxFramesInFlight; ++i)
        _pUniformBuffer[i] = nullptr;

    _pCommandQueue = _pDevice->newCommandQueue();
    buildShaders();
    buildBuffers();

    _semaphore = dispatch_semaphore_create(kMaxFramesInFlight);
}

Renderer::~Renderer()
{
    if (_pShaderLibrary) _pShaderLibrary->release();
    for (int i = 0; i < kMaxFramesInFlight; ++i)
        if (_pUniformBuffer[i]) _pUniformBuffer[i]->release();
    if (_pPSO)          _pPSO->release();
    if (_pCommandQueue) _pCommandQueue->release();
    if (_pDevice)       _pDevice->release();
}

void Renderer::buildShaders()
{
    using NS::StringEncoding::UTF8StringEncoding;

    std::string shaderSrc = std::string(kCommonShaderSrc) + kFragmentShader;

    NS::Error* pError = nullptr;
    MTL::Library* pLibrary = _pDevice->newLibrary(NS::String::string(shaderSrc.c_str(), UTF8StringEncoding), nullptr, &pError);
    if (!pLibrary)
    {
        __builtin_printf("%s", pError->localizedDescription()->utf8String());
        assert(false);
    }

    MTL::Function* pVertexFn = pLibrary->newFunction(NS::String::string("vertexMain", UTF8StringEncoding));
    MTL::Function* pFragFn   = pLibrary->newFunction(NS::String::string("fragmentMain", UTF8StringEncoding));

    MTL::RenderPipelineDescriptor* pDesc = MTL::RenderPipelineDescriptor::alloc()->init();
    pDesc->setVertexFunction(pVertexFn);
    pDesc->setFragmentFunction(pFragFn);
    pDesc->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormat::PixelFormatBGRA8Unorm_sRGB);

    _pPSO = _pDevice->newRenderPipelineState(pDesc, &pError);
    if (!_pPSO)
    {
        __builtin_printf("%s", pError->localizedDescription()->utf8String());
        assert(false);
    }

    pVertexFn->release();
    pFragFn->release();
    pDesc->release();
    _pShaderLibrary = pLibrary;
}

void Renderer::buildBuffers()
{
    const size_t uniformSize = sizeof(Uniforms);
    for (int i = 0; i < kMaxFramesInFlight; ++i)
        _pUniformBuffer[i] = _pDevice->newBuffer(uniformSize, MTL::ResourceStorageModeManaged);
}

void Renderer::addScroll(float dy)
{
    // Exponential zoom so speed feels linear across scales; clamp to sane range.
    _zoom *= expf(dy * 0.05f);
    if (_zoom < 0.001f)   _zoom = 0.001f;
    if (_zoom > 100000.0f) _zoom = 100000.0f;
}

void Renderer::addDrag(float dx, float dy)
{
    // Convert point deltas into uv-space pan, scaled by zoom so drag feels
    // consistent when zoomed in. Resolution.y normalizes both axes so aspect
    // ratio doesn't distort drag feel.
    float denom = _lastResolution.y * _zoom;
    if (denom > 0.0f)
    {
        _pan.x -= dx / denom;
        _pan.y += dy / denom; // flip y: view is y-down, shader uv is y-up
    }
}

void Renderer::encodeFrame(MTL::CommandBuffer* pCmd,
                           MTL::RenderPassDescriptor* pRpd,
                           float width,
                           float height,
                           float time)
{
    _frame = (_frame + 1) % kMaxFramesInFlight;
    MTL::Buffer* pUniformBuffer = _pUniformBuffer[_frame];

    _lastResolution = { width, height };

    Uniforms* pU = reinterpret_cast<Uniforms*>(pUniformBuffer->contents());
    pU->resolution = _lastResolution;
    pU->time       = time;
    pU->zoom       = _zoom;
    pU->pan        = _pan;
    pU->_pad       = { 0.0f, 0.0f };
    pUniformBuffer->didModifyRange(NS::Range::Make(0, sizeof(Uniforms)));

    MTL::RenderCommandEncoder* pEnc = pCmd->renderCommandEncoder(pRpd);

    pEnc->setRenderPipelineState(_pPSO);
    pEnc->setFragmentBuffer(pUniformBuffer, 0, 0);
    pEnc->drawPrimitives(MTL::PrimitiveType::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);

    pEnc->endEncoding();
}

void Renderer::draw(MTK::View* pView)
{
    NS::AutoreleasePool* pPool = NS::AutoreleasePool::alloc()->init();

    MTL::CommandBuffer* pCmd = _pCommandQueue->commandBuffer();
    dispatch_semaphore_wait(_semaphore, DISPATCH_TIME_FOREVER);
    Renderer* pRenderer = this;
    pCmd->addCompletedHandler(^void(MTL::CommandBuffer*) {
        dispatch_semaphore_signal(pRenderer->_semaphore);
    });

    float width  = static_cast<float>(pView->drawableSize().width);
    float height = static_cast<float>(pView->drawableSize().height);

    auto now = std::chrono::steady_clock::now();
    float elapsed = std::chrono::duration<float>(now - _startTime).count();

    encodeFrame(pCmd, pView->currentRenderPassDescriptor(), width, height, elapsed);

    pCmd->presentDrawable(pView->currentDrawable());
    pCmd->commit();

    pPool->release();
}

bool Renderer::renderFrameToPixels(float width,
                                   float height,
                                   float time,
                                   std::vector<uint8_t>* pPixels)
{
    NS::AutoreleasePool* pPool = NS::AutoreleasePool::alloc()->init();

    const NS::UInteger pixelWidth = static_cast<NS::UInteger>(width);
    const NS::UInteger pixelHeight = static_cast<NS::UInteger>(height);
    const NS::UInteger bytesPerPixel = 4;
    const NS::UInteger bytesPerRow = pixelWidth * bytesPerPixel;

    pPixels->resize(bytesPerRow * pixelHeight);

    MTL::TextureDescriptor* pTextureDesc = MTL::TextureDescriptor::texture2DDescriptor(
        MTL::PixelFormat::PixelFormatBGRA8Unorm_sRGB,
        pixelWidth,
        pixelHeight,
        false);
    pTextureDesc->setStorageMode(MTL::StorageModeShared);
    pTextureDesc->setUsage(MTL::TextureUsageRenderTarget);

    MTL::Texture* pTexture = _pDevice->newTexture(pTextureDesc);
    if (!pTexture)
    {
        pPool->release();
        return false;
    }

    MTL::RenderPassDescriptor* pRpd = MTL::RenderPassDescriptor::renderPassDescriptor();
    MTL::RenderPassColorAttachmentDescriptor* pColor = pRpd->colorAttachments()->object(0);
    pColor->setTexture(pTexture);
    pColor->setLoadAction(MTL::LoadActionClear);
    pColor->setStoreAction(MTL::StoreActionStore);
    pColor->setClearColor(MTL::ClearColor::Make(0.0, 0.0, 0.0, 1.0));

    MTL::CommandBuffer* pCmd = _pCommandQueue->commandBuffer();
    encodeFrame(pCmd, pRpd, width, height, time);
    pCmd->commit();
    pCmd->waitUntilCompleted();

    MTL::Region region = MTL::Region::Make2D(0, 0, pixelWidth, pixelHeight);
    pTexture->getBytes(pPixels->data(), bytesPerRow, region, 0);

    pTexture->release();
    pPool->release();

    return true;
}

static int writeVideo(const Options& options)
{
    std::string error;
    std::filesystem::path moviePath;
    std::filesystem::path visualizationFolder = createVisualizationFolder(options, &moviePath, &error);
    if (visualizationFolder.empty())
    {
        std::fprintf(stderr, "Failed to create visualization folder: %s\n", error.c_str());
        return 1;
    }

    MTL::Device* pDevice = MTL::CreateSystemDefaultDevice();
    if (!pDevice)
    {
        std::fprintf(stderr, "Metal device unavailable\n");
        return 1;
    }

    Renderer renderer(pDevice);
    pDevice->release();

    VideoWriter writer(moviePath.string(), options.width, options.height, options.fps, &error);
    if (!writer.isOpen())
    {
        std::fprintf(stderr, "Failed to create video writer: %s\n", error.c_str());
        return 1;
    }

    const int totalFrames = std::max(1, static_cast<int>(options.duration * static_cast<float>(options.fps) + 0.5f));
    const size_t bytesPerRow = static_cast<size_t>(options.width) * 4;
    std::vector<uint8_t> pixels;

    for (int frame = 0; frame < totalFrames; ++frame)
    {
        float time = static_cast<float>(frame) / static_cast<float>(options.fps);
        if (!renderer.renderFrameToPixels(static_cast<float>(options.width),
                                          static_cast<float>(options.height),
                                          time,
                                          &pixels))
        {
            std::fprintf(stderr, "Failed to render frame %d\n", frame);
            return 1;
        }

        if (!writer.appendFrame(pixels.data(), bytesPerRow, frame, &error))
        {
            std::fprintf(stderr, "Failed to append frame %d: %s\n", frame, error.c_str());
            return 1;
        }

        if ((frame + 1) % options.fps == 0 || frame + 1 == totalFrames)
        {
            std::fprintf(stderr,
                         "\rRendered %d/%d frames",
                         frame + 1,
                         totalFrames);
            std::fflush(stderr);
        }
    }

    if (!writer.finish(&error))
    {
        std::fprintf(stderr, "\nFailed to finish video: %s\n", error.c_str());
        return 1;
    }

    std::filesystem::path infoPath = visualizationFolder / "shader-info.txt";
    if (!writeShaderInfo(infoPath, moviePath, options, totalFrames, &error))
    {
        std::fprintf(stderr, "\nFailed to write shader info: %s\n", error.c_str());
        return 1;
    }

    std::fprintf(stderr, "\nWrote %s\n", moviePath.string().c_str());
    std::fprintf(stderr, "Wrote %s\n", infoPath.string().c_str());
    return 0;
}
