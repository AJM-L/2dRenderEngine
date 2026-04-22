//
//  render-pipeline.cpp
//  2dRenders — a minimal 2D fragment-shader harness for Metal/C++
//
//  Based on "Learn Metal with C++" sample code
//  https://developer.apple.com/metal/sample-code/
//

#include <cassert>
#include <chrono>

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

static constexpr int kMaxFramesInFlight = 3;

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

class Renderer
{
public:
    Renderer(MTL::Device* pDevice);
    ~Renderer();

    void buildShaders();
    void buildBuffers();
    void draw(MTK::View* pView);

    // Input hooks — called from the NSEvent monitor block.
    void addScroll(float dy);
    void addDrag(float dx, float dy);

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
    NS::AutoreleasePool* pAutoreleasePool = NS::AutoreleasePool::alloc()->init();

    MyAppDelegate del;

    NS::Application* pSharedApplication = NS::Application::sharedApplication();
    pSharedApplication->setDelegate(&del);
    pSharedApplication->run();

    pAutoreleasePool->release();

    return 0;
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

    const char* shaderSrc = R"(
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

    // Full-screen triangle generated from vertex_id, no vertex buffer needed.
    vertex v2f vertexMain(uint vid [[vertex_id]])
    {
        float2 pos[3] = { float2(-1.0, -1.0),
                          float2( 3.0, -1.0),
                          float2(-1.0,  3.0) };
        v2f o;
        o.position = float4(pos[vid], 0.0, 1.0);
        o.uv       = pos[vid] * 0.5 + 0.5;
        return o;
    }

    fragment half4 fragmentMain(v2f in [[stage_in]],
                                constant Uniforms& u [[buffer(0)]])
    {
        float2 uv = (in.uv - 0.5) / u.zoom + 0.5 + u.pan;
        int iterations = 0;
        int max_iteration = 1000;
        float x_temp=0;
        float x=0;
        float y=0;
        
        for (int i = 0; i < max_iteration; ++i)
        {
            x_temp=x*x-y*y+uv.x;
            y=2*x*y+uv.y;
            x=x_temp;
            if (x*x+y*y>4.0)
                {
                    break;
                }
            iterations++;
        }

        float3 col = float3(iterations) / float(max_iteration);
        return half4(half3(col), 1.0);
    }
    )";

    NS::Error* pError = nullptr;
    MTL::Library* pLibrary = _pDevice->newLibrary(NS::String::string(shaderSrc, UTF8StringEncoding), nullptr, &pError);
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

void Renderer::draw(MTK::View* pView)
{
    NS::AutoreleasePool* pPool = NS::AutoreleasePool::alloc()->init();

    _frame = (_frame + 1) % kMaxFramesInFlight;
    MTL::Buffer* pUniformBuffer = _pUniformBuffer[_frame];

    MTL::CommandBuffer* pCmd = _pCommandQueue->commandBuffer();
    dispatch_semaphore_wait(_semaphore, DISPATCH_TIME_FOREVER);
    Renderer* pRenderer = this;
    pCmd->addCompletedHandler(^void(MTL::CommandBuffer*) {
        dispatch_semaphore_signal(pRenderer->_semaphore);
    });

    float width  = static_cast<float>(pView->drawableSize().width);
    float height = static_cast<float>(pView->drawableSize().height);
    _lastResolution = { width, height };

    auto now = std::chrono::steady_clock::now();
    float elapsed = std::chrono::duration<float>(now - _startTime).count();

    Uniforms* pU = reinterpret_cast<Uniforms*>(pUniformBuffer->contents());
    pU->resolution = _lastResolution;
    pU->time       = elapsed;
    pU->zoom       = _zoom;
    pU->pan        = _pan;
    pU->_pad       = { 0.0f, 0.0f };
    pUniformBuffer->didModifyRange(NS::Range::Make(0, sizeof(Uniforms)));

    MTL::RenderPassDescriptor* pRpd = pView->currentRenderPassDescriptor();
    MTL::RenderCommandEncoder* pEnc = pCmd->renderCommandEncoder(pRpd);

    pEnc->setRenderPipelineState(_pPSO);
    pEnc->setFragmentBuffer(pUniformBuffer, 0, 0);
    pEnc->drawPrimitives(MTL::PrimitiveType::PrimitiveTypeTriangle, (NS::UInteger)0, (NS::UInteger)3);

    pEnc->endEncoding();
    pCmd->presentDrawable(pView->currentDrawable());
    pCmd->commit();

    pPool->release();
}
