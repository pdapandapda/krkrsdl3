#define SDL_MAIN_USE_CALLBACKS
#define SDL_MAIN_NOIMPL
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_render.h>
#include <SDL3/SDL_hints.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_log.h>
#include <SDL3/SDL_timer.h>

#include <cmath>
#include <cctype>
#include <map>
#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <string>

#if defined(_KRKRSDL3_SWITCH) || defined(__linux__)
#include <unistd.h>
#endif
#ifdef _KRKRSDL3_SWITCH
#include <switch.h>
// 独立呈现线程（定义见文件后部）：SDL_AppInit 里就要启动，故前置声明
static void StartPresentThread();
static void StopPresentThread();
// 自身 NRO 路径（argv[0]），退出时用于回退到 vnrun 前端
static std::string g_switch_self_path;
extern "C" void SwitchReturnToFrontend(const char *self_path);
#endif
#if defined(_KRKRSDL3_SWITCH) || defined(__linux__)
extern "C" void TVPShutdownLive2D();
#endif
#ifdef _KRKRSDL3_EMSCRIPTEN
#include <emscripten.h>
#endif

#include "TVPApplication.h"
#include "TVPWindow.h"
#include "Platform.h"
#include "PlatformFile.h"
#include "PlatformAutoTest.h"
#include "PlatformView.h"
#include "WindowManager.h"
#include "TVPSettings.h"
#include "TVPSystem.h"
#include "TVPCompositor.h"
#include "TVPEvent.h"
#include "TVPDebug.h"
#include "switch_launcher.h"
#include "switch_config.h"

#include "backend/SWRenderBackend.h"
// 运行时分发 GL 入口（替代 glad；同时覆盖 OpenGL / GLES3 / GLES2）
#include "backend/krkr_gl.h"
#ifdef _KRKRSDL3_USE_OPENGL
#include "backend/GLRenderBackend.h"
#endif
#ifdef _KRKRSDL3_USE_VULKAN
#ifndef _KRKRSDL3_SWITCH
#include <SDL3/SDL_vulkan.h>
#endif
#include "backend/VulkanRenderBackend.h"
#endif
#ifdef _KRKRSDL3_SWITCH
#include "switch/switch_vulkan.h"
#endif

#ifndef _DEBUG
#ifdef _KRKRSDL3_WINDOWS
#include <windows.h>
#endif
#endif


extern bool g_vnDiagEnabled;

static SDL_Window* tvp_window;
static SDL_Renderer* tvp_renderer = NULL;
static SDL_GLContext tvp_glContext = NULL;

#if defined(_KRKRSDL3_SWITCH)
// Switch + Vulkan：Vulkan 通过 VK_NN_vi_surface 直接独占 libnx 的默认 NWindow。
// 只要 SDL 建了窗口，EGL 就会在同一个 NWindow 上注册显示缓冲，NVK 的
// wsi_common_switch 里 nwindowSetDimensions() 随后必然失败（swapchain 返回
// VK_ERROR_INITIALIZATION_FAILED = -3）。所以这条路径完全不建 SDL 窗口，
// 尺寸/标题等由下面的 shim 用 TVPSettings 兜住。
static bool tvp_switch_no_window = false;
#endif

// 统一的窗口尺寸查询（Switch+Vulkan 无窗口时用配置值兜底）。
// 注意：这是本文件内部的 shim，公开 API TVPGetWindowSize 在文件末尾，
// 两者分开命名避免重定义。
static void TVPShimWindowSize(int* w, int* h)
{
#ifdef _KRKRSDL3_SWITCH
    if (tvp_switch_no_window)
    {
        *w = TVPSettings.window_width;
        *h = TVPSettings.window_height;
        return;
    }
#endif
    SDL_GetWindowSize(tvp_window, w, h);
}

static void TVPShimWindowSizeInPixels(int* w, int* h)
{
#ifdef _KRKRSDL3_SWITCH
    if (tvp_switch_no_window)
    {
        *w = TVPSettings.window_width;
        *h = TVPSettings.window_height;
        return;
    }
#endif
    SDL_GetWindowSizeInPixels(tvp_window, w, h);
}

// 覆盖层（FPS 数字 / 虚拟光标）是否改由渲染后端绘制。
// Vulkan 路径没有 GL 上下文也没有 SDL 窗口，GL 的 glScissor+glClear 与
// SDL_Renderer 都不可用；opengl 路径虽然能直接调 GL，但 glScissor 作用的
// 是"当前绑定的 FBO"，合成结束时若还停在 layer target 上就会画到离屏缓冲里。
// 两个 GPU 后端都改走后端覆盖层（opengl 见 GLRenderBackend::Overlay*），
// 坐标语义统一、光标也能用同一份 default.cur 位图。
// 使用 GLRenderBackend 的运行时 GL 配置（其余同名判断也走这里）
static bool TVPIsGLRenderer(const std::string& name)
{
    return name == "opengl" || name == "gles3" || name == "gles2";
}

static bool TVPUseBackendOverlay()
{
    krkrsdl3::iTVPRenderBackend* be = krkrsdl3::TVPGetRenderBackend();
    if (be == nullptr)
        return false;
    const std::string name = be->GetName();
    return name == "vulkan" || TVPIsGLRenderer(name);
}

// 按后端名创建窗口（尺寸来自 TVPSettings，-window=WxH 可配置）
static bool TVPCreateWindowForBackend(const std::string& renderer)
{
#if defined(_KRKRSDL3_SWITCH)
    if (renderer == "vulkan")
    {
        // 见 tvp_switch_no_window 注释：Vulkan 独占默认 NWindow，不建 SDL 窗口。
        tvp_switch_no_window = true;
        tvp_window = NULL;
        SDL_Log("[SWITCH-VK] skip SDL window, Vulkan owns default NWindow (%dx%d)",
                TVPSettings.window_width, TVPSettings.window_height);
        return true;
    }
    // 回退路径（software/opengl）还是要真实窗口。
    tvp_switch_no_window = false;
    // devkitPro 的 SDL3 switch 视频驱动在 SWITCH_CreateWindow 里无条件创建
    // EGL window surface，所以必须先加载 EGL 库（不创建 GL 上下文）。
    // 否则 SDL_CreateWindow 会以 "EGL not initialized" 失败——连 software
    // 后端也一样。opengl 路径本来靠 SDL_WINDOW_OPENGL 内部加载，这里统一
    // 提前初始化。
    if (!TVPIsGLRenderer(renderer) && !SDL_GL_LoadLibrary(NULL))
    {
        TVPConsoleLog("Switch: SDL_GL_LoadLibrary (EGL init) failed: %s", SDL_GetError());
        return false;
    }
#endif
    SDL_PropertiesID props = SDL_CreateProperties();
    SDL_SetStringProperty(props, SDL_PROP_WINDOW_CREATE_TITLE_STRING, "TVP Engine");
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_X_NUMBER, SDL_WINDOWPOS_CENTERED);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_Y_NUMBER, SDL_WINDOWPOS_CENTERED);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, TVPSettings.window_width);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, TVPSettings.window_height);
    Uint64 flags = SDL_WINDOW_RESIZABLE;
    // -offscreen：窗口自始至终不显示，只保留渲染目标（测试宿主离屏跑）
    if (krkrsdl3::TVPAutoTestOffscreen())
        flags |= SDL_WINDOW_HIDDEN;
#if defined(_KRKRSDL3_IOS) || defined(_KRKRSDL3_SWITCH)
    flags |= SDL_WINDOW_FULLSCREEN;
    flags &= ~SDL_WINDOW_RESIZABLE;
#endif
    if (TVPIsGLRenderer(renderer))
        flags |= SDL_WINDOW_OPENGL;
    else if (renderer == "vulkan")
    {
#if defined(_KRKRSDL3_SWITCH)
        // Switch: SDL3 的 switch video 驱动既没有 Vulkan loader（无 dlopen），
        // 也没实现 VK_NN_vi_surface。而且这条分支根本走不到——上面已经提前
        // return 了（不建 SDL 窗口）。保留说明以便对照。
#else
        flags |= SDL_WINDOW_VULKAN;
#ifdef _KRKRSDL3_USE_VULKAN
        // 加载 Vulkan loader（无 vulkan 驱动时失败）
        if (!SDL_Vulkan_LoadLibrary(nullptr))
        {
            TVPConsoleLog("Vulkan loader unavailable: %s", SDL_GetError());
            return false;
        }
#endif
#endif
    }
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_FLAGS_NUMBER, flags);
    tvp_window = SDL_CreateWindowWithProperties(props);
    SDL_DestroyProperties(props);
    if (!tvp_window)
    {
        SDL_Log("Failed to create window for renderer %s: %s", renderer.c_str(), SDL_GetError());
        return false;
    }
    return true;
}

// 初始化所选渲染后端（GL 上下文 / Vulkan 设备 / SDL 软渲染）
static bool TVPInitRenderBackend()
{
    if (false) { }
#ifdef _KRKRSDL3_USE_OPENGL
    if (TVPIsGLRenderer(TVPSettings.renderer))
    {
        const std::string r = TVPSettings.renderer;
        tvp_glContext = NULL;
        int profile = krkrsdl3::KRKR_GL_DESKTOP;
        if (r == "opengl")
        {
            // 桌面 OpenGL：优先 3.3 Core；Mali-G610(Panfrost) 最高 3.1，回退 3.1 Core / 3.0
            struct { int major, minor, profileMask; } attempts[] = {
                {3, 3, SDL_GL_CONTEXT_PROFILE_CORE},
                {3, 1, SDL_GL_CONTEXT_PROFILE_CORE},
                {3, 0, 0},
            };
            for (const auto& a : attempts)
            {
                SDL_GL_ResetAttributes();
                SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, a.major);
                SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, a.minor);
                if (a.profileMask)
                    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, a.profileMask);
                tvp_glContext = SDL_GL_CreateContext(tvp_window);
                if (tvp_glContext)
                {
                    SDL_Log("[GL] desktop OpenGL context %d.%d created", a.major, a.minor);
                    break;
                }
                SDL_Log("[GL] OpenGL %d.%d context unavailable: %s", a.major, a.minor,
                        SDL_GetError());
            }
            profile = krkrsdl3::KRKR_GL_DESKTOP;
        }
        else
        {
            profile = (r == "gles3") ? krkrsdl3::KRKR_GL_ES3 : krkrsdl3::KRKR_GL_ES2;
            SDL_GL_ResetAttributes();
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION,
                                profile == krkrsdl3::KRKR_GL_ES3 ? 3 : 2);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
            tvp_glContext = SDL_GL_CreateContext(tvp_window);
            if (!tvp_glContext)
                SDL_Log("[GL] %s context unavailable: %s", r.c_str(), SDL_GetError());
        }
        if (tvp_glContext == NULL)
            return false;
        SDL_GL_MakeCurrent(tvp_window, tvp_glContext);
        if (!krkrsdl3::krkr_gl_load(profile))
        {
            SDL_Log("[GL] failed to load %s entry points", r.c_str());
            SDL_GL_DestroyContext(tvp_glContext);
            tvp_glContext = NULL;
            return false;
        }
        SDL_GL_SetSwapInterval(TVPSettings.vsync);
        // GL 相关信息初始化
        krkrsdl3::TVPSetRenderBackend(new krkrsdl3::GLRenderBackend(r.c_str()));
        krkrsdl3::fetchGLInfo();
    }
#endif
#ifdef _KRKRSDL3_USE_VULKAN
    else if (TVPSettings.renderer == "vulkan")
    {
        VkInstance instance_ = VK_NULL_HANDLE;
        VkSurfaceKHR surface_ = VK_NULL_HANDLE;

#if defined(_KRKRSDL3_SWITCH)
        // Switch 上没有 Vulkan loader，SDL3 也没有 VI surface 后端：
        // 直接对 libnx 默认 NWindow 建 instance + VK_NN_vi_surface。
        if (!krkrsdl3::SwitchCreateVulkanInstance(&instance_))
        {
            TVPConsoleLog("Switch Vulkan instance creation failed");
            return false;
        }
        if (!krkrsdl3::SwitchCreateVulkanSurface(instance_, &surface_))
        {
            TVPConsoleLog("Switch Vulkan VI surface creation failed");
            vkDestroyInstance(instance_, nullptr);
            return false;
        }
#else
        //vulkan需要SDL3提供inst和surface
        uint32_t extensionCount = 0;
        const char* const* extensionNames = SDL_Vulkan_GetInstanceExtensions(&extensionCount);
        if (!extensionNames)
        {
            TVPConsoleLog("Vulkan instance extensions unavailable: %s", SDL_GetError());
            return false;
        }
        std::vector<const char*> extensions(extensionNames, extensionNames + extensionCount);
        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "krkrsdl3";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "krkrsdl3";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;
        createInfo.enabledExtensionCount = (uint32_t)extensions.size();
        createInfo.ppEnabledExtensionNames = extensions.data();
        //inst
        VkResult result = vkCreateInstance(&createInfo, nullptr, &instance_);
        if (result != VK_SUCCESS)
        {
            TVPConsoleLog("Vulkan instance creation failed: %d (driver may be unavailable)",
                          (int)result);
            return false;
        }
        // surface
        if (!SDL_Vulkan_CreateSurface(tvp_window, instance_, nullptr, &surface_))
        {
            TVPConsoleLog("Vulkan surface creation failed: %s", SDL_GetError());
            return false;
        }
#endif
        // 初始化
        krkrsdl3::iTVPRenderBackend* backend =
            krkrsdl3::CreateVulkanRenderBackend(instance_, surface_);
        if (!backend)
        {
            SDL_Log("Failed to initialize Vulkan backend");
            return false;
        }
        // 设置
        krkrsdl3::TVPSetRenderBackend(backend);
    }
#endif
    else
    {
        // SDL 软件渲染器（显式指定 "software"，避免无 GL 窗口落到其它驱动）
        tvp_renderer = SDL_CreateRenderer(tvp_window, "software");
        if (tvp_renderer == NULL)
            tvp_renderer = SDL_CreateRenderer(tvp_window, NULL);
        if (tvp_renderer == NULL)
        {
            SDL_Log("Failed to create SDL renderer: %s", SDL_GetError());
            return false;
        }
        SDL_SetRenderVSync(tvp_renderer, TVPSettings.vsync);
        SDL_Log("SWRender Backend: %s", SDL_GetRendererName(tvp_renderer));
        krkrsdl3::TVPSetRenderBackend(new krkrsdl3::SWRenderBackend());
    }
    return true;
}


#include <cstdio>
#include <cstring>
#include <string>

#ifdef _KRKRSDL3_SWITCH
static void openAllConnectedGamepads() {
    int gpCount = 0;
    SDL_JoystickID* gpIds = SDL_GetGamepads(&gpCount);
    if (gpIds) {
        for (int i = 0; i < gpCount; ++i) {
            SDL_Gamepad* gp = SDL_OpenGamepad(gpIds[i]);
            SDL_Log("[SWITCH_PAD] open gamepad id=%u ok=%d", (unsigned)gpIds[i], gp != nullptr);
        }
        SDL_free(gpIds);
    }
    int jsCount = 0;
    SDL_JoystickID* jsIds = SDL_GetJoysticks(&jsCount);
    if (jsIds) {
        for (int i = 0; i < jsCount; ++i) {
            SDL_Joystick* js = SDL_OpenJoystick(jsIds[i]);
            SDL_Log("[SWITCH_PAD] open joystick id=%u ok=%d", (unsigned)jsIds[i], js != nullptr);
        }
        SDL_free(jsIds);
    }
}
#endif

// FPS 叠加层开关：选择器设置页写入 ini，启动时在这里应用（游戏内 Y 键仍可临时切换）
bool g_showFpsOverlay = true;

// 诊断日志开关（ini: perf=1）：输出 [perf] 每帧耗时分解 + Vulkan 端 [vkprof]
bool g_perfLogEnabled = false;

// 实际游戏帧统计。
// 独立呈现线程只按 60Hz 重复送同一帧，用"overlay 画了多少次"算 FPS 会永远是 60；
// 这里改成由 TVPNotifyGameFrame()（游戏每送显一帧调用一次）累加，
// overlay 每 500ms 取一次差值换算成帧率。
std::atomic<int> g_gameFrameCount{0};
Uint64 g_fpsLastTickMs = 0;
int g_currentFpsTenths = 0; // 单位 0.1fps

void TVPNotifyGameFrame()
{
    g_gameFrameCount.fetch_add(1, std::memory_order_relaxed);
}

// 供呈现线程的诊断日志使用
static float TVPCurrentFpsValue()
{
    return static_cast<float>(g_currentFpsTenths) / 10.0f;
}

#ifdef _KRKRSDL3_SWITCH
// 把 SDL 日志同时写一份到 sdmc:/krkrsdl3.log。
// 从 hbmenu 启动时没有 nxlink 控制台，出问题只能看到"黑一下就退回主界面"，
// 多了这个文件至少能事后取出启动阶段的 [ARGS]/[LAUNCHER] 记录。
//
// 性能注意：SD 卡上每行 fflush 是毫秒级的。插件注册那一段（几千行 RegistItem）
// 和 KAGParser 每条命令一行的 trace，一次启动就能打出上千行——逐行落盘实测把
// 单个逻辑帧拖到 19 秒（[perf] max=18989ms），转场时每帧几条命令也会把帧率压到
// 十几 fps。这里改成 64KB 全缓冲 + 每秒最多落盘一次，崩溃最多丢最后一秒日志。
static FILE* g_switchLogFile = nullptr;
static Uint64 g_switchLogLastFlush = 0;

static void SwitchLogFlush()
{
    if (g_switchLogFile)
        std::fflush(g_switchLogFile);
}

static void SwitchFileLog(void* userdata, int /*category*/, SDL_LogPriority priority,
                          const char* message)
{
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    const char* tag = "INFO";
    switch (priority)
    {
        case SDL_LOG_PRIORITY_VERBOSE:
            tag = "VERB";
            break;
        case SDL_LOG_PRIORITY_DEBUG:
            tag = "DEBUG";
            break;
        case SDL_LOG_PRIORITY_WARN:
            tag = "WARN";
            break;
        case SDL_LOG_PRIORITY_ERROR:
            tag = "ERROR";
            break;
        case SDL_LOG_PRIORITY_CRITICAL:
            tag = "CRIT";
            break;
        default:
            break;
    }

    if (FILE* fp = static_cast<FILE*>(userdata))
    {
        std::fprintf(fp, "[%s] %s\n", tag, message);
        const Uint64 now = SDL_GetTicks();
        if (now - g_switchLogLastFlush >= 1000)
        {
            g_switchLogLastFlush = now;
            std::fflush(fp);
        }
    }
    std::fprintf(stderr, "%s\n", message);
    std::fflush(stderr);
}

static void InitSwitchFileLog()
{
    if (g_switchLogFile)
        return;
    g_switchLogFile = std::fopen("sdmc:/krkrsdl3.log", "w");
    if (g_switchLogFile)
    {
        static char logBuf[64 * 1024];
        std::setvbuf(g_switchLogFile, logBuf, _IOFBF, sizeof(logBuf));
        g_switchLogLastFlush = SDL_GetTicks();
        SDL_SetLogOutputFunction(SwitchFileLog, g_switchLogFile);
    }
}
#endif

static bool Argv0HasDebugTag(int argc, char* argv[])
{
    if (argc <= 0 || !argv || !argv[0]) return false;
    const char *b = argv[0];
    for (const char *p = argv[0]; *p; ++p)
        if (*p == '/' || *p == '\\') b = p + 1;
    for (const char *p = b; *p; ++p) {
        const char *q = p, *d = "debug";
        while (*q && *d) {
            char c = *q;
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            if (c != *d) break;
            ++q; ++d;
        }
        if (!*d) return true;
    }
    return false;
}

/* VN_DEBUG exported by vnrun: 1 = all diagnostics (vnrun-debug), 0 = quiet
   (clean vnrun: only warnings/errors).  Standalone runs keep SDL defaults. */
static void ApplyVnDebugLogLevel()
{
    const char *vnd = std::getenv("VN_DEBUG");
    if (!vnd || !*vnd) return;
    if (std::atoi(vnd) != 0)
        SDL_SetLogPriorities(SDL_LOG_PRIORITY_VERBOSE);
    else
        SDL_SetLogPriorities(SDL_LOG_PRIORITY_WARN);
}

SDL_AppResult SDL_AppInit(void** appstate, int argc, char* argv[])
{
#ifdef _KRKRSDL3_SWITCH
    if (argc > 0 && argv && argv[0] && argv[0][0])
        g_switch_self_path = argv[0];
    /* NRO 文件名带 debug 后缀（krkr-debug.nro）开启全部诊断日志，
       普通 krkr.nro 为干净版（仅警告/错误）。 */
    {
        int dbg = Argv0HasDebugTag(argc, argv) ? 1 : 0;
        const char *ev = std::getenv("VN_DEBUG");
        if (ev && *ev && std::atoi(ev)) dbg = 1;
        setenv("VN_DEBUG", dbg ? "1" : "0", 1);
    }
#endif
    ApplyVnDebugLogLevel();
#ifdef _KRKRSDL3_SWITCH
    /* krkr-perf.nro: 只开 perf 诊断（INFO 级），不输出海量 KAG 脚本 trace
       （VERBOSE 级逐行写 nxlink 会把加载和运行拖慢到失真）。 */
    if (!Argv0HasDebugTag(argc, argv))
    {
        std::string a0 = (argc > 0 && argv && argv[0]) ? argv[0] : "";
        for (char& ch : a0) ch = (char)std::tolower((unsigned char)ch);
        if (a0.find("perf") != std::string::npos)
            SDL_SetLogPriorities(SDL_LOG_PRIORITY_INFO);
    }
#endif
#ifdef _KRKRSDL3_SWITCH
    // 日志文件默认关闭：SD 卡写入很贵（实测逐行落盘能把一个逻辑帧拖到十几秒，
    // 改为缓冲后每帧仍有固定开销），而正常游玩根本不需要它。
    // 只有 ini 里写了 logfile=1 才落盘 —— 排查"从 hbmenu 启动黑一下就退回主界面"
    // 这类没有 nxlink 控制台的问题时再临时打开。
    if (krkrsdl3::LoadSwitchConfig().logfile)
        InitSwitchFileLog();
#endif

    /* 合并仓库修复：TVPAutoTestSetup() 需要读取 TVPParseArguments 才填充的命令行选项
       （-offscreen/-silent/-frames/-dump），上游在解析前调用会让这些开关全部失效。
       改为在 TVPParseArguments 之后调用（见下方）。 */

    SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");
    SDL_SetHint(SDL_HINT_MOUSE_TOUCH_EVENTS, "0");
    SDL_Log("[DEBUG] Step 0: SDL_Init(VIDEO|AUDIO)...");
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO
#ifdef _KRKRSDL3_SWITCH
        | SDL_INIT_GAMEPAD | SDL_INIT_JOYSTICK
#endif
    ))
    {
        SDL_Log("[CRASH] Fail to initialize SDL: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    // exeName gamePath [额外选项...]
    //   - Switch 无参数启动时进内置选择器（配置存 sdmc:/krkrsdl3.ini）
    //   - 其他平台/带参数时直接用命令行给的路径
    std::string fallback_arg0;
    std::string fallback_arg1;
    std::string fallback_arg2; // 选填的 -render=xxx
    std::string fallback_arg3;
    char* fallback_argv[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };
    int eff_argc = argc;
    char** eff_argv = argv;

#ifdef _KRKRSDL3_SWITCH
    // 先读 ini：FPS 开关对带参数启动（nxlink）也生效；
    // 路径与渲染后端在选择器分支里再消费。
    krkrsdl3::SwitchConfig cfg = krkrsdl3::LoadSwitchConfig();
    g_showFpsOverlay = cfg.show_fps;
    g_perfLogEnabled = cfg.perf;
    /* NRO 文件名带 "perf"（krkr-debug-perf.nro）时无需改 ini 也强制开启 perf：
       输出 [perf]/[LOOP]/[PRESENT]/[vkprof] 诊断日志（通常配合 -debug 使用）。 */
    {
        std::string a0 = (argc > 0 && argv && argv[0]) ? argv[0] : "";
        std::string base = a0.substr(a0.find_last_of('/') == std::string::npos ? 0 : a0.find_last_of('/') + 1);
        for (char& ch : base) ch = (char)std::tolower((unsigned char)ch);
        if (base.find("perf") != std::string::npos) {
            g_perfLogEnabled = true;
            g_showFpsOverlay = true;
        }
    }
    // perf=1：打开 Vulkan 后端的阶段耗时日志（它读的是环境变量，Switch 上
    // 没有 shell，只能在这里按 ini 注入）。必须在后端初始化之前设置。
    if (g_perfLogEnabled)
        setenv("KRKR_VK_PROF", "1", 1);
    SDL_Log("[CONFIG] renderer=%s fps=%d perf=%d logfile=%d last_target=%s",
            cfg.renderer.c_str(), (int)g_showFpsOverlay, (int)g_perfLogEnabled, (int)cfg.logfile,
            cfg.last_target.c_str());
#endif
    {
        const char* vnd = std::getenv("VN_DEBUG");
        g_vnDiagEnabled = g_perfLogEnabled || (vnd && *vnd && std::atoi(vnd) != 0);
    }

    // 先把参数原样打出来：不同加载器（hbmenu / Sphaira / kaiHEN）传给 NRO 的
    // argv 并不一样，有的会把 NRO 自身路径当成 argv[1] 塞进来。
    for (int i = 0; i < argc && i < 4; ++i)
        SDL_Log("[ARGS] argv[%d]=%s", i, (argv && argv[i]) ? argv[i] : "(null)");

    // 指回自己的参数（.nro）不算游戏路径，否则会跳过选择器去加载 NRO 本身，
    // 表现就是「直接加载、没有前端」。
    auto is_self_nro = [](const char* path) {
        if (!path)
            return true;
        const size_t len = SDL_strlen(path);
        if (len < 4)
            return false;
        return SDL_strcasecmp(path + len - 4, ".nro") == 0;
    };

    const bool has_target_arg = (argc >= 2 && argv && argv[1] && argv[1][0] != '\0' &&
                                 !is_self_nro(argv[1]));

    // 参数存在但路径不存在（加载器给了个占位串、或 SD 卡上文件被挪走）时，
    // 与其直接报 "Cannot find storage" 就退出，不如退回选择器让人重选。
    bool target_arg_ok = has_target_arg;
    if (has_target_arg)
    {
        SDL_PathInfo info{};
        if (!SDL_GetPathInfo(argv[1], &info))
        {
            SDL_Log("[ARGS] target '%s' not found -> fall back to the launcher", argv[1]);
            target_arg_ok = false;
        }
    }

    if (!target_arg_ok)
    {
        bool resolved = false;
#ifdef _KRKRSDL3_SWITCH
        // 同一个 NRO 内置选择器：路径与渲染后端都存在 ini 里，
        // 原来的 sdmc:/krkrsdl3_target.txt 通道已经废弃，不再读取。
        if (krkrsdl3::RunSwitchGameLauncher(fallback_arg1, cfg))
        {
            resolved = true;
            g_showFpsOverlay = cfg.show_fps;
            SDL_Log("[LAUNCHER] Selected target: %s renderer=%s fps=%d",
                    fallback_arg1.c_str(), cfg.renderer.c_str(), (int)cfg.show_fps);
            // ini 里的渲染后端作为默认值传给游戏（命令行显式 -render 仍然优先）
            if (!cfg.renderer.empty() && cfg.renderer != "auto")
                fallback_arg2 = "-render=" + cfg.renderer;
        }
        else
        {
            SDL_Log("[LAUNCHER] Cancelled by user.");
            return SDL_APP_SUCCESS;
        }
#endif
        if (resolved)
        {
            fallback_arg0 = (argv && argc > 0 && argv[0] && argv[0][0] != '\0')
                                ? argv[0]
                                : "sdmc:/switch/krkrsdl3.nro";
            fallback_argv[0] = fallback_arg0.data();
            fallback_argv[1] = fallback_arg1.data();
            eff_argc = 2;
            if (!fallback_arg2.empty())
            {
                fallback_argv[2] = fallback_arg2.data();
                eff_argc = 3;
            }
            eff_argv = fallback_argv;
        }
        else
        {
            SDL_Log("At least two parameters are required.");
            return SDL_APP_FAILURE;
        }
    }

    try
    {
        SDL_Log("[DEBUG] Step 1: TVPParseArguments...");
        if (!TVPParseArguments(eff_argc, eff_argv))
        {
            SDL_Log("[DEBUG] TVPParseArguments returned false.");
            return SDL_APP_FAILURE;
        }
        SDL_Log("[DEBUG] Step 2: TVPParseArguments OK, renderer=%s", TVPSettings.renderer.c_str());
    }    catch (const eTJSError& e)
    {
        SDL_Log("[CRASH] TVPParseArguments eTJSError: %s", e.GetMessage().AsStdString().c_str());
        return SDL_APP_FAILURE;
    }
    catch (const std::exception& e)
    {
        SDL_Log("[CRASH] TVPParseArguments exception: %s", e.what());
        return SDL_APP_FAILURE;
    }
    catch (...)
    {
        SDL_Log("[CRASH] TVPParseArguments unknown exception!");
        return SDL_APP_FAILURE;
    }

    /* 合并仓库修复：命令行选项解析完成后再初始化 AutoTest 宿主 */
    krkrsdl3::TVPAutoTestSetup();
    if (krkrsdl3::TVPAutoTestSilent())
        SDL_SetHint(SDL_HINT_AUDIO_DRIVER, "dummy");

#if defined(_KRKRSDL3_SWITCH)
    // Vulkan 专用图层必须在 SDL 建窗口（进而加载 EGL、占用默认 NWindow）
    // 之前创建，否则 viOpenDisplay 会被 vi 服务拒绝、nwindowSetDimensions
    // 也会因为 EGL 已注册缓冲而失败（导致 swapchain 返回 -3）。
    if (TVPSettings.renderer == "vulkan")
    {
        // 内置选择器刚在同一个进程里用 SDL/EGL 画过一屏，默认 NWindow 上
        // 还留着它注册的显示缓冲；先显式还回去，否则 nwindowSetDimensions
        // 失败 → NVK swapchain 直接返回 -3。
        krkrsdl3::SwitchReclaimDefaultWindow();
        if (!krkrsdl3::SwitchVulkanPrepareWindow())
        {
            SDL_Log("[SWITCH-VK] prepare failed, falling back to opengl");
            TVPSettings.renderer = "opengl";
        }
    }
#endif

    // 渲染后端按优先级依次尝试：vulkan → gles3 → gles2 → opengl → software。
    // TVPSettings.renderer 是先选中的候选（-render= 指定或自动优先）；失败后按
    // 顺序继续尝试更低的候选，最后由 software 保底。
    {
        const std::vector<std::string> available = krkrsdl3::TVPListRenderBackends();
        auto hasBackend = [&available](const char* name) {
            for (const auto& s : available)
                if (s == name) return true;
            return false;
        };
        static const char* const kOrder[] = {"vulkan", "gles3", "gles2", "opengl", "software"};
        int startIdx = 0;
        for (int i = 0; i < 5; i++)
        {
            if (TVPSettings.renderer == kOrder[i])
            {
                startIdx = i;
                break;
            }
        }
        std::vector<std::string> candidates;
        for (int i = startIdx; i < 5; i++)
        {
            if (hasBackend(kOrder[i]))
                candidates.emplace_back(kOrder[i]);
        }
        if (candidates.empty() || candidates.front() != TVPSettings.renderer)
            candidates.insert(candidates.begin(), TVPSettings.renderer);

        bool inited = false;
        for (const auto& cand : candidates)
        {
            TVPSettings.renderer = cand;
            SDL_Log("[DEBUG] Step 4: TVPCreateWindowForBackend(%s)...", cand.c_str());
            if (TVPCreateWindowForBackend(cand) && TVPInitRenderBackend())
            {
                inited = true;
                break;
            }
            SDL_Log("Render backend '%s' unavailable, trying next", cand.c_str());
            krkrsdl3::TVPShutdownRenderBackend();
            if (tvp_glContext)
            {
                SDL_GL_DestroyContext(tvp_glContext);
                tvp_glContext = NULL;
            }
            if (tvp_renderer)
            {
                SDL_DestroyRenderer(tvp_renderer);
                tvp_renderer = NULL;
            }
            if (tvp_window)
            {
                SDL_DestroyWindow(tvp_window);
                tvp_window = NULL;
            }
            SDL_GL_ResetAttributes();
        }
        if (!inited)
        {
            SDL_Log("No render backend could be initialized");
            return SDL_APP_FAILURE;
        }
        SDL_Log("[render] backend=%s", TVPSettings.renderer.c_str());
    }

    // 初始化时不显示（Switch+Vulkan 无 SDL 窗口，跳过）
    if (tvp_window)
        SDL_HideWindow(tvp_window);

#ifdef _KRKRSDL3_SWITCH
    // Vulkan 已就绪：启动独立呈现线程（~60Hz），让逻辑帧长不再决定光标/呈现节奏。
    //
    // opengl 不做独立呈现线程 —— 试过，结论是这条路在 Switch 的 SDL3/EGL 上不可行：
    //   1. 跨线程 make current 本身可以做到（启动时让出 + 每段临界区退出释放，
    //      已经不再报 EGL_BAD_ACCESS）；
    //   2. 但同一个 EGL context + 同一个 window surface 在两个线程间来回迁移后，
    //      Mesa 的 swapchain 状态会失效：呈现线程能画出 overlay（FPS/光标），
    //      主线程上传的窗口贴图却上不了屏，表现就是"先出现 FPS 和光标，然后黑屏"。
    // 要绕过就得给呈现线程另建一个共享 context（share group）并自己操作原生 EGL，
    // 收益（加载时光标不冻）远小于风险，因此 opengl 保持单线程呈现：
    // 覆盖层（default.cur 光标 / FPS）仍走后端绘制，只是节奏跟随逻辑帧。
    // 自动测试需要确定性帧，保持单线程呈现。
    if (TVPSettings.renderer == "vulkan" && !krkrsdl3::TVPAutoTestActive())
    {
        StartPresentThread();
        SDL_Log("[PRESENT] renderer=%s uses dedicated present thread", TVPSettings.renderer.c_str());
    }
#endif

    SDL_Log("[DEBUG] Init video/renderer done, starting Application...");
    try
    {
        Application = new tTVPApplication;
        SDL_Log("[DEBUG] tTVPApplication constructed, calling StartApplication()...");
        if (!::Application->StartApplication())
        {
            SDL_Log("[DEBUG] StartApplication() returned false.");
            return SDL_APP_FAILURE;
        }
    }
    catch (const eTJSError& e)
    {
        SDL_Log("[CRASH] eTJSError: %s", e.GetMessage().AsStdString().c_str());
        return SDL_APP_FAILURE;
    }
    catch (const std::exception& e)
    {
        SDL_Log("[CRASH] std::exception: %s", e.what());
        return SDL_APP_FAILURE;
    }
    catch (...)
    {
        SDL_Log("[CRASH] Unknown C++ exception in StartApplication!");
        return SDL_APP_FAILURE;
    }

    // -at_harness=PATH：游戏正常启动后接管，跑脚本宿主写的旅程
    krkrsdl3::TVPAutoTestRunHarness();

    // 隐藏命令行（离屏跑要留着 stdout 给测试宿主收日志）
#ifndef _DEBUG
#ifdef _KRKRSDL3_WINDOWS
    //if (!krkrsdl3::TVPAutoTestOffscreen())
    //    ShowWindow(GetConsoleWindow(), SW_HIDE);
#endif
#endif
    if (!krkrsdl3::TVPAutoTestOffscreen() && tvp_window)
        SDL_ShowWindow(tvp_window);
#ifdef _KRKRSDL3_SWITCH
    openAllConnectedGamepads();
#endif

    // 初始帧数
    SDL_AppIterate(NULL);

    return SDL_APP_CONTINUE;
}

// 关闭确认后的“继续下一步”自动点击：
// 游戏在关闭窗口确认框点 YES 后，会进入自己的退场黑屏/等待流程，其中部分等待
// （KAG 的 canskip 等待或异步 close 流程）在 Linux/Switch 上需要再点一下才会推进。
// 引擎只在「onCloseQuery 已被拒绝一次（确认框已弹出）」之后，等待用户再点一次
// 确认按钮，然后自动补发几次轻量点击推进后续步骤。不拦截/不修改 askYesNo 本身，
// 也不影响存档/读档等其它确认框。
static uint32_t g_closeQueryRejectedTick = 0;
static bool g_closeQueryConfirmArmed = false;
static uint64_t g_autoContinueAt = 0;
static int g_autoContinueRemaining = 0;
extern "C" void TVPWindowOnCloseQueryRejected()
{
    g_closeQueryRejectedTick = SDL_GetTicks();
    g_closeQueryConfirmArmed = false;
    g_autoContinueRemaining = 0;
}
static void maybeArmAutoContinueClick()
{
    if (!g_closeQueryRejectedTick || g_closeQueryConfirmArmed || g_autoContinueRemaining > 0)
        return;
    const uint32_t now = SDL_GetTicks();
    if (now <= g_closeQueryRejectedTick + 120)
        return; // 触发关闭确认的那一次点击本身
    g_closeQueryConfirmArmed = true;
    g_autoContinueRemaining = 3;
    g_autoContinueAt = (uint64_t)now + 450;
}

static void TVPAutoContinueClick()
{
    krkrsdl3::KRKR_Trig_MouseMove(2, 2);
    krkrsdl3::KRKR_Trig_MouseDown(mbLeft, 2, 2);
    krkrsdl3::KRKR_Trig_MouseUp(mbLeft, 2, 2, true);
}

#if defined(_KRKRSDL3_ANDROID) || defined(_KRKRSDL3_EMSCRIPTEN) || defined(_KRKRSDL3_IOS) || defined(_KRKRSDL3_SWITCH)
// 触屏事件机制（Android / WASM / iOS 移动端）
//
// 移动端没有鼠标指针，只有一个"手指"，所以这里做一层 触屏 -> 鼠标 的映射：
//   1. 手指按下         -> 先把指针移到按下点（等价于桌面端把鼠标挪过来，hover 立即生效）
//   2. 按住不放并移动   -> 持续发送 MouseMove，触发 onMouseMove / Layer.onMouseMove 等 hover 逻辑
//   3. 按下后原地抬起   -> MouseDown + MouseUp，作为一次点击
//   4. 拖动后抬起       -> 不发送 MouseUp（否则引擎会额外合成一次 Click，拖动看 hover 时误翻页）
//   5. 双指按住并上下移 -> 模拟滚轮（每 SCROLL_STEP_PIXELS 像素一格），不再触发右键
//   6. 按住不动超过 150ms -> 补发左键按下
//   7. 按住不动再移动   -> 先按下左键再拖动，模拟桌面端的"拖拽"（滑块、拖放等）
enum TouchState
{
    STATE_IDLE,
    STATE_SINGLE_FINGER, // 单指状态（处理左键和移动）
    STATE_MULTI_FINGER,  // 多指状态（处理右键）
    STATE_MENU
};
struct Finger
{
    SDL_FingerID id;
    float x, y;           // 归一化坐标
    float startX, startY; // 按下时的位置
    Uint64 downTime;
    Uint64 lastMoveTime; // 上一次发送 MouseMove 的时间（用于节流）
    bool active;
    bool moved;
    bool dragMoved;     // 拖拽过程中是否真的拉出过 TAP_SLOP 的距离（决定松手要不要算点击）
    bool dragCancelled; // 长按判定期内就动了：本次手势判定为 hover，不再可能变成拖拽

    Finger()
        : id(0), x(0), y(0), startX(0), startY(0), downTime(0), lastMoveTime(0), active(false),
          moved(false), dragMoved(false), dragCancelled(false)
    {
    }
};
static TouchState _state;
static std::map<SDL_FingerID, Finger> fingers;
static float rightClickX, rightClickY;
static Uint64 rightClickStartTime;
static const Uint32 RIGHT_CLICK_CONFIRM_DELAY = 150;
// 判定"点击"允许的抖动（像素）：超出即认为用户在拖动看 hover
static const float TAP_SLOP_PIXELS = 12.0f;
// 长按之后，手指移动多少像素才开始真正"按住拖拽"
static const float DRAG_START_PIXELS = 6.0f;
// 长按判定期内（前 LONG_PRESS_MS）手指漂移超过这个距离，就认定本次是 hover 而不是拖拽
static const float DRAG_CANCEL_PIXELS = 4.0f;
// MouseMove 最小发送间隔（毫秒），避免手指高速滑动时把输入队列刷爆
static const Uint64 MOVE_SEND_INTERVAL_MS = 8;
// 双指拖动多少像素算一格滚轮
static const float SCROLL_STEP_PIXELS = 40.0f;
// 按住多少毫秒之后再移动，才算"按住左键拖拽"（否则算 hover 移动）
static const Uint64 LONG_PRESS_MS = 350;
// 按住多少毫秒之后，把触摸直接当成"左键已按下"
static const Uint64 HOLD_TO_PRESS_MS = 150;
// 左键是否处于按下状态（长按拖拽期间为 true）
static bool mouseButtonHeld = false;
// 双指滚轮状态：锚点（两指平均 Y）、累计位移、本次手势是否已经滚动过
static float twoFingerAnchorY = 0.0f;
static float scrollAccumPx = 0.0f;
static bool twoFingerScrolled = false;
void sendMouseEvent(int button, int eventType, float pX, float pY, bool generateClick = true);
void sendMouseMotion(float pX, float pY);
void sendMouseScroll(int dx, int dy, float pX, float pY);
// 按住不动 -> 视为按住左键
void pollHoldToPress()
{
    if (mouseButtonHeld)
        return;
    if (_state != STATE_SINGLE_FINGER || fingers.size() != 1)
        return;

    Finger& f = fingers.begin()->second;
    if (!f.active || f.moved || f.dragCancelled)
        return;
    if (SDL_GetTicks() - f.downTime < HOLD_TO_PRESS_MS)
        return;

    mouseButtonHeld = true;
    // 指针在按下时已经移到 f.startX/startY，方向就是按住的位置。
    // 补一次同位置的 Move：部分地图逻辑是在 onMouseMove 里才算方向的，
    // 这样和"长按后拖动"那条已知可用的路径保持一致。
    sendMouseEvent(SDL_BUTTON_LEFT, SDL_EVENT_MOUSE_BUTTON_DOWN, f.startX, f.startY);
    sendMouseMotion(f.startX, f.startY);
}
// 结束"按住左键"状态（generateClick=false 用于拖拽收尾，避免拖完又触发一次点击）
void releaseHeldButton(bool generateClick)
{
    if (!mouseButtonHeld)
        return;
    mouseButtonHeld = false;
    if (fingers.empty())
        return;
    Finger& f = fingers.begin()->second;
    sendMouseEvent(SDL_BUTTON_LEFT, SDL_EVENT_MOUSE_BUTTON_UP, f.x, f.y, generateClick);
}
void handleFingerMotion(const SDL_TouchFingerEvent& e);
void handleFingerDown(const SDL_TouchFingerEvent& e)
{
    // 上一根手指还按着左键没松开就又按下新手指：先松开左键，避免按键卡住
    releaseHeldButton(false);

    Finger f;
    f.id = e.fingerID;
    f.x = f.startX = e.x;
    f.y = f.startY = e.y;
    f.downTime = SDL_GetTicks();
    f.lastMoveTime = f.downTime;
    f.active = true;
    f.moved = false;
    f.dragMoved = false;
    f.dragCancelled = false;

    fingers[e.fingerID] = f;

    if (fingers.size() == 1)
    {
        // 单击->左键
        _state = STATE_SINGLE_FINGER;
        // 按下即把指针移到这里：安卓没有真正的 hover，
        // 这一步让"按住不放"等价于桌面端"把鼠标停在某处"，hover 立刻可见
        sendMouseMotion(f.x, f.y);
    }
    else if (fingers.size() == 2)
    {
        // 双指轻点->右键；双指按住上下拖动->滚轮
        _state = STATE_MULTI_FINGER;
        // 以两指平均位置作为滚轮锚点，同时把指针挪到两指中间，
        // 这样滚轮和右键都落在手指所在的位置，而不是上一次单指点击的残留位置
        float sumX = 0.0f, sumY = 0.0f;
        for (auto& kv : fingers)
        {
            sumX += kv.second.x;
            sumY += kv.second.y;
        }
        sumX /= (float)fingers.size();
        sumY /= (float)fingers.size();
        twoFingerAnchorY = sumY;
        scrollAccumPx = 0.0f;
        twoFingerScrolled = false;
        sendMouseMotion(sumX, sumY);
    }
    else
    {
        // 三击->菜单
        _state = STATE_MENU;
        int windowWidth, windowHeight;
        TVPShimWindowSize(&windowWidth, &windowHeight);
        int pixelX = static_cast<int>(f.x * windowWidth);
        int pixelY = static_cast<int>(f.y * windowHeight);
        TVPInvokeMenu(pixelX, pixelY);
        fingers.clear();
        _state = STATE_IDLE;
        scrollAccumPx = 0.0f;
        twoFingerScrolled = false;
    }
}
void handleFingerUp(const SDL_TouchFingerEvent& e)
{
    auto it = fingers.find(e.fingerID);
    if (it == fingers.end())
        return;

    Finger& f = it->second;
    f.active = false;

    if (fingers.size() == 1)
    {
        if (_state == STATE_SINGLE_FINGER)
        {
            if (mouseButtonHeld)
            {
                // 长按拖拽收尾：补一次 Move 再发 MouseUp。
                // 拖过 TAP_SLOP 就不再合成 Click，否则"拖完滑块"会顺手变成一次点击/翻页
                f.x = e.x;
                f.y = e.y;
                sendMouseMotion(f.x, f.y);

                int windowWidth, windowHeight;
                TVPShimWindowSize(&windowWidth, &windowHeight);
                float dx = (e.x - f.startX) * windowWidth;
                float dy = (e.y - f.startY) * windowHeight;
                bool isClick = !f.dragMoved &&
                               dx * dx + dy * dy <= TAP_SLOP_PIXELS * TAP_SLOP_PIXELS;

                mouseButtonHeld = false;
                sendMouseEvent(SDL_BUTTON_LEFT, SDL_EVENT_MOUSE_BUTTON_UP, f.x, f.y, isClick);
            }
            else if (!f.moved)
            {
                // 轻点：先把指针落到抬起点，再补一次按下 / 抬起，等价于桌面端的一次点击
                f.x = e.x;
                f.y = e.y;
                sendMouseMotion(f.x, f.y);
                sendMouseEvent(SDL_BUTTON_LEFT, SDL_EVENT_MOUSE_BUTTON_DOWN, f.x, f.y);
                sendMouseEvent(SDL_BUTTON_LEFT, SDL_EVENT_MOUSE_BUTTON_UP, f.x, f.y);
            }
            else
            {
                // 拖动结束：只把指针停在最后的位置。
                // 这里绝不能发 MouseUp —— 引擎的 MouseUp 会顺带合成一次 Click，
                // 拖动只是为了看 hover，误触发就会变成"翻页"。
                f.x = e.x;
                f.y = e.y;
                sendMouseMotion(f.x, f.y);
            }
        }
        else if (_state == STATE_MULTI_FINGER)
        {
            // 滚动过就不再当成右键，否则"双指滑一下"会顺手弹出右键菜单
            if (!f.moved && !twoFingerScrolled)
                sendMouseEvent(SDL_BUTTON_RIGHT, SDL_EVENT_MOUSE_BUTTON_DOWN, f.x, f.y);
            if (!twoFingerScrolled)
                sendMouseEvent(SDL_BUTTON_RIGHT, SDL_EVENT_MOUSE_BUTTON_UP, f.x, f.y);
        }
        _state = STATE_IDLE;
        scrollAccumPx = 0.0f;
        twoFingerScrolled = false;
    }

    fingers.erase(it);
}
// 手势被系统/窗口打断（来电、切后台、系统返回手势等）
// 必须把手指从表里摘掉，否则残留的 finger 会让下一次触摸被当成"双指"
void handleFingerCancel(const SDL_TouchFingerEvent& e)
{
    auto it = fingers.find(e.fingerID);
    if (it == fingers.end())
        return;

    // 拖拽过程中被系统打断：先把左键松开
    releaseHeldButton(false);

    fingers.erase(it);

    if (fingers.empty())
    {
        _state = STATE_IDLE;
        scrollAccumPx = 0.0f;
        twoFingerScrolled = false;
    }
    else if (fingers.size() == 1)
    {
        // 还剩一根手指：继续按单指处理，但标记为已移动，抬起时不要误判成点击
        _state = STATE_SINGLE_FINGER;
        fingers.begin()->second.moved = true;
    }
    else
    {
        _state = STATE_MULTI_FINGER;
    }
}
void handleFingerMotion(const SDL_TouchFingerEvent& e)
{
    auto it = fingers.find(e.fingerID);
    if (it == fingers.end())
        return;

    Finger& f = it->second;

    if (_state == STATE_MULTI_FINGER && fingers.size() == 2)
    {
        // 双指按住并移动 -> 滚轮
        f.x = e.x;
        f.y = e.y;

        int windowWidth, windowHeight;
        TVPShimWindowSize(&windowWidth, &windowHeight);

        float avgX = 0.0f, avgY = 0.0f;
        for (auto& kv : fingers)
        {
            avgX += kv.second.x;
            avgY += kv.second.y;
        }
        avgX /= (float)fingers.size();
        avgY /= (float)fingers.size();

        float deltaPx = (avgY - twoFingerAnchorY) * windowHeight;
        twoFingerAnchorY = avgY;
        scrollAccumPx += deltaPx;

        // 一次 FINGER_MOTION 最多发一格，剩下的留在累加器里，避免快速滑动一次喷出十几格
        if (scrollAccumPx >= SCROLL_STEP_PIXELS)
        {
            // 手指向下 = 内容跟着下来 = 相当于滚轮向上
            sendMouseScroll(0, 1, avgX, avgY);
            scrollAccumPx -= SCROLL_STEP_PIXELS;
            twoFingerScrolled = true;
        }
        else if (scrollAccumPx <= -SCROLL_STEP_PIXELS)
        {
            sendMouseScroll(0, -1, avgX, avgY);
            scrollAccumPx += SCROLL_STEP_PIXELS;
            twoFingerScrolled = true;
        }

        if (scrollAccumPx > SCROLL_STEP_PIXELS)
            scrollAccumPx = SCROLL_STEP_PIXELS;
        else if (scrollAccumPx < -SCROLL_STEP_PIXELS)
            scrollAccumPx = -SCROLL_STEP_PIXELS;
        return;
    }

    if (_state != STATE_SINGLE_FINGER)
    {
        // 多指 / 菜单状态不产生 Move，只记录位置
        f.x = e.x;
        f.y = e.y;
        return;
    }

    int windowWidth, windowHeight;
    TVPShimWindowSize(&windowWidth, &windowHeight);
    float moveDx = (e.x - f.startX) * windowWidth;
    float moveDy = (e.y - f.startY) * windowHeight;
    float moveDist2 = moveDx * moveDx + moveDy * moveDy;
    Uint64 now = SDL_GetTicks();

    // 长按判定期内就移动了 -> 本次手势是 hover，后面再怎么按住也不会变成拖拽
    if (!mouseButtonHeld && !f.moved && !f.dragCancelled && now - f.downTime < LONG_PRESS_MS &&
        moveDist2 > DRAG_CANCEL_PIXELS * DRAG_CANCEL_PIXELS)
        f.dragCancelled = true;

    // 拖拽期间记录是否真的拉开过距离（松手时用它决定要不要合成 Click）
    if (mouseButtonHeld && moveDist2 > TAP_SLOP_PIXELS * TAP_SLOP_PIXELS)
        f.dragMoved = true;

    // 按住不放超过 LONG_PRESS_MS 再移动 -> 该次手势按"按住左键拖拽"处理
    // （滑块、拖放之类需要 onMouseDown 之后才有 onMouseMove 的逻辑）
    if (!mouseButtonHeld && !f.moved && !f.dragCancelled && now - f.downTime >= LONG_PRESS_MS)
    {
        if (moveDist2 < DRAG_START_PIXELS * DRAG_START_PIXELS)
            return; // 还没真的动，继续等
        mouseButtonHeld = true;
        f.dragMoved = moveDist2 > TAP_SLOP_PIXELS * TAP_SLOP_PIXELS;
        // 在按下的位置按下左键，再把指针移到当前位置
        sendMouseEvent(SDL_BUTTON_LEFT, SDL_EVENT_MOUSE_BUTTON_DOWN, f.startX, f.startY);
        f.moved = true;
        f.x = e.x;
        f.y = e.y;
        f.lastMoveTime = now;
        sendMouseMotion(f.x, f.y);
        return;
    }

    if (!f.moved)
    {
        if (moveDist2 < TAP_SLOP_PIXELS * TAP_SLOP_PIXELS)
            return; // 还在点击容差内：不产生 Move，轻轻一点不会让指针乱跳
        f.moved = true;
    }

    f.x = e.x;
    f.y = e.y;

    // 节流：手指快速划动时一帧会产生多个 FINGER_MOTION，全发会挤满输入队列
    if (now - f.lastMoveTime < MOVE_SEND_INTERVAL_MS)
        return;
    f.lastMoveTime = now;

    // 按住不放时的移动 = 鼠标 Move（hover / 拖拽过程中的移动）
    sendMouseMotion(f.x, f.y);
}

void sendMouseEvent(int button, int eventType, float pX, float pY, bool generateClick)
{
    int windowWidth = 0, windowHeight = 0;
    TVPShimWindowSize(&windowWidth, &windowHeight);
    if (windowWidth <= 0) windowWidth = TVPSettings.window_width;
    if (windowHeight <= 0) windowHeight = TVPSettings.window_height;
    int pixelX = static_cast<int>(pX * windowWidth);
    int pixelY = static_cast<int>(pY * windowHeight);
#ifdef _KRKRSDL3_SWITCH
    SDL_Log("[MOUSE] btn=%d type=%d pos=(%d,%d) win=(%dx%d) click=%d",
            button, (int)eventType, pixelX, pixelY, windowWidth, windowHeight, (int)generateClick);
#endif

    tTVPMouseButton tmp = mbX1;
    switch (button)
    {
        case SDL_BUTTON_RIGHT:
            tmp = mbRight;
            break;
        case SDL_BUTTON_MIDDLE:
            tmp = mbMiddle;
            break;
        case SDL_BUTTON_LEFT:
            tmp = mbLeft;
            break;
        default:
            break;
    }

    if (tmp != mbX1)
    {
        if (eventType == SDL_EVENT_MOUSE_BUTTON_DOWN)
        {
            krkrsdl3::KRKR_Trig_MouseDown(tmp, pixelX, pixelY);
        }
        else if (eventType == SDL_EVENT_MOUSE_BUTTON_UP)
        {
            krkrsdl3::KRKR_Trig_MouseUp(tmp, pixelX, pixelY, generateClick);
        }
    }
}
void sendMouseMotion(float pX, float pY)
{
    int windowWidth = 0, windowHeight = 0;
    TVPShimWindowSize(&windowWidth, &windowHeight);
    if (windowWidth <= 0) windowWidth = TVPSettings.window_width;
    if (windowHeight <= 0) windowHeight = TVPSettings.window_height;
    int pixelX = static_cast<int>(pX * windowWidth);
    int pixelY = static_cast<int>(pY * windowHeight);
    krkrsdl3::KRKR_Trig_MouseMove(pixelX,pixelY);
}
// dx / dy 为滚轮格数（与 SDL 的 wheel.x / wheel.y 同义），pX / pY 为光标位置（归一化）
void sendMouseScroll(int dx, int dy, float pX, float pY)
{
    int windowWidth, windowHeight;
    TVPShimWindowSize(&windowWidth, &windowHeight);
    int pixelX = static_cast<int>(pX * windowWidth);
    int pixelY = static_cast<int>(pY * windowHeight);
    krkrsdl3::KRKR_Trig_MouseScroll(dx, dy, pixelX, pixelY);
}
#endif

#if defined(_KRKRSDL3_ANDROID)
// 真实鼠标 / 虚拟鼠标的拖拽状态：左键按下后移动超过 4px，
// 抬起时就只发 MouseUp，不再合成一次 Click（滑块拖完不会顺手翻页）。
static bool g_mouseLeftDragging = false;
static float g_mouseDownX = 0.0f;
static float g_mouseDownY = 0.0f;
#endif


#ifdef _KRKRSDL3_SWITCH
namespace {
constexpr float STICK_DEADZONE = 0.15f;
constexpr float STICK_CURSOR_SPEED = 0.55f;
constexpr Uint64 STICK_SCROLL_INTERVAL_MS = 110;
// 单帧位移上限（屏宽/高的比例）。满偏 60fps 时本来只有 ~0.009，
// 留一倍多冗余；任何一次满偏尖峰读数都走不出这一步。
constexpr float STICK_MAX_STEP = 0.015f;



// 光标可见性：呈现线程写、主线程（手柄按键处理）读，必须是原子量。
// 用普通 bool 时 ARM 上弱内存序 + 循环内缓存，主线程可能一直读到 false，
// 于是"光标明明在屏幕上，按 A 却没发任何鼠标事件"——看起来就是点击被吞了。
std::atomic<bool> g_stickCursorVisible{false};
// 触摸之后光标要"重新解锁"才会出现：手指接管时把光标藏掉，之后只有一次
// 明确的大幅推杆（>50%）才把它放回来。否则拇指搭在摇杆上产生的十几%
// 漂移会把光标反复顶出来，看起来就是"触摸了光标还在"。
std::atomic<bool> g_stickCursorArmed{true};
float g_stickCursorX = 0.5f;
float g_stickCursorY = 0.5f;
float g_leftStickX = 0.0f;
float g_leftStickY = 0.0f;
float g_rightStickY = 0.0f;
// 最近一次采样到的原始值（仅用于诊断日志）
Sint16 g_lastRawLX = 0;
Sint16 g_lastRawLY = 0;
Sint16 g_lastRawRX = 0;
Sint16 g_lastRawRY = 0;
Uint64 g_lastStickTickMs = 0;
Uint64 g_lastScrollTickMs = 0;
// 虚拟左右键是否按下：主线程（手柄事件）写，呈现线程读（按住期间冻结光标）。
std::atomic<bool> g_stickLeftDown{false};
std::atomic<bool> g_stickRightDown{false};
bool g_stickCtrlDown = false;

// ---- 呈现线程 / 光标输入跨线程交接 ----
// 光标位置与 overlay 绘制由呈现线程以 ~60Hz 推进；但 sendMouseMotion /
// sendMouseScroll 最终会进入 TJS 引擎（KRKR_Trig_MouseMove/Scroll），
// 那里不是线程安全的。因此呈现线程只把"最新坐标"写进原子变量，
// 由主线程在每帧 SDL_AppIterate 里取走并派发（只保留最新一份，天然合并，
// 不会在逻辑卡顿时积压成一大串跳跃事件）。
std::thread g_presentThread;
std::atomic<bool> g_presentThreadRun{false};
bool g_presentThreadStarted = false;
// 呈现线程是否拿到了可用的 GL 上下文。opengl 路径下它要在自己的线程里
// make current；若 SDL/EGL 不支持跨线程绑定，这里会变成 false，
// 主线程随即停掉呈现线程、退回单线程渲染（避免"循环在跑但画面全黑"）。
std::atomic<bool> g_presentThreadHealthy{true};

std::atomic<bool> g_stickMousePending{false};
std::atomic<float> g_stickMouseX{0.5f};
std::atomic<float> g_stickMouseY{0.5f};
std::atomic<int> g_stickScrollPending{0};

// SDL 的 Switch 后端会把 8 个 Npad 都枚举成 gamepad/joystick，且同一个物理手柄
// 同时产生 joystick 与 gamepad 两套轴事件。旧实现让所有这些事件都往
// g_leftStickX/Y 里写，值会被"最后到达的那一路"覆盖 → 光标自己滑动。
// 这里固定只轮询第一个已打开的 gamepad，轴状态每帧主动读取，不再依赖事件。
SDL_Gamepad* g_primaryGamepad = nullptr;
SDL_JoystickID g_primaryGamepadId = 0;

// 径向死区：按 (x,y) 合成矢量的幅值判定 15%，而不是逐轴各判 15%。
// 逐轴死区在 45° 斜推时实际死区会放大到约 21%，且小幅度斜推会出现
// "只出一个轴"的顿感；径向死区是手柄的标准做法：幅值低于阈值整体归零，
// 高于阈值时把 (mag-dz)/(1-dz) 重新映射回 0..1，保证离开死区起步平滑、
// 全推仍能跑到满速。
inline void applyDeadzone2D(Sint16 rawX, Sint16 rawY, float& outX, float& outY) {
    float x = static_cast<float>(rawX) / 32767.0f;
    float y = static_cast<float>(rawY) / 32767.0f;
    float mag = sqrtf(x * x + y * y);
    if (mag <= STICK_DEADZONE) {
        outX = 0.0f;
        outY = 0.0f;
        return;
    }
    if (mag > 1.0f) {
        // 斜推时合成幅值可超过 1（两个轴同时满偏），先钳到单位圆再做方向分解
        x /= mag;
        y /= mag;
        mag = 1.0f;
    }
    float scale = ((mag - STICK_DEADZONE) / (1.0f - STICK_DEADZONE)) / mag;
    outX = x * scale;
    outY = y * scale;
}

// 每帧（主线程）主动读取主手柄的轴状态。
// SDL 的 Switch 后端把 8 个 Npad 都枚举成 gamepad，SDL_GetGamepadAxis 对某个
// 句柄可能读不到真实摇杆（实测恒为 0）；改为直接问 libnx 要硬件状态，
// 与 Kirikiroid2-NX2 的做法一致，不存在实例歧义。
void pollStickAxes()
{
    static PadState pad;
    static bool inited = false;
    if (!inited)
    {
        padInitializeDefault(&pad);
        padUpdate(&pad);
        inited = true;
        SDL_Log("[STICK] libnx pad polling (connected=%d)", (int)padIsConnected(&pad));
    }
    padUpdate(&pad);
    if (!padIsConnected(&pad))
    {
        g_leftStickX = g_leftStickY = g_rightStickY = 0.0f;
        return;
    }
    const HidAnalogStickState L = padGetStickPos(&pad, 0);
    const HidAnalogStickState R = padGetStickPos(&pad, 1);
    g_lastRawLX = (Sint16)L.x;
    g_lastRawLY = (Sint16)L.y;
    g_lastRawRX = (Sint16)R.x;
    g_lastRawRY = (Sint16)R.y;
    float lx = 0.0f, ly = 0.0f, rx = 0.0f, ry = 0.0f;
    applyDeadzone2D(g_lastRawLX, g_lastRawLY, lx, ly);
    applyDeadzone2D(g_lastRawRX, g_lastRawRY, rx, ry);
    // libnx 的摇杆 Y 轴正方向是"上"，而光标用的是屏幕坐标（向下为正）。
    // 这里统一取反，让 g_*StickY 与屏幕坐标同向，上下就不会反。
    g_leftStickX = lx;
    g_leftStickY = -ly;
    g_rightStickY = -ry;

    // 方向自检：推杆时每 300ms 打一条，便于在实机上确认"上"就是"上"。
    static Uint64 lastDbgMs = 0;
    static Uint64 lastRestMs = 0;
    Uint64 nowDbg = SDL_GetTicks();
    if ((lx != 0.0f || ly != 0.0f) && (nowDbg - lastDbgMs) >= 300) {
        lastDbgMs = nowDbg;
        SDL_Log("[STICK] rawL=(%d,%d) -> x=%.2f yScreen=%.2f dz=%.0f%%",
                (int)L.x, (int)L.y, lx, -ly, STICK_DEADZONE * 100.0f);
    }
    // 静止时的原始值：摇杆中位偏置（"残值"来源）只能从这里看出来。
    if (lx == 0.0f && ly == 0.0f && (nowDbg - lastRestMs) >= 2000) {
        lastRestMs = nowDbg;
        SDL_Log("[STICK] rest rawL=(%d,%d) mag=%.3f dz=%.0f%%",
                (int)g_lastRawLX, (int)g_lastRawLY,
                sqrtf((float)g_lastRawLX * (float)g_lastRawLX +
                      (float)g_lastRawLY * (float)g_lastRawLY) / 32767.0f,
                STICK_DEADZONE * 100.0f);
    }

    const float mag = sqrtf(g_leftStickX * g_leftStickX + g_leftStickY * g_leftStickY);
    if (g_stickCursorArmed.load(std::memory_order_relaxed)) {
        if (mag > 0.0f)
            g_stickCursorVisible = true;
    } else if (mag > 0.5f) {
        g_stickCursorArmed.store(true, std::memory_order_relaxed);
        g_stickCursorVisible = true;
    }
}

inline void updateStickCursor(Uint64 nowMs) {
    // 采样放在本函数（呈现线程）开头，而不是主线程每帧：
    // 以前 padGetStickPos 挂在主线程的 SDL_AppIterate 里，TJS 读盘/加载一卡
    // 就是 600ms，这期间采样停了、g_leftStickX/Y 还保留着"松开前那一刻"的
    // 旧值，而呈现线程仍按 60Hz 继续积分 —— 光标就会沿着最后那个方向
    // （纯横、纯纵或 45°）一直滑出一大段，看着就像摇杆有残值。
    // 移到呈现线程后，采样与积分同线程同节奏，逻辑线程卡多久都不再影响它。
    pollStickAxes();

    if (g_lastStickTickMs == 0) {
        g_lastStickTickMs = nowMs;
        return;
    }
    float dt = static_cast<float>(nowMs - g_lastStickTickMs) / 1000.0f;
    g_lastStickTickMs = nowMs;
    if (dt <= 0.0f) return;
    if (dt > 0.1f) {
        // 呈现线程被合成器锁卡住（实测最长 1.2s）：这一帧不追进度，
        // 时间基准已经对齐，恢复瞬间不会补一大步。
        return;
    }
    // 30fps 封顶：呈现线程偶发 40~50ms 一帧时，若按真实 dt 积分，
    // 满偏会一步走 0.027（1280 宽下 35px），肉眼看就是"窜一下"。
    if (dt > 0.033f) dt = 0.033f;

    // 按住虚拟左/右键期间冻结光标位移。
    // 拇指从摇杆挪到 A 键的几十毫秒里，摇杆回中过程会产生一串过渡读数，
    // 光标继续往外走 —— 结果 down 和 up 落在不同位置，KAG 的 onClick（用 up
    // 坐标判定）就打不到按钮上，观感就是"点了没反应/点击被吞"。
    // 冻结只影响位移，采样照旧，松手后不会跳变。
    const bool frozen = g_stickLeftDown.load(std::memory_order_relaxed) ||
                        g_stickRightDown.load(std::memory_order_relaxed);

    if (!frozen && g_stickCursorVisible &&
        (g_leftStickX != 0.0f || g_leftStickY != 0.0f)) {
        float stepX = g_leftStickX * STICK_CURSOR_SPEED * dt;
        float stepY = g_leftStickY * STICK_CURSOR_SPEED * dt;
        float stepMag = sqrtf(stepX * stepX + stepY * stepY);
        if (stepMag > STICK_MAX_STEP) {
            // 正常满偏 60fps 远达不到这个量；能到这里说明有一次异常读数
            SDL_Log("[STICK-JUMP] clipped step=%.4f dir=(%.2f,%.2f) dt=%.3f raw=(%d,%d)",
                    stepMag, g_leftStickX, g_leftStickY, dt,
                    (int)g_lastRawLX, (int)g_lastRawLY);
            float k = STICK_MAX_STEP / stepMag;
            stepX *= k;
            stepY *= k;
        }
        float nextX = g_stickCursorX + stepX;
        float nextY = g_stickCursorY + stepY;
        if (nextX < 0.0f) nextX = 0.0f;
        if (nextX > 1.0f) nextX = 1.0f;
        if (nextY < 0.0f) nextY = 0.0f;
        if (nextY > 1.0f) nextY = 1.0f;
        float dx = nextX - g_stickCursorX;
        float dy = nextY - g_stickCursorY;
        if ((dx * dx + dy * dy) >= (0.002f * 0.002f)) {
            g_stickCursorX = nextX;
            g_stickCursorY = nextY;
            if (!g_presentThreadStarted)
            {
                // 单线程路径：本函数就在主线程上，可直接派发
                sendMouseMotion(g_stickCursorX, g_stickCursorY);
            }
            else
            {
                // 呈现线程：只存最新坐标，由主线程每帧取走（见 flushStickCursorInput）
                g_stickMouseX.store(g_stickCursorX, std::memory_order_relaxed);
                g_stickMouseY.store(g_stickCursorY, std::memory_order_relaxed);
                g_stickMousePending.store(true, std::memory_order_release);
            }
        }
    }

    if (g_rightStickY != 0.0f && (nowMs - g_lastScrollTickMs >= STICK_SCROLL_INTERVAL_MS)) {
        int dy = (g_rightStickY < 0.0f) ? 1 : -1;
        if (!g_presentThreadStarted)
            sendMouseScroll(0, dy, g_stickCursorX, g_stickCursorY);
        else
            g_stickScrollPending.store(dy, std::memory_order_relaxed);
        g_lastScrollTickMs = nowMs;
    }

    // 无条件刷新原子坐标：pending 只决定"要不要派发 motion"，坐标本身每帧都要
    // 更新。否则主线程在"光标停下之后再按 A"时，读到的是上一次移动时的位置
    // （光标在屏幕上已经走远了，点击却落在旧点）。
    g_stickMouseX.store(g_stickCursorX, std::memory_order_relaxed);
    g_stickMouseY.store(g_stickCursorY, std::memory_order_relaxed);
}

// 由主线程在每帧调用：把呈现线程攒下的光标输入派发进 TJS（合并为最新一份）。
void flushStickCursorInput()
{
    if (!g_presentThreadStarted)
        return;
    if (g_stickMousePending.exchange(false, std::memory_order_acquire))
        sendMouseMotion(g_stickMouseX.load(std::memory_order_relaxed),
                        g_stickMouseY.load(std::memory_order_relaxed));
    const int dy = g_stickScrollPending.exchange(0, std::memory_order_relaxed);
    if (dy)
        sendMouseScroll(0, dy, g_stickMouseX.load(std::memory_order_relaxed),
                        g_stickMouseY.load(std::memory_order_relaxed));
}

// ---- 虚拟光标位图：与 Kirikiroid2-NX2 用同一份 Res/default.cur 资产 ----
struct TVPCursorBitmap
{
    bool tried = false;
    bool ok = false;
    int w = 0, h = 0, hotX = 0, hotY = 0;
    std::vector<uint8_t> rgba;
    void* tex = nullptr;           // 后端覆盖层贴图
    const void* texOwner = nullptr; // 所属后端；后端重建后重新创建
};
TVPCursorBitmap g_cursorBmp;

inline uint32_t CurRdU32(const uint8_t* p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// 解析 Windows .cur（ICONDIR type=2）。只处理 32bpp 无压缩位图——default.cur 即此形态。
// 语义对齐 NK2 的 TVPLoadCursorCUR：位图自下而上、AND 掩码为 1 表示透明、
// 自带 alpha 全 0 的光标由掩码补成不透明。
bool TVPLoadCursorCur(const uint8_t* d, size_t len, TVPCursorBitmap& out)
{
    if (!d || len < 22)
        return false;
    const uint16_t reserved = (uint16_t)(d[0] | (d[1] << 8));
    const uint16_t type = (uint16_t)(d[2] | (d[3] << 8));
    const uint16_t count = (uint16_t)(d[4] | (d[5] << 8));
    if (reserved != 0 || type != 2 || count == 0)
        return false;
    if (6 + (size_t)count * 16 > len)
        return false;

    int best = 0;
    int bestArea = -1;
    for (int i = 0; i < (int)count; ++i)
    {
        const uint8_t* e = d + 6 + i * 16;
        const int w = e[0] ? e[0] : 256;
        const int h = e[1] ? e[1] : 256;
        if (w * h > bestArea)
        {
            bestArea = w * h;
            best = i;
        }
    }

    const uint8_t* e = d + 6 + best * 16;
    const int hotX = (int)(e[4] | (e[5] << 8));
    const int hotY = (int)(e[6] | (e[7] << 8));
    const uint32_t imgOff = CurRdU32(e + 12);
    if ((size_t)imgOff + 40 > len)
        return false;

    const uint8_t* bmp = d + imgOff;
    const uint32_t hdrSize = CurRdU32(bmp + 0);
    const int32_t bmpW = (int32_t)CurRdU32(bmp + 4);
    const int32_t bmpH = (int32_t)CurRdU32(bmp + 8); // 含 AND 掩码，实际高度为其一半
    const uint16_t bitCount = (uint16_t)(bmp[14] | (bmp[15] << 8));
    const uint32_t compression = CurRdU32(bmp + 16);
    if (hdrSize != 40 || compression != 0 || bitCount != 32)
        return false;

    const int w = (int)bmpW;
    const int h = (int)(bmpH / 2);
    if (w <= 0 || h <= 0)
        return false;

    const size_t xorBytes = (size_t)w * (size_t)h * 4;
    const size_t maskPitch = ((((size_t)w + 7) / 8) + 3) / 4 * 4;
    const size_t maskBytes = maskPitch * (size_t)h;
    if ((size_t)imgOff + 40 + xorBytes + maskBytes > len)
        return false;

    const uint8_t* xorPix = bmp + 40;
    const uint8_t* mask = xorPix + xorBytes;

    out.rgba.assign((size_t)w * (size_t)h * 4, 0);
    for (int y = 0; y < h; ++y)
    {
        const int sy = h - 1 - y; // 位图自下而上
        const uint8_t* src = xorPix + (size_t)sy * (size_t)w * 4;
        const uint8_t* mrow = mask + (size_t)sy * maskPitch;
        uint8_t* dst = out.rgba.data() + (size_t)y * (size_t)w * 4;
        for (int x = 0; x < w; ++x)
        {
            const uint8_t b = src[x * 4 + 0];
            const uint8_t g = src[x * 4 + 1];
            const uint8_t r = src[x * 4 + 2];
            uint8_t a = src[x * 4 + 3];
            const bool masked = ((mrow[x >> 3] >> (7 - (x & 7))) & 1) != 0;
            if (masked)
                a = 0; // AND 掩码为 1 -> 透明
            else if (a == 0)
                a = 255; // 无 alpha 的光标由掩码决定不透明
            dst[x * 4 + 0] = r;
            dst[x * 4 + 1] = g;
            dst[x * 4 + 2] = b;
            dst[x * 4 + 3] = a;
        }
    }

    out.w = w;
    out.h = h;
    out.hotX = hotX;
    out.hotY = hotY;
    out.ok = true;
    return true;
}

bool TVPLoadCursorAsset()
{
    if (g_cursorBmp.tried)
        return g_cursorBmp.ok;
    g_cursorBmp.tried = true;

    tTVPMemoryStream* st = GetResourceStream("default.cur");
    if (!st)
    {
        SDL_Log("[CURSOR] default.cur not found, fallback to cross cursor");
        return false;
    }
    const bool ok = TVPLoadCursorCur((const uint8_t*)st->GetInternalBuffer(),
                                    (size_t)st->GetSize(), g_cursorBmp);
    delete st;
    if (!ok)
    {
        SDL_Log("[CURSOR] default.cur parse failed, fallback to cross cursor");
        return false;
    }
    SDL_Log("[CURSOR] default.cur loaded: %dx%d hotspot=(%d,%d)",
            g_cursorBmp.w, g_cursorBmp.h, g_cursorBmp.hotX, g_cursorBmp.hotY);
    return true;
}

// 用后端覆盖层位图绘制光标（(px,py) 为热点位置）
bool TVPDrawCursorImage(int px, int py)
{
    if (!TVPLoadCursorAsset())
        return false;
    krkrsdl3::iTVPRenderBackend* be = krkrsdl3::TVPGetRenderBackend();
    if (!be)
        return false;

    if (g_cursorBmp.texOwner != be)
    {
        g_cursorBmp.tex = be->OverlayImageCreate(g_cursorBmp.rgba.data(),
                                                 g_cursorBmp.w, g_cursorBmp.h);
        g_cursorBmp.texOwner = be;
        if (!g_cursorBmp.tex)
        {
            SDL_Log("[CURSOR] overlay image create failed, fallback to cross cursor");
            return false;
        }
    }

    be->OverlayImageDraw(g_cursorBmp.tex,
                         (float)(px - g_cursorBmp.hotX), (float)(py - g_cursorBmp.hotY),
                         (float)g_cursorBmp.w, (float)g_cursorBmp.h);
    return true;
}

inline void drawGlCursorRect(int cx, int cy, int w, int h, int winH, float r, float g, float b) {
    if (w <= 0 || h <= 0) return;
    int x0 = cx - w / 2;
    int y0 = cy - h / 2;
    if (TVPUseBackendOverlay()) {
        krkrsdl3::TVPGetRenderBackend()->OverlayRect((float)x0, (float)y0, (float)w, (float)h, r, g, b, 1.0f);
        return;
    }
    int glY = winH - (y0 + h);
    glScissor(x0, glY, w, h);
    glClearColor(r, g, b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
}

inline void hideStickCursorOnTouch() {
    // 触摸优先：藏掉虚拟光标，并等一次明确推杆才允许它回来
    g_stickCursorVisible = false;
    g_stickCursorArmed.store(false, std::memory_order_relaxed);
    g_leftStickX = 0.0f;
    g_leftStickY = 0.0f;
    g_rightStickY = 0.0f;
    if (g_stickLeftDown) {
        g_stickLeftDown = false;
        sendMouseEvent(SDL_BUTTON_LEFT, SDL_EVENT_MOUSE_BUTTON_UP, g_stickCursorX, g_stickCursorY, true);
    }
    if (g_stickRightDown) {
        g_stickRightDown = false;
        sendMouseEvent(SDL_BUTTON_RIGHT, SDL_EVENT_MOUSE_BUTTON_UP, g_stickCursorX, g_stickCursorY, true);
    }
}

inline void renderStickCursor() {
    if (!g_stickCursorVisible) return;
    int winW = 0, winH = 0;
    TVPShimWindowSize(&winW, &winH);
    if (winW <= 0) winW = TVPSettings.window_width;
    if (winH <= 0) winH = TVPSettings.window_height;
    if (winW <= 0 || winH <= 0) return;

    int px = static_cast<int>(g_stickCursorX * static_cast<float>(winW));
    int py = static_cast<int>(g_stickCursorY * static_cast<float>(winH));

    // Vulkan：优先用 default.cur 位图（与 Kirikiroid2-NX2 同一份资产）
    if (TVPUseBackendOverlay()) {
        if (TVPDrawCursorImage(px, py))
            return;
        drawGlCursorRect(px, py, 24, 6, winH, 1.0f, 1.0f, 1.0f);
        drawGlCursorRect(px, py, 6, 24, winH, 1.0f, 1.0f, 1.0f);
        drawGlCursorRect(px, py, 18, 2, winH, 0.05f, 0.05f, 0.05f);
        drawGlCursorRect(px, py, 2, 18, winH, 0.05f, 0.05f, 0.05f);
        return;
    }

    if (tvp_glContext) {
        GLboolean scissorWasEnabled = glIsEnabled(GL_SCISSOR_TEST);
        GLint prevScissor[4] = {0, 0, 0, 0};
        glGetIntegerv(GL_SCISSOR_BOX, prevScissor);
        GLfloat prevClear[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        glGetFloatv(GL_COLOR_CLEAR_VALUE, prevClear);

        glEnable(GL_SCISSOR_TEST);
        drawGlCursorRect(px, py, 24, 6, winH, 1.0f, 1.0f, 1.0f);
        drawGlCursorRect(px, py, 6, 24, winH, 1.0f, 1.0f, 1.0f);
        drawGlCursorRect(px, py, 18, 2, winH, 0.05f, 0.05f, 0.05f);
        drawGlCursorRect(px, py, 2, 18, winH, 0.05f, 0.05f, 0.05f);

        glClearColor(prevClear[0], prevClear[1], prevClear[2], prevClear[3]);
        glScissor(prevScissor[0], prevScissor[1], prevScissor[2], prevScissor[3]);
        if (!scissorWasEnabled) {
            glDisable(GL_SCISSOR_TEST);
        }
        return;
    }

    SDL_Renderer* r = tvp_renderer ? tvp_renderer : SDL_GetRenderer(tvp_window);
    if (r) {
        SDL_SetRenderDrawColor(r, 255, 255, 255, 255);
        SDL_FRect hBar{ static_cast<float>(px) - 10.0f, static_cast<float>(py) - 1.5f, 20.0f, 3.0f };
        SDL_FRect vBar{ static_cast<float>(px) - 1.5f, static_cast<float>(py) - 10.0f, 3.0f, 20.0f };
        SDL_RenderFillRect(r, &hBar);
        SDL_RenderFillRect(r, &vBar);
        SDL_SetRenderDrawColor(r, 20, 20, 20, 255);
        SDL_RenderPoint(r, static_cast<float>(px), static_cast<float>(py));
    }
}
} // namespace
#endif

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event)
{
    switch (event->type)
    {
#ifdef _KRKRSDL3_SWITCH
        case SDL_EVENT_GAMEPAD_ADDED:
        {
            SDL_Gamepad* gp = SDL_OpenGamepad(event->gdevice.which);
            // 只认第一个：Switch 后端会枚举 8 个 Npad，全接收会让轴值互相覆盖
            if (!g_primaryGamepad && gp)
            {
                g_primaryGamepad = gp;
                g_primaryGamepadId = event->gdevice.which;
                SDL_Log("[SWITCH_PAD] primary gamepad = %u (axis polling)", (unsigned)g_primaryGamepadId);
            }
            SDL_Log("[SWITCH_PAD] added which=%u ok=%d", (unsigned)event->gdevice.which, gp != nullptr);
            break;
        }
        case SDL_EVENT_JOYSTICK_AXIS_MOTION:
            // 轴状态统一由 pollStickAxes() 每帧轮询主手柄获得。
            // 这里若也写 g_leftStickX/Y，会与 gamepad 事件、以及其他 Npad 实例
            // 互相覆盖，导致光标自行滑动。
            break;

        case SDL_EVENT_GAMEPAD_AXIS_MOTION:
            // 同上：不在此更新轴值。
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
        case SDL_EVENT_GAMEPAD_BUTTON_UP:
        {
            bool down = (event->type == SDL_EVENT_GAMEPAD_BUTTON_DOWN);
            Uint8 btn = event->gbutton.button;
            SDL_Log("[PAD_BTN] down=%d btn=%u cursorVis=%d", (int)down, (unsigned)btn, (int)g_stickCursorVisible);
            if (btn == SDL_GAMEPAD_BUTTON_NORTH && down) {
                extern bool g_showFpsOverlay;
                g_showFpsOverlay = !g_showFpsOverlay;
            }
            if (btn == SDL_GAMEPAD_BUTTON_WEST) {
                if (down && !g_stickCtrlDown) {
                    g_stickCtrlDown = true;
                    krkrsdl3::KRKR_Trig_KeyDown(SDL_SCANCODE_LCTRL);
                } else if (!down && g_stickCtrlDown) {
                    g_stickCtrlDown = false;
                    krkrsdl3::KRKR_Trig_KeyUp(SDL_SCANCODE_LCTRL);
                }
            }
            // 触摸之后光标是藏着的；此时按 A/B 应当视为"切回手柄/光标操作"：
            // 直接把光标放出来，并让这一次按下就生效。
            // 否则第一次按 A 永远被下面那道 if 拦掉（日志 skipped (cursor hidden)），
            // 用户手感就是"要点两次才有一次响应"。
            if (down && (btn == SDL_GAMEPAD_BUTTON_EAST || btn == SDL_GAMEPAD_BUTTON_SOUTH) &&
                !g_stickCursorVisible.load(std::memory_order_relaxed))
            {
                g_stickCursorArmed.store(true, std::memory_order_relaxed);
                g_stickCursorVisible.store(true, std::memory_order_relaxed);
            }

            if (down)
                maybeArmAutoContinueClick();
            if (g_stickCursorVisible)
            {
                // 点击位置取呈现线程发布的原子坐标（每帧无条件更新），
                // 不直接读正被改写的 g_stickCursorX/Y。
                const float cx = g_stickMouseX.load(std::memory_order_relaxed);
                const float cy = g_stickMouseY.load(std::memory_order_relaxed);

                // 无条件把当前位置补发一次 motion —— 这是"必须点两次才生效"的根因。
                //
                // KAG 的 onClick / 命中测试用的是"上一次 onMouseMove 记下的位置"。
                // 没有独立呈现线程时，updateStickCursor 在主线程每帧跑、每帧都发
                // motion；有了呈现线程后 motion 走 pending 合并，光标一停下就不再发，
                // 而 onMouseMove 是 DISCARDABLE + IMMEDIATE，遇到 evDisabled 会被
                // TVPPostEvent 直接丢弃 —— 光标的最后一次移动可能根本没送到脚本层。
                // 于是第一次点击的命中测试用的是旧位置（打空），
                // 而点击本身又更新了记录位置，所以第二次才成功。
                sendMouseMotion(cx, cy);
                g_stickMousePending.store(false, std::memory_order_relaxed);

                Uint32 evType = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
                if (btn == SDL_GAMEPAD_BUTTON_EAST) {
                    if (down && !g_stickLeftDown) {
                        g_stickLeftDown = true;
                        sendMouseEvent(SDL_BUTTON_LEFT, evType, cx, cy, true);
                    } else if (!down && g_stickLeftDown) {
                        g_stickLeftDown = false;
                        sendMouseEvent(SDL_BUTTON_LEFT, evType, cx, cy, true);
                    }
                } else if (btn == SDL_GAMEPAD_BUTTON_SOUTH) {
                    if (down && !g_stickRightDown) {
                        g_stickRightDown = true;
                        sendMouseEvent(SDL_BUTTON_RIGHT, evType, cx, cy, true);
                    } else if (!down && g_stickRightDown) {
                        g_stickRightDown = false;
                        sendMouseEvent(SDL_BUTTON_RIGHT, evType, cx, cy, true);
                    }
                }
            }
            else if (btn == SDL_GAMEPAD_BUTTON_EAST || btn == SDL_GAMEPAD_BUTTON_SOUTH)
            {
                // 光标隐藏时按 A/B 不发鼠标事件（触摸接管）
            }
            break;
        }
#endif
        // 退出（OS 要求关闭窗口 / 应用退出）
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        case SDL_EVENT_QUIT:
        {
            TVPWindow* tmpwind = TVPGetActiveWindow();
            if (tmpwind)
            {
                // 交给引擎的关闭流程：正常游戏会走 onCloseQuery（可弹确认框），
                // 脚本允许后由 DoClose/Invalidate 销毁窗口并触发应用终止。
                // 个别老游戏在关闭时的对象析构里会抛出脚本异常；不能让异常
                // 穿过 SDL 回调把进程 abort，否则窗口和进程都会残留/报错，
                // 这里捕获后直接按正常终止流程退出，由 SDL_AppQuit 销毁窗口。
                try
                {
                    tmpwind->Close();
                }
                catch (const eTJSScriptError& e)
                {
                    SDL_Log("[CLOSE] script error while closing window: %s",
                            e.GetMessage().AsStdString().c_str());
                    TVPTerminateAsync(0);
                }
                catch (const eTJS& e)
                {
                    SDL_Log("[CLOSE] TJS error while closing window: %s", e.GetMessage().AsStdString().c_str());
                    TVPTerminateAsync(0);
                }
                catch (...)
                {
                    SDL_Log("[CLOSE] unknown error while closing window");
                    TVPTerminateAsync(0);
                }
            }
            else if (!TVPTerminated)
            {
                TVPTerminateAsync(0);
            }
            break;
        }
        // 切后台 / 失焦：清空触摸状态，避免残留手指把下一次触摸当成双指
        case SDL_EVENT_WINDOW_FOCUS_LOST:
        {
#if defined(_KRKRSDL3_ANDROID) || defined(_KRKRSDL3_EMSCRIPTEN) || defined(_KRKRSDL3_IOS) || defined(_KRKRSDL3_SWITCH)
            releaseHeldButton(false);
            fingers.clear();
            _state = STATE_IDLE;
            scrollAccumPx = 0.0f;
            twoFingerScrolled = false;
#endif
            break;
        }
        // 键盘事件
        case SDL_EVENT_KEY_DOWN:
        {
            if (event->key.scancode == SDL_SCANCODE_F1)
            {
                int x = 0, y = 0;
                if (tvp_window)
                    SDL_GetWindowPosition(tvp_window, &x, &y);
                TVPInvokeMenu(x, y);
                break;
            }

            krkrsdl3::KRKR_Trig_KeyDown(event->key.scancode);
            break;
        }
        case SDL_EVENT_KEY_UP:
        {
            krkrsdl3::KRKR_Trig_KeyUp(event->key.scancode);
            break;
        }
        // 文字输入
        case SDL_EVENT_TEXT_INPUT:
        {
            std::string data(event->text.text);
            krkrsdl3::KRKR_Trig_TextInput(data);
            break;
        }
#if defined(_KRKRSDL3_WINDOWS) || (defined(_KRKRSDL3_LINUX) && !defined(_KRKRSDL3_SWITCH)) || defined(_KRKRSDL3_EMSCRIPTEN) || defined(_KRKRSDL3_MACOS) || defined(_KRKRSDL3_ANDROID)
        // 鼠标事件
        // Android 上启用这一支是为了接住 NimbusVN 虚拟输入层注入的真实鼠标事件；
        // SDL 由触摸合成的鼠标事件（which == SDL_TOUCH_MOUSEID）必须过滤掉，
        // 否则一次点按会同时走 FINGER 和 MOUSE 两条路，变成两下。
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        {
            if (event->button.which == SDL_TOUCH_MOUSEID)
                break;
            maybeArmAutoContinueClick();
#if defined(_KRKRSDL3_ANDROID)
            if (event->button.button == SDL_BUTTON_LEFT)
            {
                g_mouseLeftDragging = false;
                g_mouseDownX = event->button.x;
                g_mouseDownY = event->button.y;
            }
#endif
            tTVPMouseButton tmp = mbX1;
            switch (event->button.button)
            {
                case SDL_BUTTON_RIGHT:
                    tmp = mbRight;
                    break;
                case SDL_BUTTON_MIDDLE:
                    tmp = mbMiddle;
                    break;
                case SDL_BUTTON_LEFT:
                    tmp = mbLeft;
                    break;
                default:
                    break;
            }

            if (tmp != mbX1)
            {
                krkrsdl3::KRKR_Trig_MouseDown(tmp, event->button.x, event->button.y);
            }
            break;
        }
        case SDL_EVENT_MOUSE_BUTTON_UP:
        {
            if (event->button.which == SDL_TOUCH_MOUSEID)
                break;
            bool generateClick = true;
#if defined(_KRKRSDL3_ANDROID)
            if (event->button.button == SDL_BUTTON_LEFT)
            {
                generateClick = !g_mouseLeftDragging;
                g_mouseLeftDragging = false;
            }
#endif
            tTVPMouseButton tmp = mbX1;
            switch (event->button.button)
            {
                case SDL_BUTTON_RIGHT:
                    tmp = mbRight;
                    break;
                case SDL_BUTTON_MIDDLE:
                    tmp = mbMiddle;
                    break;
                case SDL_BUTTON_LEFT:
                    tmp = mbLeft;
                    break;
                default:
                    break;
            }

            if (tmp != mbX1)
            {
                krkrsdl3::KRKR_Trig_MouseUp(tmp, event->button.x, event->button.y,
                                            generateClick);
            }
            break;
        }
        case SDL_EVENT_MOUSE_MOTION:
        {
            if (event->motion.which == SDL_TOUCH_MOUSEID)
                break;
#if defined(_KRKRSDL3_ANDROID)
            if ((event->motion.state & SDL_BUTTON_LMASK) != 0)
            {
                const float dx = event->motion.x - g_mouseDownX;
                const float dy = event->motion.y - g_mouseDownY;
                if (dx * dx + dy * dy > 16.0f)
                    g_mouseLeftDragging = true;
            }
#endif
            krkrsdl3::KRKR_Trig_MouseMove(event->motion.x, event->motion.y);
            break;
        }
        case SDL_EVENT_MOUSE_WHEEL:
        {
            if (event->wheel.which == SDL_TOUCH_MOUSEID)
                break;
            krkrsdl3::KRKR_Trig_MouseScroll(event->wheel.x, event->wheel.y, event->wheel.x,
                                                event->wheel.y);
            break;
        }
#endif
#if defined(_KRKRSDL3_ANDROID) || defined(_KRKRSDL3_EMSCRIPTEN) || defined(_KRKRSDL3_IOS)
        // 触屏事件
        case SDL_EVENT_FINGER_DOWN:
#ifdef _KRKRSDL3_SWITCH
            hideStickCursorOnTouch();
#endif

            handleFingerDown(event->tfinger);
            break;
        case SDL_EVENT_FINGER_UP:
            handleFingerUp(event->tfinger);
            break;
        case SDL_EVENT_FINGER_MOTION:
            handleFingerMotion(event->tfinger);
            break;
        case SDL_EVENT_FINGER_CANCELED:
            handleFingerCancel(event->tfinger);
            break;
#endif
        default:
            break;
    }
    return SDL_APP_CONTINUE;
}

#ifdef _KRKRSDL3_SWITCH
extern "C" void SwitchPumpNativeTouch(void (*cb)(uint64_t id, float x, float y, int type));
static void OnSwitchNativeTouch(uint64_t id, float x, float y, int type)
{
    hideStickCursorOnTouch();
    SDL_TouchFingerEvent fe = {};
    fe.fingerID = (SDL_FingerID)id;
    fe.x = x;
    fe.y = y;
    if (type == 1)
        handleFingerDown(fe);
    else if (type == 2)
        handleFingerMotion(fe);
    else if (type == 3)
        handleFingerUp(fe);
}
//---------------------------------------------------------------------------
// 独立呈现线程（Vulkan 路径）
//
// 主循环原本是"逻辑驱动"的：Application->Run() 每帧要推进多少 KAG 指令由
// 脚本决定（快进时单帧上百 ms），而 TVPRenderOnce 内部的 vkWaitForFences +
// vkAcquireNextImageKHR 还要等 vsync。两者串在同一个循环里，于是"逻辑越慢 →
// 呈现越慢 → 光标一跳一跳"。
//
// 拆开之后：逻辑线程只做合成与上传（不再被 GPU/vsync 等待拖住），呈现线程
// 固定 ~60Hz 把最近一帧重新贴上去并推进光标。代价是所有后端调用必须串行化，
// 这部分由合成器全局递归锁（tTVPCompositorLock）覆盖；光标输入则由
// flushStickCursorInput() 交回主线程派发（TJS 非线程安全）。
// 线程状态变量定义在上方的匿名 namespace 里。
static void PresentThreadMain()
{
    // opengl 路径：本线程必须先拿到 GL 上下文。拿不到就直接退出并置不可用，
    // 主线程下一帧会停掉呈现线程、退回单线程渲染。
    if (krkrsdl3::TVPGetRenderBackend() &&
        TVPIsGLRenderer(std::string(krkrsdl3::TVPGetRenderBackend()->GetName())) &&
        !TVPEnsureGLContextCurrent())
    {
        SDL_Log("[PRESENT] GL context unavailable on present thread, falling back");
        g_presentThreadHealthy.store(false, std::memory_order_relaxed);
        return;
    }

    uint64_t nextTick = SDL_GetTicks();
    uint64_t accMs = 0, maxMs = 0;
    double accPrep = 0, accLocked = 0;
    int frames = 0;
    while (g_presentThreadRun.load(std::memory_order_relaxed))
    {
        const uint64_t t0 = SDL_GetTicks();
        // 光标按真实时间推进：即使逻辑线程卡住，光标也照常移动
        updateStickCursor(SDL_GetTicks());

        int w = 1280, h = 720;
        TVPShimWindowSize(&w, &h);
        const double pf = 1000.0 / (double)SDL_GetPerformanceFrequency();
        const uint64_t tA = SDL_GetPerformanceCounter();
        // 先在锁外等上一帧 GPU 完成（可能是一个 vsync 的等待），再进合成器
        // 临界区录制/提交本帧：否则锁被占 ~15ms/16ms，逻辑线程只能跑 20fps。
        krkrsdl3::TVPPreparePresent();
        const uint64_t tB = SDL_GetPerformanceCounter();
        krkrsdl3::TVPRenderOnce(w, h);
        const uint64_t tC = SDL_GetPerformanceCounter();
        accPrep += (double)(tB - tA) * pf;
        accLocked += (double)(tC - tB) * pf;

        // 呈现线程自身的帧耗时：包含等合成器锁（主线程读写盘/加载时会长时间持锁）
        const uint64_t costMs = SDL_GetTicks() - t0;
        accMs += costMs;
        if (costMs > maxMs)
            maxMs = costMs;
        if (++frames >= 300)
        {
            SDL_Log("[PRESENT] frame avg=%llums max=%llums over %d  cursor=(%.3f,%.3f)  gamefps=%.1f  prep=%.1fms locked=%.1fms",
                    (unsigned long long)(accMs / 300), (unsigned long long)maxMs, frames,
                    (double)g_stickCursorX, (double)g_stickCursorY, (double)TVPCurrentFpsValue(),
                    accPrep / 300.0, accLocked / 300.0);
            accMs = maxMs = 0;
            accPrep = accLocked = 0;
            frames = 0;
        }

        // ~60Hz 节拍；TVPRenderOnce 内部等 vsync 时耗时会超过 16ms，此时不追帧
        const uint64_t now = SDL_GetTicks();
        nextTick += 16;
        if (nextTick <= now)
            nextTick = now;
        else
            SDL_Delay((Uint32)(nextTick - now));
    }

    // 退出前让出手里的 GL 上下文，主线程才能立刻接管（见 StopPresentThread）
    TVPReleaseGLContext();
}

static void StartPresentThread()
{
    if (g_presentThreadStarted)
        return;
    g_presentThreadStarted = true;
    // 关键的交接顺序：先把主线程手里的 GL 上下文放掉，呈现线程才能
    // eglMakeCurrent 成功。EGL 规定同一 context 同一时刻只能绑一个线程，
    // 之前就是因为这里没释放，呈现线程拿到的是 EGL_BAD_ACCESS。
    TVPReleaseGLContext();
    g_presentThreadRun.store(true, std::memory_order_relaxed);
    g_presentThread = std::thread(PresentThreadMain);
    SDL_Log("[PRESENT] dedicated present thread started (~60Hz)");
}

static void StopPresentThread()
{
    if (!g_presentThreadStarted)
        return;
    g_presentThreadRun.store(false, std::memory_order_relaxed);
    if (g_presentThread.joinable())
        g_presentThread.join();
    g_presentThreadStarted = false;
    SDL_Log("[PRESENT] dedicated present thread stopped");
}
#endif

SDL_AppResult SDL_AppIterate(void* appstate)
{
    // 按住不动超过阈值 -> 补发左键按下
#if defined(_KRKRSDL3_ANDROID) || defined(_KRKRSDL3_EMSCRIPTEN) || defined(_KRKRSDL3_IOS)
    pollHoldToPress();
#endif
#ifdef _KRKRSDL3_SWITCH
    SwitchPumpNativeTouch(OnSwitchNativeTouch);
    // 轴状态由 updateStickCursor() 在呈现线程里每帧采样并积分（见该函数注释），
    // 这里不再重复采样，避免两处 padUpdate 互相覆盖、也避免逻辑卡顿期间
    // 采样停摆导致光标按旧值继续滑行。
    // 呈现线程只更新光标坐标，实际派发给 TJS 的鼠标事件在这里（主线程）发出
    flushStickCursorInput();
    // 呈现线程拿不到 GL 上下文时会自己退出：这里把它收回来，恢复主线程渲染，
    // 否则 g_presentThreadStarted 仍为 true，主线程会一直跳过 TVPRenderOnce。
    if (g_presentThreadStarted && !g_presentThreadHealthy.load(std::memory_order_relaxed))
    {
        StopPresentThread();
        SDL_Log("[PRESENT] back to main-thread rendering");
    }
    // 帧耗时剖析：分开统计"逻辑/合成"(Run) 与"呈现"(RenderOnce+光标)，
    // 用来判断快进卡顿到底在 CPU 合成还是在呈现。每 60 帧输出一行 [LOOP]。
    static uint64_t profRunTicks = 0, profRenderTicks = 0;
    static uint64_t profRunMax = 0, profRenderMax = 0;
    static int profFrames = 0;
    const uint64_t profT0 = SDL_GetPerformanceCounter();
#endif
    if (g_autoContinueRemaining > 0 && g_closeQueryRejectedTick != 0)
    {
        const uint64_t now = SDL_GetTicks();
        if (now >= g_autoContinueAt)
        {
            --g_autoContinueRemaining;
            g_autoContinueAt = now + 320;
            // corner click to advance shutdown wait
            TVPAutoContinueClick();
            if (g_autoContinueRemaining == 0)
            {
                g_closeQueryRejectedTick = 0;
                g_closeQueryConfirmArmed = false;
            }
        }
    }
    if (!::Application->Run())
        return SDL_APP_SUCCESS;
#ifdef _KRKRSDL3_SWITCH
    const uint64_t profT1 = SDL_GetPerformanceCounter();
    // [perf] 逻辑帧分解（ini 里 perf=1 时生效，每 120 个逻辑帧一行）：
    //   update = LayerManager 把各层合成到 DrawBuffer（CPU 混合，TVPGL）
    //   show   = DrawBuffer 上传成合成器贴图 + 送显（Vulkan 后端里含 GPU 等待）
    //   other  = 脚本执行、事件派发、资源加载、图片解码
    // 三个数一分开就能判断卡顿到底在脚本、在 CPU 合成、还是在上传/同步。
    // 每帧都要取走（否则关闭诊断时引擎侧的累计值会一直涨）；只有 perf=1 才打印。
    double perfUpd = 0, perfShow = 0;
    TVPGetDrawDeviceFrameCosts(&perfUpd, &perfShow);
    if (g_perfLogEnabled)
    {
        static double perfLogic = 0, perfLogicMax = 0, perfUpdate = 0, perfShowSum = 0;
        static int perfFrames = 0;
        static Uint64 perfWindowStart = 0;
        if (perfWindowStart == 0)
            perfWindowStart = SDL_GetTicks();
        const double pf = 1000.0 / (double)SDL_GetPerformanceFrequency();
        const double logic = (double)(profT1 - profT0) * pf;
        perfLogic += logic;
        perfUpdate += perfUpd;
        perfShowSum += perfShow;
        if (logic > perfLogicMax)
            perfLogicMax = logic;
        if (++perfFrames >= 120)
        {
            const double n = (double)perfFrames;
            const double other = perfLogic - perfUpdate - perfShowSum;
            double lkWaits = 0, lkMax = 0;
            int lkCount = 0;
            krkrsdl3::TVPGetCompositorLockStats(&lkWaits, &lkCount, &lkMax);
            int gpuFrames = 0, cpuFrames = 0, failLine = 0;
            int fType = -1, fOpa = -1, fImg = -1, fChild = -1, fPremul = -1;
            krkrsdl3::TVPGetDrawPathCounts(&gpuFrames, &cpuFrames);
            krkrsdl3::TVPGetGpuLayerFailInfo(&failLine, &fType, &fOpa, &fImg, &fChild, &fPremul);
            const double pmMs = TVPProfProcessMs / n;
            const double swtMs = TVPProfWatchMs / n;
            const double evMs = TVPProfEventMs / n;
            const double contMs = TVPProfContinuousMs / n;
            const double winMs = TVPProfWindowUpdateMs / n;
            TVPProfProcessMs = TVPProfWatchMs = 0;
            TVPProfEventMs = TVPProfContinuousMs = TVPProfWindowUpdateMs = 0;
            const Uint64 nowMs = SDL_GetTicks();
            SDL_Log("[perf] logic=%.1fms(max %.1f) update=%.1f show=%.1f other=%.1f "
                    "[pm=%.2f swt=%.2f ev=%.2f cont=%.2f win=%.2f] "
                    "wall=%llums lockwait=%.1fms x%d max=%.1fms gpu=%d cpu=%d fail=%d"
                    "(t=%d opa=%d img=%d ch=%d pm=%d) "
                    "(other %.0f%% = script/load)",
                    perfLogic / n, perfLogicMax, perfUpdate / n, perfShowSum / n, other / n,
                    pmMs, swtMs, evMs, contMs, winMs,
                    (unsigned long long)(nowMs - perfWindowStart), lkWaits, lkCount, lkMax,
                    gpuFrames, cpuFrames, failLine, fType, fOpa, fImg, fChild, fPremul,
                    perfLogic > 0 ? 100.0 * other / perfLogic : 0.0);
            perfLogic = perfLogicMax = perfUpdate = perfShowSum = 0;
            perfFrames = 0;
            perfWindowStart = nowMs;
        }
    }
    // 独立呈现线程已启动：本函数只推进逻辑，呈现与光标交给该线程，
    // 逻辑帧长不再被 vkWaitForFences / vkAcquireNextImageKHR 的 vsync 等待拉长。
    if (g_presentThreadStarted)
    {
        const uint64_t logicTicks = profT1 - profT0;
        profRunTicks += logicTicks;
        if (logicTicks > profRunMax)
            profRunMax = logicTicks;
        // 呈现移到独立线程后，主循环失去了原本由 present vsync 提供的限速：
        // 空闲帧会以万次/秒空转，既烧 CPU 又和呈现线程抢核心（实测 13k 帧/秒）。
        // 逻辑本身不需要超过 ~1kHz，这里补回节流。
        if (logicTicks * 1000ull < (uint64_t)SDL_GetPerformanceFrequency())
            SDL_Delay(1);
        if (++profFrames >= 600)
        {
            const double f = 1000.0 / (double)SDL_GetPerformanceFrequency();
            SDL_Log("[LOOP] logic avg=%.1fms(max %.1f) over %d frames  present=dedicated-thread",
                    (double)profRunTicks / 600.0 * f, (double)profRunMax * f, profFrames);
            profRunTicks = profRunMax = 0;
            profFrames = 0;
        }
        if (krkrsdl3::TVPAutoTestActive())
        {
            krkrsdl3::TVPAutoTestNoteFrame();
            const tjs_uint64 budget = krkrsdl3::TVPAutoTestFrameBudget();
            if (budget && krkrsdl3::TVPAutoTestFrameCount() >= budget)
                return SDL_APP_SUCCESS;
        }
        return SDL_APP_CONTINUE;
    }
#endif
    // 写入缓冲区
    int RW = 1280, RH = 720;
    TVPShimWindowSize(&RW, &RH);
    // 合成器完成渲染（清屏/绘制/呈现全部由当前渲染后端负责）
    krkrsdl3::TVPRenderOnce(RW, RH);
#ifdef _KRKRSDL3_SWITCH
    updateStickCursor(SDL_GetTicks());
    {
        const uint64_t profT2 = SDL_GetPerformanceCounter();
        const uint64_t runTicks = profT1 - profT0;
        const uint64_t renderTicks = profT2 - profT1;
        profRunTicks += runTicks;
        profRenderTicks += renderTicks;
        if (runTicks > profRunMax)
            profRunMax = runTicks;
        if (renderTicks > profRenderMax)
            profRenderMax = renderTicks;
        if (++profFrames >= 60)
        {
            const double f = 1000.0 / (double)SDL_GetPerformanceFrequency();
            SDL_Log("[LOOP] avg: run=%.1fms(max %.1f)  render=%.1fms(max %.1f)",
                    (double)profRunTicks / 60.0 * f, (double)profRunMax * f,
                    (double)profRenderTicks / 60.0 * f, (double)profRenderMax * f);
            profRunTicks = profRenderTicks = profRunMax = profRenderMax = 0;
            profFrames = 0;
        }
    }
#endif
    // 自动测试分支
    if (krkrsdl3::TVPAutoTestActive())
    {
        krkrsdl3::TVPAutoTestNoteFrame();
        const tjs_uint64 budget = krkrsdl3::TVPAutoTestFrameBudget();
        if (budget && krkrsdl3::TVPAutoTestFrameCount() >= budget)
            return SDL_APP_SUCCESS;
    }
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_Fail()
{
    SDL_LogError(SDL_LOG_CATEGORY_CUSTOM, "Error %s", SDL_GetError());
    return SDL_APP_FAILURE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result)
{
    SDL_Log("[EXIT] AppQuit begin result=%d", (int)result);
#ifdef _KRKRSDL3_SWITCH
    // 必须先停呈现线程：它每 60Hz 调 TVPRenderOnce，后端随后就要销毁
    StopPresentThread();
    SDL_Log("[EXIT] present thread stopped");
#endif
    // -dump=PATH：退出前把最后一帧落盘
    const char* dumpPath = krkrsdl3::TVPAutoTestDumpPath();
    if (dumpPath && *dumpPath && !krkrsdl3::TVPAutoTestSaveFrame(dumpPath))
        SDL_Log("Dump frame '%s' failed: %s", dumpPath, krkrsdl3::TVPAutoTestLastError());

    // 启动早期失败时 Application 可能尚未创建
    if (Application)
    {
        ::Application->OnExit();
        delete Application;
        Application = NULL;
    }
    SDL_Log("[EXIT] application destroyed");
#if defined(_KRKRSDL3_SWITCH) || defined(__linux__)
    // 脚本引擎销毁后 Live2D 模型/纹理已释放：停掉后台读回线程 / 释放 Vulkan
    // 管线缓存与命令池 / 销毁插件 EGL 上下文，避免退出阶段静态析构时还在
    // 无上下文的线程里调用 GL / egl 或使用已销毁的 Vulkan 设备。
    TVPShutdownLive2D();
    SDL_Log("[EXIT] live2d shutdown done");
#endif
    // 后端先于上下文销毁（GL 后端析构需要上下文仍有效）
    krkrsdl3::TVPShutdownRenderBackend();
    SDL_Log("[EXIT] render backend shutdown done");
    if (tvp_glContext)
        SDL_GL_DestroyContext(tvp_glContext);
    if (tvp_renderer)
    {
        SDL_DestroyRenderer(tvp_renderer);
        tvp_renderer = NULL;
    }
    SDL_DestroyWindow(tvp_window);
#if defined(_KRKRSDL3_USE_VULKAN) && !defined(_KRKRSDL3_SWITCH)
    if (TVPSettings.renderer == "vulkan")
        SDL_Vulkan_UnloadLibrary();
#endif
    SDL_Log("KRKRSDL3 quit successfully!");
#ifdef _KRKRSDL3_SWITCH
    SwitchLogFlush();
#endif
    SDL_Log("[EXIT] window destroyed, calling SDL_Quit");
    SDL_Quit();
    TVPClearAllArguments();
#ifdef _KRKRSDL3_SWITCH
    // 全部 SDL/GPU/音频销毁完成后，把 loader 的下一个 NRO 指回 vnrun。
    SwitchReturnToFrontend(g_switch_self_path.c_str());
    SDL_Log("[EXIT] return-to-frontend requested");
#endif
#if defined(_KRKRSDL3_SWITCH) || defined(__linux__)
    // 显式清理已全部完成；用 _exit 跳过 atexit / C++ 全局析构（含大量插件静态对象，
    // 退出阶段析构顺序难控且曾在此崩溃/卡死）。Switch 进入 __libnx_exit -> __appExit，
    // Linux 直接结束进程，避免静态析构拖住退出。
    fprintf(stderr, "[EXIT] AppQuit done, calling _exit(0)\n");
    // 不能 fflush(nullptr)：全 stream 刷新会在其他线程仍持 stdio 锁时死锁；
    // 分别刷新 stdout/stderr 即可（tee 管道下 spdlog 走的 stdout）。
    fflush(stdout);
    fflush(stderr);
    _exit(0);
#endif
}

void TVPSetWindowTitle(const char* title)
{
    if (!tvp_window)
        return;
    const char* override_title = SDL_getenv("KRKR_WINDOW_TITLE");
    SDL_SetWindowTitle(tvp_window, (override_title && *override_title) ? override_title : title);
}

std::string TVPGetWindowTitle()
{
    if (!tvp_window)
        return std::string();
    return SDL_GetWindowTitle(tvp_window);
}

void TVPSetWindowFullscreen(bool isFullscreen)
{
    SDL_SetWindowFullscreen(tvp_window, isFullscreen);
}

void TVPGetWindowSize(int* w, int* h)
{
    TVPShimWindowSize(w, h);
}

void TVPGetWindowSizeInPixels(int* w, int* h)
{
    TVPShimWindowSizeInPixels(w, h);
}

void TVPSetWindowSize(int w, int h)
{
    SDL_SetWindowSize(tvp_window, w, h);
}

int TVPDrawSceneOnce(int interval)
{
    static tjs_uint64 lastTick = TVPGetRoughTickCount();
    tjs_uint64 curTick = TVPGetRoughTickCount();
    int remain = interval - (curTick - lastTick);
    if (remain <= 0)
    {
        SDL_AppIterate(NULL);
        SDL_Event event;
        while (SDL_PollEvent(&event))
        {
            SDL_AppEvent(NULL, &event);
        }
        lastTick = curTick;
        return 0;
    }
    else
    {
#ifdef _KRKRSDL3_SWITCH
        SwitchPumpNativeTouch(OnSwitchNativeTouch);
#endif
        return remain;
    }
}

void TVPShowIME(int x, int y, int w, int h)
{
    SDL_StartTextInput(tvp_window);
}

void TVPHideIME()
{
    SDL_StopTextInput(tvp_window);
}

int TVPConvertKeyCodeToVKCode(int keyCode)
{
#define CASE(x) \
    case SDL_SCANCODE_##x: \
        return VK_##x

    SDL_Scancode tmp = (SDL_Scancode)keyCode;
    switch (tmp)
    {
        CASE(0);
        CASE(1);
        CASE(2);
        CASE(3);
        CASE(4);
        CASE(5);
        CASE(6);
        CASE(7);
        CASE(8);
        CASE(9);
        CASE(A);
        CASE(B);
        CASE(C);
        CASE(D);
        CASE(E);
        CASE(F);
        CASE(G);
        CASE(H);
        CASE(I);
        CASE(J);
        CASE(K);
        CASE(L);
        CASE(M);
        CASE(N);
        CASE(O);
        CASE(P);
        CASE(Q);
        CASE(R);
        CASE(S);
        CASE(T);
        CASE(U);
        CASE(V);
        CASE(W);
        CASE(X);
        CASE(Y);
        CASE(Z);
        CASE(F1);
        CASE(F2);
        CASE(F3);
        CASE(F4);
        CASE(F5);
        CASE(F6);
        CASE(F7);
        CASE(F8);
        CASE(F9);
        CASE(F10);
        CASE(F11);
        CASE(F12);
        CASE(PAUSE);
        CASE(ESCAPE);
        CASE(CANCEL);
        CASE(INSERT);
        CASE(HOME);
        CASE(DELETE);
        CASE(END);
        CASE(SPACE);
        case SDL_SCANCODE_PRINTSCREEN:
            return VK_PRINT;
            CASE(TAB);
            CASE(RETURN);
        case SDL_SCANCODE_SCROLLLOCK:
            return VK_SCROLL;
        case SDL_SCANCODE_SYSREQ:
            return VK_SNAPSHOT;
        case SDL_SCANCODE_BACKSPACE:
            return VK_BACK;
        case SDL_SCANCODE_CAPSLOCK:
            return VK_CAPITAL;
        case SDL_SCANCODE_LSHIFT:
            return VK_SHIFT; // LR the same
        case SDL_SCANCODE_RSHIFT:
            return VK_SHIFT;
        case SDL_SCANCODE_LCTRL:
            return VK_CONTROL; // LR the same
        case SDL_SCANCODE_RCTRL:
            return VK_CONTROL;
        case SDL_SCANCODE_LALT:
            return VK_MENU;
        case SDL_SCANCODE_RALT:
            return VK_MENU;
        case SDL_SCANCODE_MENU:
            return VK_APPS;
        case SDL_SCANCODE_PAGEUP:
            return VK_PRIOR;
        case SDL_SCANCODE_PAGEDOWN:
            return VK_NEXT;
        case SDL_SCANCODE_LEFT:
            return VK_LEFT;
        case SDL_SCANCODE_RIGHT:
            return VK_RIGHT;
        case SDL_SCANCODE_UP:
            return VK_UP;
        case SDL_SCANCODE_DOWN:
            return VK_DOWN;
        case SDL_SCANCODE_NUMLOCKCLEAR:
            return VK_NUMLOCK;
        case SDL_SCANCODE_KP_PLUS:
            return VK_ADD;
        case SDL_SCANCODE_KP_MINUS:
            return VK_SUBTRACT;
        case SDL_SCANCODE_KP_MULTIPLY:
            return VK_MULTIPLY;
        case SDL_SCANCODE_KP_DIVIDE:
            return VK_DIVIDE;
        case SDL_SCANCODE_KP_ENTER:
            return VK_RETURN;
        case SDL_SCANCODE_COMMA:
            return VK_OEM_COMMA;
        case SDL_SCANCODE_MINUS:
            return VK_OEM_MINUS;
        case SDL_SCANCODE_PERIOD:
            return VK_OEM_PERIOD;
        case SDL_SCANCODE_EQUALS:
            return VK_OEM_PLUS;
        case SDL_SCANCODE_SLASH:
            return VK_OEM_2;
        case SDL_SCANCODE_SEMICOLON:
            return VK_OEM_1;
        case SDL_SCANCODE_BACKSLASH:
            return VK_OEM_5;
        case SDL_SCANCODE_LEFTBRACKET:
            return VK_OEM_4;
        case SDL_SCANCODE_RIGHTBRACKET:
            return VK_OEM_6;
        case SDL_SCANCODE_MEDIA_PLAY:
            return VK_PLAY;
        default:
            return 0;
    }
}

std::vector<std::string> TVPListAllRenderBackend()
{
    ttstr log(TJS_N("Available Render:"));
    std::vector<std::string> backends;
    int count = SDL_GetNumRenderDrivers();
    for (int i = 0; i < count; i++)
    {
        const char* name = SDL_GetRenderDriver(i);
        if (name)
        {
            backends.push_back(name);
            log += " " + ttstr((const char*)name);
        }
    }
    TVPAddImportantLog(log);

    return backends;
}

void TVPCreateTextureBackend(TVPSprite& sp)
{
    sp.texture = SDL_CreateTexture(tvp_renderer, SDL_PIXELFORMAT_ABGR8888,
                                             SDL_TEXTUREACCESS_STREAMING, sp.width, sp.height);
    SDL_BlendMode customBlendMode =
        SDL_ComposeCustomBlendMode(SDL_BLENDFACTOR_ONE,                 // 源因子
                                   SDL_BLENDFACTOR_ZERO,                // 目标因子
                                   SDL_BLENDOPERATION_ADD,              // 混合操作
                                   SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, // 源因子（Alpha）
                                   SDL_BLENDFACTOR_SRC_ALPHA,           // 目标因子（Alpha）
                                   SDL_BLENDOPERATION_ADD               // 混合操作（Alpha）
        );
    SDL_SetTextureBlendMode((SDL_Texture*)sp.texture, customBlendMode);
}

void TVPUpdateTextureBackend(TVPSprite* sp, uint8_t* buff, int width, int height, int pitch)
{
    SDL_UpdateTexture((SDL_Texture*)sp->texture, nullptr, buff, pitch);
}

void TVPDestroyTextureBackend(TVPSprite* sp)
{
    SDL_DestroyTexture((SDL_Texture*)sp->texture);
}

void TVPRenderTextureBackend(TVPSprite* sp, int posX, int posY, int width, int height)
{
    SDL_FRect rectBuff;
    rectBuff.x = posX;
    rectBuff.y = posY;
    rectBuff.w = width;
    rectBuff.h = height;
    SDL_RenderTexture(tvp_renderer, (SDL_Texture*)sp->texture, NULL, &rectBuff);
}

//---------------------------------------------------------------------------
// 渲染后端平台钩子（由 core/render/backend 的 SW/GL 后端调用）
//---------------------------------------------------------------------------
bool TVPSoftwareRenderBackendAvailable()
{
    return true;
}

void TVPRenderClearBackend()
{
    SDL_SetRenderDrawColor(tvp_renderer, 0, 0, 0, 0);
    SDL_RenderClear(tvp_renderer);
}

void TVPRenderPresentBackend()
{
    SDL_RenderPresent(tvp_renderer);
}

namespace {

inline void drawFpsRect(int x, int y, int w, int h, int winH, float r, float g, float b, float a) {
    if (w <= 0 || h <= 0) return;
    if (TVPUseBackendOverlay()) {
        krkrsdl3::TVPGetRenderBackend()->OverlayRect((float)x, (float)y, (float)w, (float)h, r, g, b, a);
        return;
    }
    int glY = winH - (y + h);
    glScissor(x, glY, w, h);
    glClearColor(r, g, b, a);
    glClear(GL_COLOR_BUFFER_BIT);
}

inline void drawFpsDigit(int digit, int x, int y, int w, int h, int t, int winH) {
    static const uint8_t kSegMask[10] = {
        0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F
    };
    if (digit < 0 || digit > 9) return;
    uint8_t mask = kSegMask[digit];
    int halfH = h / 2;
    float r = 0.15f, g = 1.0f, b = 0.25f, a = 1.0f;

    if (mask & (1 << 0)) drawFpsRect(x, y, w, t, winH, r, g, b, a);
    if (mask & (1 << 1)) drawFpsRect(x + w - t, y, t, halfH + t / 2, winH, r, g, b, a);
    if (mask & (1 << 2)) drawFpsRect(x + w - t, y + halfH, t, h - halfH, winH, r, g, b, a);
    if (mask & (1 << 3)) drawFpsRect(x, y + h - t, w, t, winH, r, g, b, a);
    if (mask & (1 << 4)) drawFpsRect(x, y + halfH, t, h - halfH, winH, r, g, b, a);
    if (mask & (1 << 5)) drawFpsRect(x, y, t, halfH + t / 2, winH, r, g, b, a);
    if (mask & (1 << 6)) drawFpsRect(x, y + halfH - t / 2, w, t, winH, r, g, b, a);
}

inline void updateAndRenderFpsOverlay() {
    Uint64 now = SDL_GetTicks();
    if (g_fpsLastTickMs == 0) g_fpsLastTickMs = now;
    Uint64 elapsed = now - g_fpsLastTickMs;
    if (elapsed >= 500) {
        // 这 500ms 里游戏实际送显了多少帧（不是呈现线程转了多少圈）
        const int frames = g_gameFrameCount.exchange(0, std::memory_order_relaxed);
        g_currentFpsTenths = static_cast<int>((frames * 10000ULL + elapsed / 2) / elapsed);
        if (g_currentFpsTenths > 9999) g_currentFpsTenths = 9999;
        g_fpsLastTickMs = now;
    }

    if (!g_showFpsOverlay) return;
    // Vulkan 路径没有 SDL 窗口，但有后端覆盖层可画
    if (!tvp_window && !TVPUseBackendOverlay()) return;
    int winW = 1280, winH = 720;
    TVPShimWindowSize(&winW, &winH);
    if (winW <= 0 || winH <= 0) return;

    int digits[4];
    int count = 0;
    int val = g_currentFpsTenths;
    if (val >= 1000) {
        digits[count++] = (val / 1000) % 10;
        digits[count++] = (val / 100) % 10;
        digits[count++] = (val / 10) % 10;
        digits[count++] = val % 10;
    } else if (val >= 100) {
        digits[count++] = (val / 100) % 10;
        digits[count++] = (val / 10) % 10;
        digits[count++] = val % 10;
    } else {
        digits[count++] = (val / 10) % 10;
        digits[count++] = val % 10;
    }

    const int padX = 16, padY = 16, digitW = 14, digitH = 24, thick = 3, gap = 6, dotW = 4, bgPad = 6;
    int totalW = count * digitW + (count - 1) * gap + dotW + gap;

    // GL 路径需要暂存/恢复 scissor + clearColor 状态；Vulkan 走后端矩形，
    // 不碰 GL 状态机（也没有 GL 上下文）。
    const bool backendOverlay = TVPUseBackendOverlay();
    GLboolean scissorWasEnabled = false;
    GLint prevScissor[4] = {0, 0, winW, winH};
    GLfloat prevClear[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (!backendOverlay) {
        scissorWasEnabled = glIsEnabled(GL_SCISSOR_TEST);
        glGetIntegerv(GL_SCISSOR_BOX, prevScissor);
        glGetFloatv(GL_COLOR_CLEAR_VALUE, prevClear);
        glEnable(GL_SCISSOR_TEST);
    }
    drawFpsRect(padX - bgPad, padY - bgPad, totalW + bgPad * 2, digitH + bgPad * 2, winH, 0.05f, 0.05f, 0.05f, 0.85f);

    int curX = padX;
    for (int i = 0; i < count; ++i) {
        if (i == count - 1) {
            drawFpsRect(curX, padY + digitH - dotW, dotW, dotW, winH, 0.15f, 1.0f, 0.25f, 1.0f);
            curX += dotW + gap;
        }
        drawFpsDigit(digits[i], curX, padY, digitW, digitH, thick, winH);
        curX += digitW + gap;
    }

    if (!backendOverlay) {
        glClearColor(prevClear[0], prevClear[1], prevClear[2], prevClear[3]);
        glScissor(prevScissor[0], prevScissor[1], prevScissor[2], prevScissor[3]);
        if (!scissorWasEnabled) glDisable(GL_SCISSOR_TEST);
    }
}
} // namespace

void TVPDrawPlatformOverlay()
{
    updateAndRenderFpsOverlay();
#ifdef _KRKRSDL3_SWITCH
    renderStickCursor();
#endif
}

void TVPSwapBuffersBackend()
{
    TVPDrawPlatformOverlay();
    SDL_GL_SwapWindow(tvp_window);
}

// GL 上下文归属。
//
// Switch 上逻辑线程与独立呈现线程共用同一个 EGL 上下文（EGL 规定同一时刻
// 只能在一个线程 current）。呈现线程 make current 之后，主线程再调 GL
// 就会打到空上下文上 —— 所以凡是进入 GL 调用（后端各入口）都先过这里切回。
// 未启动呈现线程时它是纯 no-op（SDL_GL_GetCurrentContext 一次比较）。
bool TVPEnsureGLContextCurrent()
{
#if defined(_KRKRSDL3_SWITCH)
    if (tvp_glContext == NULL || tvp_window == NULL)
        return false;
    if (SDL_GL_GetCurrentContext() == tvp_glContext)
        return true;
    if (SDL_GL_MakeCurrent(tvp_window, tvp_glContext))
        return true;
    static bool sWarned = false;
    if (!sWarned)
    {
        sWarned = true;
        SDL_Log("[GL-CTX] SDL_GL_MakeCurrent failed: %s", SDL_GetError());
    }
    return false;
#else
    return true;
#endif
}

// 释放当前线程对 GL 上下文的占用。
// 只有存在第二个使用者（呈现线程）时才需要：单线程时让 context 常驻，
// 省掉每帧往返的 eglMakeCurrent 开销。
void TVPReleaseGLContext()
{
#if defined(_KRKRSDL3_SWITCH)
    if (!g_presentThreadStarted)
        return;
    if (tvp_glContext == NULL || tvp_window == NULL)
        return;
    if (SDL_GL_GetCurrentContext() != tvp_glContext)
        return;
    SDL_GL_MakeCurrent(tvp_window, NULL);
#endif
}

// 插件临时切到自己的 EGL/GL 上下文（如 Live2D Cubism 离屏 ES3 上下文）后，
// 恢复引擎自己的 GL 上下文。非 GL 后端时 tvp_glContext 为空，这里为 no-op。
extern "C" void TVPPluginRestoreEngineGLContext()
{
    if (tvp_glContext && tvp_window)
    {
        SDL_GL_MakeCurrent(tvp_window, tvp_glContext);
    }
}
