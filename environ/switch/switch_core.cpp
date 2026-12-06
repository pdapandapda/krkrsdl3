#include "tjsCommHead.h"

#include "Platform.h"
#include "PlatformFile.h"
#include "TVPApplication.h"
#include "UtilStreams.h"
#include "PlatformVideo.h"

#include <switch.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <thread>
#include <chrono>
#include <SDL3/SDL_log.h>

static void SDLCALL SwitchLogCallback(void* userdata, int category, SDL_LogPriority priority, const char* message)
{
    fprintf(stderr, "[SDL:%d:%d] %s\n", category, (int)priority, message);
    fflush(stderr);
}

// 临时诊断：SDL3 的 Switch 后端探不到核数（sysctlbyname 未实现），会兜底返回 1。
// 这里同时打印内核给出的核掩码，并实测 std::thread 是否真的跨核并行，
// 用来确认"引擎并行分片"在本机能否拿到收益。启动时执行一次，约 100ms。
static void SwitchBenchMultiThread()
{
    const int kShards = 3;
    const int kIters = 12000000;
    auto work = [](int iters) -> uint32_t
    {
        uint32_t x = 0x9e3779b9u;
        for (int i = 0; i < iters; ++i)
            x = x * 1664525u + 1013904223u;
        return x;
    };

    auto t0 = std::chrono::steady_clock::now();
    uint32_t acc = 0;
    for (int i = 0; i < kShards; ++i)
        acc += work(kIters);
    auto t1 = std::chrono::steady_clock::now();

    std::vector<uint32_t> res((size_t)kShards, 0u);
    std::vector<std::thread> workers;
    for (int i = 1; i < kShards; ++i)
        workers.emplace_back(
            [&res, &work, i]()
            { res[(size_t)i] = work(kIters); });
    res[0] = work(kIters);
    for (auto& t : workers)
        t.join();
    for (int i = 0; i < kShards; ++i)
        acc += res[(size_t)i];
    auto t2 = std::chrono::steady_clock::now();

    const double msSerial = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double msParallel = std::chrono::duration<double, std::milli>(t2 - t1).count();

    u64 mask = 0;
    svcGetInfo(&mask, InfoType_CoreMask, CUR_PROCESS_HANDLE, 0);
    int cores = 0;
    for (u64 m = mask; m; m >>= 1)
        cores += (int)(m & 1u);

    SDL_Log("[MT] coremask=0x%llx cores=%d  serial=%.0fms  %d-way=%.0fms  speedup=%.2fx  (chk=%u)",
            (unsigned long long)mask, cores, msSerial, kShards, msParallel,
            msSerial / (msParallel > 0.0 ? msParallel : 1.0), acc);
}

extern "C" void userAppInit(void)
{
    SDL_SetLogPriorities(SDL_LOG_PRIORITY_VERBOSE);
    SDL_SetLogOutputFunction(SwitchLogCallback, nullptr);
    romfsInit();
    hidInitializeTouchScreen();
    socketInitializeDefault();
    nxlinkStdio();
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    SwitchBenchMultiThread();
}

extern "C" void userAppExit(void)
{
    socketExit();
    romfsExit();
}

struct NxFingerPoint {
    uint64_t id;
    float x;
    float y;
};

static std::vector<NxFingerPoint> g_prev_fingers;

// type: 1=DOWN, 2=MOTION, 3=UP
extern "C" void SwitchPumpNativeTouch(void (*cb)(uint64_t id, float x, float y, int type))
{
    HidTouchScreenState state = {0};
    hidGetTouchScreenStates(&state, 1);

    std::vector<NxFingerPoint> curr;
    curr.reserve(state.count);
    for (int i = 0; i < state.count; ++i)
    {
        float nx = (float)state.touches[i].x / 1280.0f;
        float ny = (float)state.touches[i].y / 720.0f;
        if (nx < 0.0f) nx = 0.0f;
        if (nx > 1.0f) nx = 1.0f;
        if (ny < 0.0f) ny = 0.0f;
        if (ny > 1.0f) ny = 1.0f;
        // 统一使用 finger_id + 1 避免 0
        curr.push_back({(uint64_t)state.touches[i].finger_id + 1, nx, ny});
    }

    // 1. 检查抬起的手指（在 prev 中但不在 curr 中）
    for (const auto& pf : g_prev_fingers)
    {
        bool still_down = false;
        for (const auto& cf : curr)
        {
            if (cf.id == pf.id) { still_down = true; break; }
        }
        if (!still_down)
        {
            cb(pf.id, pf.x, pf.y, 3); // UP
        }
    }

    // 2. 检查新按下或移动的手指
    for (const auto& cf : curr)
    {
        bool existed = false;
        for (const auto& pf : g_prev_fingers)
        {
            if (pf.id == cf.id) { existed = true; break; }
        }
        if (!existed)
        {
            cb(cf.id, cf.x, cf.y, 1); // DOWN
        }
        else
        {
            cb(cf.id, cf.x, cf.y, 2); // MOTION
        }
    }

    g_prev_fingers = std::move(curr);
}

tTVPMemoryStream* GetResourceStream(const ttstr& filename)
{
    std::string fname = filename.AsStdString();
    std::string romfsPath = "romfs:/" + fname;
    FILE* fp = fopen(romfsPath.c_str(), "rb");
    if (fp)
    {
        fseek(fp, 0, SEEK_END);
        long sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        tTVPMemoryStream* ret = new tTVPMemoryStream(nullptr, (tjs_uint)sz);
        if (sz > 0)
            fread(ret->GetInternalBuffer(), 1, (size_t)sz, fp);
        fclose(fp);
        return ret;
    }

    static ttstr resourceBasePath = TVPNormalizeStorageName(TVPNativeExeDir) + TJS_N("Res/");
    tTJSBinaryStream* tmp = TVPCreateBinaryStreamForRead(resourceBasePath + filename, 0);
    if (!tmp)
        return nullptr;
    tTVPMemoryStream* ret = new tTVPMemoryStream(nullptr, tmp->GetSize());
    tmp->ReadBuffer(ret->GetInternalBuffer(), tmp->GetSize());
    delete tmp;
    return ret;
}

std::string TVPGetPackageVersionString()
{
    return "switch";
}

ttstr TVPGetOSName()
{
    return "Nintendo Switch (Horizon OS)";
}

void TVPInvokeMenu(int x, int y, void* _menu)
{
}

LayerVideoPlayer* CreateLayerVideoPlayer(TVPVideoEventCallback /*cb*/, void* /*cbctx*/)
{
    return nullptr;
}

OverlayVideoPlayer* CreateOverlayVideoPlayer(TVPVideoEventCallback /*cb*/, void* /*cbctx*/)
{
    return nullptr;
}

void TVPGetMemoryInfo(TVPMemoryInfo& m)
{
    u64 mem_available = 0;
    u64 mem_used = 0;
    svcGetInfo(&mem_available, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0);
    svcGetInfo(&mem_used, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0);

    m.MemTotal = (tjs_uint)(mem_available / 1024);
    m.MemFree = (mem_available > mem_used) ? (tjs_uint)((mem_available - mem_used) / 1024) : 0;
    m.SwapTotal = 0;
    m.SwapFree = 0;
    m.VirtualTotal = m.MemTotal;
    m.VirtualUsed = (tjs_uint)(mem_used / 1024);
}

tjs_int TVPGetSystemFreeMemory()
{
    TVPMemoryInfo m;
    TVPGetMemoryInfo(m);
    return m.MemFree / 1024;
}

tjs_int TVPGetSelfUsedMemory()
{
    u64 mem_used = 0;
    svcGetInfo(&mem_used, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0);
    return (tjs_int)(mem_used / (1024 * 1024));
}
