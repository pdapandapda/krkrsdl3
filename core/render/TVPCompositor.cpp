#include "tjsCommHead.h"
#include "TVPCompositor.h"
#include "Platform.h"
#include "PlatformView.h" // TVPReleaseGLContext（GL 上下文跨线程交接）

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <vector>
#include <mutex>

//---------------------------------------------------------------------------
// 窗口贴图合成调度器
//
// 职责：
//   1. 维护当前渲染后端（见 backend/RenderBackend.h，GL/Vulkan/SW 等实现）
//   2. 维护参与合成的贴图列表（窗口 sprite + overlay）
//   3. 统一计算 letterbox 变换（scale/xPos/yPos），再交给后端绘制
//
// 历史说明：本文件原为 GL 直写实现（shader/纹理/绘制），
// GL 代码已迁移至 backend/GLRenderBackend.cpp，此处不再包含任何图形 API 调用。
//---------------------------------------------------------------------------

// 合成器全局递归锁（声明见 TVPCompositor.h）。函数内静态变量避免静态初始化顺序问题。
namespace krkrsdl3
{
static std::recursive_mutex& CompositorMutex()
{
    static std::recursive_mutex m;
    return m;
}
// 递归深度（每线程）。GL 上下文只能在最外层临界区结束时释放，
// 嵌套的内层退出时还在同一段 GL 使用中。
// 递归深度：同一时刻只有持锁线程访问，解锁后归零，普通静态变量即可。
// Switch/devkitA64 下 thread_local 首次 TLS 访问会崩溃，不能使用。
static int CompositorLockDepth = 0;
// 锁等待统计（诊断）：只在拿锁前后各取一次时间，开销可忽略
static std::atomic<uint64_t> LockWaitNs{0};
static std::atomic<int> LockWaitCount{0};
static std::atomic<uint64_t> LockWaitMaxNs{0};
void TVPGetCompositorLockStats(double* waitMs, int* waitCount, double* maxMs)
{
    const uint64_t ns = LockWaitNs.exchange(0, std::memory_order_relaxed);
    const int cnt = LockWaitCount.exchange(0, std::memory_order_relaxed);
    const uint64_t mx = LockWaitMaxNs.exchange(0, std::memory_order_relaxed);
    if (waitMs)
        *waitMs = (double)ns / 1e6;
    if (waitCount)
        *waitCount = cnt;
    if (maxMs)
        *maxMs = (double)mx / 1e6;
}
void TVPLockCompositor()
{
    const auto t0 = std::chrono::steady_clock::now();
    CompositorMutex().lock();
    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t waited =
        (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    if (waited > 50000) // > 0.05ms 才记，过滤无竞争
    {
        LockWaitNs.fetch_add(waited, std::memory_order_relaxed);
        LockWaitCount.fetch_add(1, std::memory_order_relaxed);
        uint64_t prev = LockWaitMaxNs.load(std::memory_order_relaxed);
        while (waited > prev &&
               !LockWaitMaxNs.compare_exchange_weak(prev, waited, std::memory_order_relaxed))
        {
        }
    }
    ++CompositorLockDepth;
}
void TVPUnlockCompositor()
{
    // 释放必须发生在解锁之前：另一个线程拿到锁后会立刻 make current，
    // 而 EGL 要求原持有者先解除绑定（否则 eglMakeCurrent 返回 EGL_BAD_ACCESS）。
    if (--CompositorLockDepth <= 0)
    {
        CompositorLockDepth = 0;
        TVPReleaseGLContext();
    }
    CompositorMutex().unlock();
}
} // namespace krkrsdl3

static std::vector<TVPSprite*> renderTexture;

namespace krkrsdl3
{
//---------------------------------------------------------------------------
// 后端注册表
// （函数内静态变量：避免跨编译单元的静态初始化顺序问题）
//---------------------------------------------------------------------------
static std::vector<TVPRenderBackendDesc>& GetRegistry()
{
    static std::vector<TVPRenderBackendDesc> registry;
    return registry;
}
static iTVPRenderBackend*& GetCurrentBackendRef()
{
    static iTVPRenderBackend* backend = nullptr;
    return backend;
}

static bool& GetStretchModeRef()
{
    static bool stretch = false;
    return stretch;
}

void TVPSetStretchMode(bool enable)
{
    GetStretchModeRef() = enable;
}

bool TVPGetStretchMode()
{
    return GetStretchModeRef();
}

void TVPRegisterRenderBackend(const TVPRenderBackendDesc& desc)
{
    if (!desc.name)
        return;
    auto& registry = GetRegistry();
    for (const auto& existing : registry)
    {
        if (std::string(existing.name) == desc.name)
            return; // 已注册，去重
    }
    registry.push_back(desc);
}

std::vector<std::string> TVPListRenderBackends()
{
    std::vector<std::string> result;
    for (const auto& desc : GetRegistry())
    {
        if (desc.probe && !desc.probe())
            continue;
        result.push_back(desc.name);
    }
    return result;
}

bool TVPRenderBackendAvailable(const std::string& name)
{
    for (const auto& desc : GetRegistry())
    {
        if (desc.name == name)
            return !desc.probe || desc.probe();
    }
    return false;
}

//---------------------------------------------------------------------------
// 全局当前后端
//---------------------------------------------------------------------------
void TVPSetRenderBackend(iTVPRenderBackend* backend)
{
    GetCurrentBackendRef() = backend;
}

iTVPRenderBackend* TVPGetRenderBackend()
{
    return GetCurrentBackendRef();
}

void TVPShutdownRenderBackend()
{
    delete GetCurrentBackendRef();
    GetCurrentBackendRef() = nullptr;
}

// 合成器全局信息采集（转发给当前后端，GL 后端输出厂商/版本/扩展日志）
void fetchGLInfo()
{
    iTVPRenderBackend* backend = TVPGetRenderBackend();
    if (backend)
        backend->FetchInfo();
}

// 素材加入渲染
void TVPJoinTexture(TVPSprite* sp)
{
    tTVPCompositorLock lk;
    renderTexture.push_back(sp);
}

// 素材离开渲染
void TVPDepartTexture(TVPSprite* sp)
{
    tTVPCompositorLock lk;
    // 必须按 sprite 指针本身匹配：GPU 后端下多个窗口 sprite 可能借用同一贴图
    // （或 texture 字段已被 ReleaseBorrowedTexture 置空），按 texture 句柄匹配会
    // 摘错条目，把已销毁窗口的裸 sprite 指针留在 renderTexture 里，退出时
    // TVPClearAllTexture 解引用悬空指针 → 堆破坏。
    for (size_t i = 0; i < renderTexture.size(); i++)
    {
        if (renderTexture.at(i) == sp)
        {
            renderTexture.erase(renderTexture.begin() + i);
            break;
        }
    }
}

// 统一 letterbox 计算：保持宽高比地缩放并居中（所有后端共用同一套行为）
static void TVPCalcLetterbox(TVPSprite* sp, int winWidth, int winHeight)
{
    float currScale = std::min(((float)winWidth) / sp->width, ((float)winHeight) / sp->height);
    sp->scale = currScale;
    sp->xPos = (winWidth - currScale * sp->width) / 2.0f;
    sp->yPos = (winHeight - currScale * sp->height) / 2.0f;
}

void TVPPreparePresent()
{
    // 注意这里故意不拿合成器锁：等待上一帧栅栏可能长达一个 vsync 周期，
    // 持锁等待会把逻辑线程的上传/合成全部堵住（实测只能跑到 20~30fps）。
    iTVPRenderBackend* backend = TVPGetRenderBackend();
    if (backend)
        backend->PreparePresent();
}

void TVPRenderOnce(int winWidth, int winHeight)
{
    tTVPCompositorLock lk;
    iTVPRenderBackend* backend = TVPGetRenderBackend();
    if (!backend)
        return;

    backend->BeginFrame(winWidth, winHeight);

    const bool stretch = TVPGetStretchMode();

    // 绘制 currentSprite
    TVPSprite* retSpr = KRKR_Get_Current_Sprite();
    if (retSpr && retSpr->texture)
    {
        if (stretch)
        {
            backend->DrawWindowTexture(retSpr->texture, 0.0f, 0.0f,
                                       (float)winWidth, (float)winHeight);
        }
        else
        {
            TVPCalcLetterbox(retSpr, winWidth, winHeight);
            backend->DrawWindowTexture(retSpr->texture, retSpr->xPos, retSpr->yPos,
                                       retSpr->scale * retSpr->width, retSpr->scale * retSpr->height);
        }
    }

    // 绘制 overlay
    for (auto texture : renderTexture)
    {
        if (texture->isVisible && texture->type == 2 && texture->texture)
        {
            if (stretch)
            {
                backend->DrawWindowTexture(texture->texture, 0.0f, 0.0f,
                                           (float)winWidth, (float)winHeight);
            }
            else
            {
                TVPCalcLetterbox(texture, winWidth, winHeight);
                backend->DrawWindowTexture(texture->texture, texture->xPos, texture->yPos,
                                           texture->scale * texture->width, texture->scale * texture->height);
            }
        }
    }

    backend->EndFrame();
}

// 创建素材
void TVPCreateTexture(TVPSprite& sp)
{
    tTVPCompositorLock lk;
    iTVPRenderBackend* backend = TVPGetRenderBackend();
    if (!backend)
        return;
    sp.texture = backend->CreateWindowTexture(sp.width, sp.height);
}

// 更新素材
void TVPUpdateTexture(TVPSprite* sp, uint8_t* buff, int width, int height, int pitch)
{
    tTVPCompositorLock lk;
    iTVPRenderBackend* backend = TVPGetRenderBackend();
    if (!backend || !sp->texture)
        return;
    backend->UpdateWindowTexture(sp->texture, buff, width, height, pitch);
}

// 销毁素材
void TVPDestroyTexture(TVPSprite* sp)
{
    tTVPCompositorLock lk;
    iTVPRenderBackend* backend = TVPGetRenderBackend();
    // 借用的纹理（GPU 别名）不由 sprite 销毁，只解除引用
    if (backend && sp->texture && !sp->borrowedTexture)
        backend->DestroyWindowTexture(sp->texture);
    sp->texture = nullptr;
    sp->borrowedTexture = false;
}

// TODO 或许应该和window整合起来管理
void TVPClearAllTexture()
{
    tTVPCompositorLock lk;
    for (auto sp : renderTexture)
    {
        TVPDestroyTexture(sp);
    }
    renderTexture.clear();
}

void iTVPRenderBackend::DrawQuads(void* texture,
                                  const float* vertices,
                                  int quadCount,
                                  const uint16_t* indices,
                                  int indexCount)
{
    // 默认回退：逐 quad 调用 DrawMesh（GL/SW 立即模式无批量开销，行为不变）。
    // 顶点布局按每 quad 4 个交错 (x,y,u,v)；索引默认 (0,1,2,2,3,0)。
    if (!vertices || quadCount <= 0)
        return;
    // opacity / 染色属于"当前混合状态"（Batch 接口不带这两个参数）：
    // 必须取 SetBlend 记录的值，不能写死 1.0，否则半透明图层会被画成不透明。
    const float opacity = GetBlendOpacity();
    const float* modulation = GetBlendModulation();
    const uint16_t defaultIdx[6] = {0, 1, 2, 2, 3, 0};
    const uint16_t* idx = indices && indexCount > 0 ? indices : defaultIdx;
    const int nIdx = indices && indexCount > 0 ? indexCount : 6;
    for (int q = 0; q < quadCount; ++q)
    {
        const float* v = vertices + (size_t)q * 16;
        DrawMesh(v, 4, idx, nIdx, texture, opacity, modulation);
    }
}

} // namespace krkrsdl3
