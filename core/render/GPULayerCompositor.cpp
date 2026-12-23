#include "tjsCommHead.h"

#include "GPULayerCompositor.h"

#include "ComplexRect.h"
#include "LayerBitmap.h"
#include "RenderManager.h"
#include "TVPCompositor.h"
#include "Platform.h"
#include "TVPDebug.h"
#include "tjsNativeLayer.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <atomic>

using namespace krkrsdl3;
using Backend = krkrsdl3::iTVPRenderBackend;

// GPU 合成失败诊断：记录最后一次 RenderNode/DrawImage/EnsureSourceTexture 回退的行号
static std::atomic<int> g_gpuLayerFailLine{0};
// 失败时正在处理的节点信息（仅诊断）
static std::atomic<int> g_failType{-1}, g_failOpa{-1}, g_failImg{-1}, g_failChildren{-1},
    g_failPremul{-1}, g_failDepth{-1};
static bool GpuFail(int line)
{
    g_gpuLayerFailLine.store(line, std::memory_order_relaxed);
    return false;
}
namespace krkrsdl3
{
void TVPGetGpuLayerFailLine(int* line)
{
    if (line)
        *line = g_gpuLayerFailLine.exchange(0, std::memory_order_relaxed);
}
void TVPGetGpuLayerFailInfo(int* line, int* type, int* opa, int* img, int* children, int* premul)
{
    if (line) *line = g_gpuLayerFailLine.exchange(0, std::memory_order_relaxed);
    if (type) *type = g_failType.exchange(-1, std::memory_order_relaxed);
    if (opa) *opa = g_failOpa.exchange(-1, std::memory_order_relaxed);
    if (img) *img = g_failImg.exchange(-1, std::memory_order_relaxed);
    if (children) *children = g_failChildren.exchange(-1, std::memory_order_relaxed);
    if (premul) *premul = g_failPremul.exchange(-1, std::memory_order_relaxed);
}
} // namespace krkrsdl3

namespace
{
inline bool IsEmpty(const tTVPRect& r)
{
    return r.left >= r.right || r.top >= r.bottom;
}
inline tTVPRect IntersectRect(const tTVPRect& a, const tTVPRect& b)
{
    tTVPRect r(std::max(a.left, b.left), std::max(a.top, b.top), std::min(a.right, b.right),
               std::min(a.bottom, b.bottom));
    if (IsEmpty(r))
        r.clear();
    return r;
}
inline float Clamp01(float v)
{
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
} // namespace

//---------------------------------------------------------------------------
tTVPGPULayerCompositor::tTVPGPULayerCompositor() = default;

tTVPGPULayerCompositor::~tTVPGPULayerCompositor()
{
    Release();
}

void tTVPGPULayerCompositor::DestroyResources()
{
    if (!backend_)
        return;
    for (auto& s : sources_)
    {
        if (s.gpu)
            backend_->DestroyTexture(s.gpu);
        s.gpu = nullptr;
    }
    sources_.clear();
    for (auto* g : groups_)
    {
        if (g)
        {
            if (g->handle)
                backend_->DestroyTarget(g->handle);
            delete g;
        }
    }
    groups_.clear();
    for (auto& t : transTextures_)
    {
        if (t.gpu)
            backend_->DestroyTexture(t.gpu);
        t.gpu = nullptr;
    }
    transTextures_.clear();
    if (transScratch_)
    {
        delete transScratch_;
        transScratch_ = nullptr;
    }
    if (dummyTex_)
    {
        backend_->DestroyTexture(dummyTex_);
        dummyTex_ = nullptr;
    }
    if (compositeTarget_)
    {
        backend_->DestroyTarget(compositeTarget_);
        compositeTarget_ = nullptr;
    }
    rendered_ = false;
    canvasW_ = 0;
    canvasH_ = 0;
}

void tTVPGPULayerCompositor::Release()
{
    DestroyResources();
    backend_ = nullptr;
}

void* tTVPGPULayerCompositor::GetPresentTexture() const
{
    if (!backend_ || !compositeTarget_)
        return nullptr;
    return backend_->GetTargetTexture(compositeTarget_);
}

void tTVPGPULayerCompositor::TrimSourceCache()
{
    if ((frameId_ % 180) != 0 || sources_.size() <= 96)
        return;
    for (size_t i = 0; i < sources_.size();)
    {
        if (sources_[i].lastFrame + 240 < frameId_)
        {
            if (sources_[i].gpu && backend_)
                backend_->DestroyTexture(sources_[i].gpu);
            sources_.erase(sources_.begin() + (std::ptrdiff_t)i);
        }
        else
        {
            ++i;
        }
    }
}

void* tTVPGPULayerCompositor::EnsureSourceTexture(iTVPTexture2D* cpuTex)
{
    if (!cpuTex || !backend_)
        { g_gpuLayerFailLine.store(__LINE__, std::memory_order_relaxed); return nullptr; }
    if (cpuTex->GetFormat() != TVPTextureFormat::RGBA)
        { g_gpuLayerFailLine.store(__LINE__, std::memory_order_relaxed); return nullptr; }
    const int w = (int)cpuTex->GetWidth();
    const int h = (int)cpuTex->GetHeight();
    if (w <= 0 || h <= 0)
        { g_gpuLayerFailLine.store(__LINE__, std::memory_order_relaxed); return nullptr; }
    const uint64_t inst = cpuTex->GetInstanceId();
    const uint64_t ver = cpuTex->GetContentVersion();

    SourceTex* e = nullptr;
    for (auto& s : sources_)
    {
        if (s.cpu == cpuTex)
        {
            e = &s;
            break;
        }
    }
    if (!e)
    {
        sources_.emplace_back();
        e = &sources_.back();
        e->cpu = cpuTex;
        e->instanceId = 0;
    }
    if (e->instanceId != 0 && e->instanceId != inst)
    {
        // 同一地址的新纹理对象（旧对象已销毁）：旧 GPU 纹理不可复用
        if (e->gpu)
            backend_->DestroyTexture(e->gpu);
        e->gpu = nullptr;
        e->width = e->height = 0;
        e->instanceId = 0;
        e->version = 0;
    }
    if (!e->gpu || e->width != w || e->height != h)
    {
        if (e->gpu)
            backend_->DestroyTexture(e->gpu);
        e->gpu = backend_->CreateTexture(w, h);
        e->width = w;
        e->height = h;
        e->version = 0;
        if (!e->gpu)
            { g_gpuLayerFailLine.store(__LINE__, std::memory_order_relaxed); return nullptr; }
    }
    if (e->instanceId != inst || e->version != ver || ver == 0)
    {
        const void* pixels = cpuTex->GetScanLineForRead(0);
        const int pitch = cpuTex->GetPitch();
        if (!pixels || pitch <= 0)
            { g_gpuLayerFailLine.store(__LINE__, std::memory_order_relaxed); return nullptr; }
        backend_->UpdateTexture(e->gpu, (const uint8_t*)pixels, w, h, pitch);
        e->instanceId = inst;
        e->version = ver;
    }
    e->lastFrame = frameId_;
    return e->gpu;
}

bool tTVPGPULayerCompositor::DrawImage(tTJSNI_BaseLayer* node,
                                       int originX,
                                       int originY,
                                       const tTVPRect& clip,
                                       const Ctx& ctx,
                                       int blendMode,
                                       float opacity)
{
    if (!node || !node->MainImage)
        return true;
    iTVPBaseBitmap* bmp = node->MainImage;
    int iw = 0, ih = 0;
    void* gpu = nullptr;
    bool useGpuSource = false;
    if (node->GpuSource && node->GpuSource->GetTexture())
    {
        const int sw = node->GpuSource->GetWidth();
        const int sh = node->GpuSource->GetHeight();
        if (sw > 0 && sh > 0 && sw == (int)bmp->GetWidth() && sh == (int)bmp->GetHeight())
        {
            iw = sw;
            ih = sh;
            gpu = node->GpuSource->GetTexture();
            useGpuSource = true;
        }
    }
    iTVPTexture2D* cpuTex = nullptr;
    if (!useGpuSource && node->InTransition && !node->TransWithChildren &&
        node->DivisibleTransHandler)
    {
        // 叶子层可分割转场（如 KAG 的 transFrom/transTo）：在 CPU 上按当前进度计算
        // 该图层的转场结果（与 CPU 路径同一 handler），再上传成普通 GPU 纹理参与
        // 本帧 GPU 合成；这样其余图层（尤其 Live2D Vulkan 直读目标）不再整帧回退
        // CPU，也不会物化/显示静态回退图。
        int tw = (int)bmp->GetWidth();
        int th = (int)bmp->GetHeight();
        if (tw <= 0 || th <= 0)
            return GpuFail(__LINE__);
        TransTex* tt = nullptr;
        for (auto& e : transTextures_)
        {
            if (e.node == node)
            {
                tt = &e;
                break;
            }
        }
        if (!tt)
        {
            transTextures_.emplace_back();
            tt = &transTextures_.back();
            tt->node = node;
        }
        if (!tt->gpu || tt->width != tw || tt->height != th)
        {
            if (tt->gpu)
                backend_->DestroyTexture(tt->gpu);
            tt->gpu = backend_->CreateTexture(tw, th);
            tt->width = tw;
            tt->height = th;
            if (!tt->gpu)
                return GpuFail(__LINE__);
        }
        if (!transScratch_)
            transScratch_ = new tTVPBaseTexture(tw, th, 32);
        else if ((int)transScratch_->GetWidth() != tw ||
                 (int)transScratch_->GetHeight() != th)
            transScratch_->SetSize(tw, th);
        tTVPRect sr(0, 0, tw, th);
        transScratch_->Fill(sr, 0);
        node->DoDivisibleTransition(transScratch_, 0, 0, sr);
        backend_->UpdateTexture(tt->gpu,
                                (const uint8_t*)transScratch_->GetScanLine(0),
                                tw, th, transScratch_->GetPitchBytes());
        gpu = tt->gpu;
        iw = tw;
        ih = th;
        useGpuSource = false;
    }
    else if (!useGpuSource)
    {
        cpuTex = bmp->GetTexture();
        gpu = EnsureSourceTexture(cpuTex);
        if (!gpu)
            return GpuFail(__LINE__);
        iw = (int)cpuTex->GetWidth();
        ih = (int)cpuTex->GetHeight();
    }
    const int imgX = originX + node->ImageLeft;
    const int imgY = originY + node->ImageTop;

    tTVPRect bounds(imgX, imgY, imgX + iw, imgY + ih);
    tTVPRect tgt(ctx.ox, ctx.oy, ctx.ox + ctx.targetW, ctx.oy + ctx.targetH);
    tTVPRect canvas(0, 0, canvasW_, canvasH_);
    tTVPRect vis = IntersectRect(IntersectRect(IntersectRect(clip, bounds), tgt), canvas);
    if (IsEmpty(vis))
        return true;

    const int sx0 = vis.left - imgX;
    const int sy0 = vis.top - imgY;
    const int sx1 = vis.right - imgX;
    const int sy1 = vis.bottom - imgY;
    if (sx0 < 0 || sy0 < 0 || sx1 > iw || sy1 > ih)
        return GpuFail(__LINE__);

    float u0, v0, u1, v1;
    if (useGpuSource)
    {
        // 外部 GPU 纹理通常与图层位图同尺寸；gl 导出的纹理需要 flipY
        const float fw = (float)node->GpuSource->GetWidth();
        const float fh = (float)node->GpuSource->GetHeight();
        u0 = (float)sx0 / fw;
        u1 = (float)sx1 / fw;
        if (node->GpuSource->GetFlipY())
        {
            v0 = 1.0f - (float)sy0 / fh;
            v1 = 1.0f - (float)sy1 / fh;
        }
        else
        {
            v0 = (float)sy0 / fh;
            v1 = (float)sy1 / fh;
        }
    }
    else
    {
        u0 = (float)sx0 / (float)iw;
        v0 = (float)sy0 / (float)ih;
        u1 = (float)sx1 / (float)iw;
        v1 = (float)sy1 / (float)ih;
    }

    backend_->SetBlend(blendMode, Clamp01(opacity), nullptr, nullptr);
    backend_->DrawRect(gpu, (float)(vis.left - ctx.ox), (float)(vis.top - ctx.oy),
                       (float)vis.get_width(), (float)vis.get_height(), u0, v0, u1, v1);
    return true;
}

void tTVPGPULayerCompositor::DrawSolidRect(const tTVPRect& rectCanvas,
                                           uint32_t colorBytes,
                                           const Ctx& ctx,
                                           int mode)
{
    tTVPRect tgt(ctx.ox, ctx.oy, ctx.ox + ctx.targetW, ctx.oy + ctx.targetH);
    tTVPRect canvas(0, 0, canvasW_, canvasH_);
    tTVPRect r = IntersectRect(IntersectRect(rectCanvas, tgt), canvas);
    if (IsEmpty(r))
        return;
    const float col[4] = {(float)(colorBytes & 0xff) / 255.0f,
                          (float)((colorBytes >> 8) & 0xff) / 255.0f,
                          (float)((colorBytes >> 16) & 0xff) / 255.0f,
                          (float)((colorBytes >> 24) & 0xff) / 255.0f};
    backend_->SetBlend(mode, 1.0f, col, nullptr);
    backend_->DrawRect(dummyTex_, (float)(r.left - ctx.ox), (float)(r.top - ctx.oy),
                       (float)r.get_width(), (float)r.get_height());
}

tTVPGPULayerCompositor::GroupTarget* tTVPGPULayerCompositor::AcquireGroupTarget(int w, int h)
{
    GroupTarget* best = nullptr;
    for (auto* g : groups_)
    {
        if (!g || g->usedFrame == frameId_)
            continue;
        if (g->width >= w && g->height >= h)
        {
            if (!best || (int64_t)g->width * g->height < (int64_t)best->width * best->height)
                best = g;
        }
    }
    if (best)
    {
        best->usedFrame = frameId_;
        return best;
    }
    void* handle = backend_->CreateTarget(w, h);
    if (!handle)
        return nullptr;
    auto* g = new GroupTarget();
    g->handle = handle;
    g->width = w;
    g->height = h;
    g->usedFrame = frameId_;
    groups_.push_back(g);
    return g;
}

bool tTVPGPULayerCompositor::RenderNode(tTJSNI_BaseLayer* node,
                                        int parentOriginX,
                                        int parentOriginY,
                                        const tTVPRect& parentClip,
                                        const Ctx& ctx,
                                        bool isRoot)
{
    if (!node)
        return true;
    if (!isRoot)
    {
        if (!node->Visible || node->Opacity == 0)
            return true;
    }
    if (node->InTransition)
    {
        // 仅支持无子层的 divisible 转场（在 DrawImage 内计算转场结果）；
        // 带子层的树形转场仍交给 CPU 完整路径。
        if (node->TransWithChildren || !node->DivisibleTransHandler || !node->MainImage)
            return GpuFail(__LINE__);
    }

    const int ox = parentOriginX + node->Rect.left;
    const int oy = parentOriginY + node->Rect.top;
    const int bw = node->Rect.get_width();
    const int bh = node->Rect.get_height();
    if (bw <= 0 || bh <= 0)
        return true;

    tTVPRect layerBounds(ox, oy, ox + bw, oy + bh);
    tTVPRect canvas(0, 0, canvasW_, canvasH_);
    tTVPRect clip = IntersectRect(IntersectRect(parentClip, layerBounds), canvas);
    if (IsEmpty(clip))
        return true;

    const int type = (int)node->DisplayType;
    int opa = (int)node->Opacity;
    if (opa < 0)
        opa = 0;
    if (opa > 255)
        opa = 255;
    g_failType.store(type, std::memory_order_relaxed);
    g_failOpa.store(opa, std::memory_order_relaxed);
    g_failImg.store(node->MainImage ? 1 : 0, std::memory_order_relaxed);
    g_failChildren.store((int)node->Children.GetCount(), std::memory_order_relaxed);
    g_failPremul.store(ctx.premul ? 1 : 0, std::memory_order_relaxed);
    g_failDepth.store(ctx.depth, std::memory_order_relaxed);

    // 是否存在可见子节点
    bool hasSeenChild = false;
    const tjs_int childCount = node->Children.GetCount();
    for (tjs_int i = 0; i < childCount; ++i)
    {
        tTJSNI_BaseLayer* child = node->Children[i];
        if (child && child->Visible && child->Opacity != 0)
        {
            hasSeenChild = true;
            break;
        }
    }

    switch (type)
    {
        case (int)ltBinder: {
            // 完全透传：自身不绘制，子节点直接画到父目标（仍受本层矩形裁剪）
            if (!hasSeenChild)
                return true;
            for (tjs_int i = 0; i < childCount; ++i)
            {
                tTJSNI_BaseLayer* child = node->Children[i];
                if (!child)
                    continue;
                if (!RenderNode(child, ox, oy, clip, ctx, false))
                    return false;
            }
            return true;
        }
        case (int)ltOpaque: {
            if (opa == 255)
            {
                if (node->MainImage)
                {
                    const int mode = ctx.premul ? Backend::BM_PREMUL_OPAQUE : Backend::BM_COPY;
                    if (!DrawImage(node, ox, oy, clip, ctx, mode, 1.0f))
                        return false;
                }
                else
                {
                    const uint32_t neutral = node->NeutralColor;
                    if (ctx.premul && ((neutral >> 24) & 0xff) != 0xff)
                        return GpuFail(__LINE__); // 仅支持不透明纯色填充进预乘组目标
                    const int fillMode =
                        ctx.premul ? Backend::BM_PREMUL_FILL : Backend::BM_FILL;
                    if (hasSeenChild)
                    {
                        // 与 CPU 一致：在子层覆盖区域先填父层底色，再绘制子层
                        for (tjs_int i = 0; i < childCount; ++i)
                        {
                            tTJSNI_BaseLayer* child = node->Children[i];
                            if (!child || !child->Visible || child->Opacity == 0)
                                continue;
                            const int cx = ox + child->Rect.left;
                            const int cy = oy + child->Rect.top;
                            tTVPRect cb(cx, cy, cx + child->Rect.get_width(),
                                        cy + child->Rect.get_height());
                            DrawSolidRect(IntersectRect(cb, clip), neutral, ctx, fillMode);
                        }
                    }
                    else
                    {
                        DrawSolidRect(clip, neutral, ctx, fillMode);
                    }
                }
                if (hasSeenChild)
                {
                    for (tjs_int i = 0; i < childCount; ++i)
                    {
                        tTJSNI_BaseLayer* child = node->Children[i];
                        if (!child)
                            continue;
                        if (!RenderNode(child, ox, oy, clip, ctx, false))
                            return false;
                    }
                }
                return true;
            }
            // 半透明 ltOpaque：仅支持无子节点的叶子层
            if (hasSeenChild)
                return GpuFail(__LINE__);
            if (!node->MainImage)
                return GpuFail(__LINE__);
            {
                const int mode = ctx.premul ? Backend::BM_PREMUL_OPAQUE : Backend::BM_CONSTALPHA;
                return DrawImage(node, ox, oy, clip, ctx, mode, (float)opa / 255.0f);
            }
        }
        case (int)ltAlpha: {
            if (hasSeenChild)
            {
                if (opa == 255)
                {
                    if (node->MainImage)
                    {
                        const int mode =
                            ctx.premul ? Backend::BM_PREMUL_ALPHA : Backend::BM_ALPHA;
                        if (!DrawImage(node, ox, oy, clip, ctx, mode, 1.0f))
                            return false;
                    }
                    Ctx cctx = ctx;
                    cctx.insideAlphaGroup = true;
                    for (tjs_int i = 0; i < childCount; ++i)
                    {
                        tTJSNI_BaseLayer* child = node->Children[i];
                        if (!child)
                            continue;
                        if (!RenderNode(child, ox, oy, clip, cctx, false))
                            return false;
                    }
                    return true;
                }
                // 组透明度 <255：渲染到预乘 alpha 临时目标，再按组透明度合成回父目标
                if (ctx.depth >= 8)
                    return GpuFail(__LINE__);
                const int gw = clip.get_width();
                const int gh = clip.get_height();
                GroupTarget* gt = AcquireGroupTarget(gw, gh);
                if (!gt)
                    return GpuFail(__LINE__);
                backend_->SetTarget(gt->handle);
                backend_->ClearTarget(true);

                Ctx gctx;
                gctx.target = gt->handle;
                gctx.ox = clip.left;
                gctx.oy = clip.top;
                gctx.targetW = gt->width;
                gctx.targetH = gt->height;
                gctx.premul = true;
                gctx.insideAlphaGroup = true;
                gctx.depth = ctx.depth + 1;
                if (node->MainImage)
                {
                    if (!DrawImage(node, ox, oy, clip, gctx, Backend::BM_PREMUL_ALPHA, 1.0f))
                        return false;
                }
                for (tjs_int i = 0; i < childCount; ++i)
                {
                    tTJSNI_BaseLayer* child = node->Children[i];
                    if (!child)
                        continue;
                    if (!RenderNode(child, ox, oy, clip, gctx, false))
                        return false;
                }
                void* groupTex = backend_->GetTargetTexture(gt->handle);
                if (!groupTex)
                    return GpuFail(__LINE__);
                backend_->SetTarget(ctx.target);
                backend_->SetBlend(Backend::BM_PREMUL_OVER, (float)opa / 255.0f, nullptr,
                                   nullptr);
                backend_->DrawRect(groupTex, (float)(clip.left - ctx.ox),
                                   (float)(clip.top - ctx.oy), (float)gw, (float)gh, 0.0f, 0.0f,
                                   (float)gw / (float)gt->width,
                                   (float)gh / (float)gt->height);
                return true;
            }
            // 叶子 alpha 层（或只有隐藏子层）
            if (node->MainImage)
            {
                const int mode = ctx.premul ? Backend::BM_PREMUL_ALPHA : Backend::BM_ALPHA;
                return DrawImage(node, ox, oy, clip, ctx, mode, (float)opa / 255.0f);
            }
            return true;
        }
        case (int)ltAddAlpha: {
            // addalpha 图层（KAG 对话框等常用）：MainImage 以 additive-alpha（预乘）
            // 形式存储，CPU 侧对应 bmAddAlpha / bmAddAlphaOnAlpha：
            //   d' = s + d*(1 - s.a)（颜色与 alpha 同一公式）
            // 与后端 BM_PREMUL_OVER（method 13 + 管线 9：ONE / ONE_MINUS_SRC_ALPHA）
            // 完全一致；opacity 通过 shader 缩放预乘色与 alpha 实现。
            if (node->MainImage)
            {
                if (!DrawImage(node, ox, oy, clip, ctx, Backend::BM_PREMUL_OVER,
                               (float)opa / 255.0f))
                    return false;
            }
            if (hasSeenChild)
            {
                for (tjs_int i = 0; i < childCount; ++i)
                {
                    tTJSNI_BaseLayer* child = node->Children[i];
                    if (!child)
                        continue;
                    if (!RenderNode(child, ox, oy, clip, ctx, false))
                        return false;
                }
            }
            return true;
        }
        default: {
            // 其他混合类型：只支持直接画到最终目标（不在 alpha 组/预乘组内）的叶子层
            if (hasSeenChild)
                return GpuFail(__LINE__);
            if (ctx.premul || ctx.insideAlphaGroup)
                return GpuFail(__LINE__);
            if (!node->MainImage)
                return true;
            int mode = -1;
            switch (type)
            {
                case (int)ltAdditive:
                    mode = Backend::BM_ADD_RM;
                    break;
                case (int)ltSubtractive:
                    mode = Backend::BM_SUB;
                    break;
                case (int)ltMultiplicative:
                    mode = Backend::BM_MUL_RM;
                    break;
                default:
                    return GpuFail(__LINE__);
            }
            return DrawImage(node, ox, oy, clip, ctx, mode, (float)opa / 255.0f);
        }
    }
}

bool tTVPGPULayerCompositor::Render(tTJSNI_BaseLayer* primary, int width, int height)
{
    rendered_ = false;
    g_gpuLayerFailLine.store(0, std::memory_order_relaxed);
    if (!primary || width <= 0 || height <= 0)
        return GpuFail(__LINE__);

    // 环境变量开关：KRKR_GPU_LAYERS=0 可强制走 CPU 合成（调试/兼容）
    static int forceCpu = -1;
    if (forceCpu < 0)
    {
        const char* env = getenv("KRKR_GPU_LAYERS");
        forceCpu = (env && (env[0] == '0' || env[0] == 'n' || env[0] == 'N')) ? 1 : 0;
    }
    if (forceCpu)
        return GpuFail(__LINE__);

    iTVPRenderBackend* be = TVPGetRenderBackend();
    if (!be || !be->IsHardware())
        return GpuFail(__LINE__);
    if (be != backend_)
    {
        if (backend_)
            Release();
        backend_ = be;
    }

    if (canvasW_ != width || canvasH_ != height)
    {
        // 画布尺寸变化：重建目标（源贴图缓存与纹理尺寸绑定，一并清理最简单）
        DestroyResources();
        backend_ = be;
        canvasW_ = width;
        canvasH_ = height;
    }
    if (!compositeTarget_)
    {
        compositeTarget_ = backend_->CreateTarget(width, height);
        if (!compositeTarget_)
            return GpuFail(__LINE__);
    }
    if (!dummyTex_)
    {
        dummyTex_ = backend_->CreateTexture(1, 1);
        if (!dummyTex_)
            return GpuFail(__LINE__);
        const uint8_t px[4] = {255, 255, 255, 255};
        backend_->UpdateTexture(dummyTex_, px, 1, 1, 4);
    }

    frameId_++;

    // 清屏 + 铺不透明黑底（与 CPU DrawBuffer 初始 0xFF000000 一致）
    backend_->SetTarget(compositeTarget_);
    backend_->ClearTarget(true);
    {
        const float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        backend_->SetBlend(Backend::BM_FILL, 1.0f, black, nullptr);
        backend_->DrawRect(dummyTex_, 0.0f, 0.0f, (float)width, (float)height);
    }

    Ctx rootCtx;
    rootCtx.target = compositeTarget_;
    rootCtx.ox = 0;
    rootCtx.oy = 0;
    rootCtx.targetW = width;
    rootCtx.targetH = height;
    rootCtx.premul = false;
    rootCtx.insideAlphaGroup = false;
    rootCtx.depth = 0;
    tTVPRect canvas(0, 0, width, height);
    if (!RenderNode(primary, 0, 0, canvas, rootCtx, true))
    {
        // 不覆盖内部具体的失败行号（RenderNode 内已通过 GpuFail 记录）
        rendered_ = false;
        return false;
    }
    rendered_ = true;
    TrimSourceCache();
    return true;
}
