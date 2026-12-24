#include "tjsCommHead.h"

#include "GPULayerCompositor.h"

#include "ComplexRect.h"
#include "LayerBitmap.h"
#include "RenderManager.h"
#include "TVPCompositor.h"
#include "Platform.h"
#include "TVPDebug.h"
#include "tjsNativeLayer.h"
#include "transhandler.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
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
namespace
{
bool s_gpuLayerCompositing = false;
}
bool krkrsdl3::TVPIsGPULayerCompositing()
{
    return s_gpuLayerCompositing;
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
inline uint64_t NowUs()
{
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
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
    for (auto& r : ruleTextures_)
    {
        if (r.gpu)
            backend_->DestroyTexture(r.gpu);
        r.gpu = nullptr;
    }
    ruleTextures_.clear();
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
    const TVPTextureFormat::e texFmt = cpuTex->GetFormat();
    const bool fmtOk =
        texFmt == TVPTextureFormat::RGBA || texFmt == TVPTextureFormat::RGB ||
        texFmt == TVPTextureFormat::Gray;
    if (!fmtOk)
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
        const uint64_t ct0 = NowUs();
        e->gpu = backend_->CreateTexture(w, h);
        prof_.targetMs += (double)(NowUs() - ct0) / 1000.0;
        e->width = w;
        e->height = h;
        e->version = 0;
        if (!e->gpu)
            { g_gpuLayerFailLine.store(__LINE__, std::memory_order_relaxed); return nullptr; }
    }
    if (e->instanceId != inst || e->version != ver || ver == 0)
    {
        const uint64_t ut0 = NowUs();
        if (texFmt == TVPTextureFormat::RGBA)
        {
            const void* pixels = cpuTex->GetScanLineForRead(0);
            const int pitch = cpuTex->GetPitch();
            if (!pixels || pitch <= 0)
                { g_gpuLayerFailLine.store(__LINE__, std::memory_order_relaxed); return nullptr; }
            backend_->UpdateTexture(e->gpu, (const uint8_t*)pixels, w, h, pitch);
        }
        else
        {
            // Gray / RGB 源：一次性展开成 RGBA8 上传（结果进同一 GPU 纹理缓存，
            // 只在内容版本变化时做；不再整帧回退 CPU 合成）
            const int sb = (texFmt == TVPTextureFormat::RGB) ? 3 : 1;
            std::vector<uint8_t> rgba((size_t)w * (size_t)h * 4);
            for (int y = 0; y < h; ++y)
            {
                const uint8_t* line = (const uint8_t*)cpuTex->GetScanLineForRead((tjs_uint)y);
                if (!line)
                    { g_gpuLayerFailLine.store(__LINE__, std::memory_order_relaxed); return nullptr; }
                uint8_t* dst = rgba.data() + (size_t)y * (size_t)w * 4;
                if (sb == 1)
                {
                    for (int x = 0; x < w; ++x)
                    {
                        const uint8_t g = line[x];
                        dst[x * 4 + 0] = g;
                        dst[x * 4 + 1] = g;
                        dst[x * 4 + 2] = g;
                        dst[x * 4 + 3] = 255;
                    }
                }
                else
                {
                    for (int x = 0; x < w; ++x)
                    {
                        dst[x * 4 + 0] = line[x * 3 + 0];
                        dst[x * 4 + 1] = line[x * 3 + 1];
                        dst[x * 4 + 2] = line[x * 3 + 2];
                        dst[x * 4 + 3] = 255;
                    }
                }
            }
            backend_->UpdateTexture(e->gpu, rgba.data(), w, h, w * 4);
        }
        prof_.uploadMs += (double)(NowUs() - ut0) / 1000.0;
        prof_.uploads++;
        prof_.uploadBytes += (uint64_t)w * (uint64_t)h * 4ull;
        e->instanceId = inst;
        e->version = ver;
    }
    e->lastFrame = frameId_;
    return e->gpu;
}

void* tTVPGPULayerCompositor::EnsureRuleTexture(iTVPScanLineProvider* rule, int w, int h)
{
    if (!rule || !backend_ || w <= 0 || h <= 0)
        return nullptr;
    for (auto& r : ruleTextures_)
    {
        if (r.src == rule && r.width == w && r.height == h && r.gpu &&
            frameId_ - r.lastFrame <= 4)
        {
            r.lastFrame = frameId_;
            return r.gpu;
        }
    }
    tjs_int rbpp = 0, rpitch = 0;
    if (TJS_FAILED(rule->GetPixelFormat(&rbpp)) || rbpp != 8 ||
        TJS_FAILED(rule->GetPitchBytes(&rpitch)) || rpitch < w)
        return nullptr;

    void* gpu = nullptr;
    for (auto& r : ruleTextures_)
    {
        if (r.width == w && r.height == h && r.gpu)
        {
            gpu = r.gpu;
            break;
        }
    }
    const bool created = (gpu == nullptr);
    if (created)
        gpu = backend_->CreateTexture(w, h);
    if (!gpu)
        return nullptr;

    std::vector<uint8_t> rgba((size_t)w * (size_t)h * 4);
    for (int y = 0; y < h; ++y)
    {
        const void* line = nullptr;
        if (TJS_FAILED(rule->GetScanLine(y, &line)) || !line)
        {
            if (created)
                backend_->DestroyTexture(gpu);
            return nullptr;
        }
        const uint8_t* src8 = (const uint8_t*)line;
        uint8_t* dst = rgba.data() + (size_t)y * (size_t)w * 4;
        for (int x = 0; x < w; ++x)
        {
            dst[x * 4 + 0] = src8[x]; // R = rule 值（shader 读 .r * 255）
            dst[x * 4 + 1] = src8[x];
            dst[x * 4 + 2] = src8[x];
            dst[x * 4 + 3] = 255;
        }
    }
    backend_->UpdateTexture(gpu, rgba.data(), w, h, w * 4);
    RuleTex rt;
    rt.src = rule;
    rt.width = w;
    rt.height = h;
    rt.gpu = gpu;
    rt.lastFrame = frameId_;
    ruleTextures_.push_back(rt);
    return gpu;
}

bool tTVPGPULayerCompositor::DrawScrollMix(void* g1, void* g2, int gtw, int gth,
                                            const tTVPGpuTransDesc& td)
{
    // scroll：与 tTVPScrollDivisibleData::Blend 同一套平移/优先级矩形计算。
    // 目标为层大小 (gtw,gth) 的临时目标（调用方已 SetTarget 并清空为透明），
    // 两图各取交集矩形直接拷贝（两块区域经优先级裁切后不重叠）。
    // tTVPScrollTransFrom: 0=Left 1=Top 2=Right 3=Bottom
    // tTVPScrollTransStay: 0=NoStay 1=StayDest(src2 优先) 2=StaySrc(src1 优先)
    const tjs_int phase = td.Phase;
    const tjs_int from = td.From, stay = td.Stay;
    tjs_int src1left = 0, src1top = 0, src2left = 0, src2top = 0;
    switch (from)
    {
        case 0:
            if (stay == 0) { src1left = phase; src2left = phase - gtw; }
            else if (stay == 1) { src2left = phase - gtw; }
            else { src1left = phase; }
            break;
        case 1:
            if (stay == 0) { src1top = phase; src2top = phase - gth; }
            else if (stay == 1) { src2top = phase - gth; }
            else { src1top = phase; }
            break;
        case 2:
            if (stay == 0) { src1left = -phase; src2left = gtw - phase; }
            else if (stay == 1) { src2left = gtw - phase; }
            else { src1left = -phase; }
            break;
        default:
            if (stay == 0) { src1top = -phase; src2top = gth - phase; }
            else if (stay == 1) { src2top = gth - phase; }
            else { src1top = -phase; }
            break;
    }
    tjs_int r1l = src1left, r1t = src1top, r1r = gtw + src1left, r1b = gth + src1top;
    tjs_int r2l = src2left, r2t = src2top, r2r = gtw + src2left, r2b = gth + src2top;
    if (stay == 1)
    {
        if (from == 0 || from == 2)
        {
            if (r2r >= r1l && r2r < r1r) r1l = r2r;
            if (r2l >= r1l && r2l < r1r) r1r = r2l;
        }
        else
        {
            if (r2b >= r1t && r2b < r1b) r1t = r2b;
            if (r2t >= r1t && r2t < r1b) r1b = r2t;
        }
    }
    else if (stay == 2)
    {
        if (from == 0 || from == 2)
        {
            if (r1r >= r2l && r1r < r2r) r2l = r1r;
            if (r1l >= r2l && r1l < r2r) r2r = r1l;
        }
        else
        {
            if (r1b >= r2t && r1b < r2b) r2t = r1b;
            if (r1t >= r2t && r1t < r2b) r2b = r1t;
        }
    }
    auto scrollBlit = [&](void* g, tjs_int rl, tjs_int rt, tjs_int rr, tjs_int rb, tjs_int offx,
                          tjs_int offy) -> bool {
        const tjs_int il = std::max<tjs_int>(rl, 0);
        const tjs_int it = std::max<tjs_int>(rt, 0);
        const tjs_int ir = std::min<tjs_int>(rr, gtw);
        const tjs_int ib = std::min<tjs_int>(rb, gth);
        if (il >= ir || it >= ib)
            return true;
        const tjs_int sx = il - offx, sy = it - offy;
        const tjs_int sw = ir - il, sh = ib - it;
        if (sx < 0 || sy < 0 || sx + sw > gtw || sy + sh > gth)
            return false;
        backend_->SetBlend(Backend::BM_COPY, 1.0f, nullptr, nullptr);
        backend_->DrawRect(g, (float)il, (float)it, (float)sw, (float)sh, (float)sx / (float)gtw,
                           (float)sy / (float)gth, (float)(sx + sw) / (float)gtw,
                           (float)(sy + sh) / (float)gth);
        return true;
    };
    return scrollBlit(g1, r1l, r1t, r1r, r1b, src1left, src1top) &&
           scrollBlit(g2, r2l, r2t, r2r, r2b, src2left, src2top);
}

// TransWithChildren 整树转场（GPU）：
//   1. 自身子树 → t1 ；TransSrc 子树 → t2（临时目标，相对各自 Rect 原点）
//   2. crossfade / scroll / universal 在 GPU 上混合到 tm
//   3. tm 结果按本节点 DisplayType/Opacity 叠加回父目标
bool tTVPGPULayerCompositor::RenderTreeTransition(tTJSNI_BaseLayer* node, int ox, int oy,
                                                  int bw, int bh, const tTVPRect& clip,
                                                  const Ctx& ctx)
{
    if (!node || !node->DivisibleTransHandler || !node->TransSrc || bw <= 0 || bh <= 0 ||
        !backend_)
        return GpuFail(__LINE__);
    const auto* gpuProv = dynamic_cast<const iTVPGpuTransProvider*>(node->DivisibleTransHandler);
    tTVPGpuTransDesc td;
    if (!gpuProv || !gpuProv->GetGpuTransDesc(&td) ||
        (td.Kind != gttCrossFade && td.Kind != gttScroll && td.Kind != gttUniversal))
        return GpuFail(__LINE__);

    GroupTarget* t1 = AcquireGroupTarget(bw, bh);
    GroupTarget* t2 = AcquireGroupTarget(bw, bh);
    GroupTarget* tm = AcquireGroupTarget(bw, bh);
    if (!t1 || !t2 || !tm)
        return GpuFail(__LINE__);

    const tTVPRect subClip(0, 0, bw, bh);
    Ctx c1;
    c1.target = t1->handle;
    c1.ox = 0;
    c1.oy = 0;
    c1.targetW = bw;
    c1.targetH = bh;
    c1.premul = false;
    c1.insideAlphaGroup = false;
    c1.depth = ctx.depth + 1;

    backend_->SetTarget(t1->handle);
    backend_->ClearTarget(true);
    skipTransNode_ = node; // 渲染自身子树时不再把本节点当转场入口
    const bool ok1 = RenderNode(node, -node->Rect.left, -node->Rect.top, subClip, c1, false);
    skipTransNode_ = nullptr;
    if (!ok1)
        return GpuFail(__LINE__);

    Ctx c2 = c1;
    c2.target = t2->handle;
    backend_->SetTarget(t2->handle);
    backend_->ClearTarget(true);
    // 源层（被换下的子树）按"整树根"渲染：跳过其自身 Visible/Opacity==0 检查
    const bool ok2 = RenderNode(node->TransSrc, -node->TransSrc->Rect.left,
                                -node->TransSrc->Rect.top, subClip, c2, true);
    if (!ok2)
        return GpuFail(__LINE__);

    void* g1 = backend_->GetTargetTexture(t1->handle);
    void* g2 = backend_->GetTargetTexture(t2->handle);
    if (!g1 || !g2)
        return GpuFail(__LINE__);

    backend_->SetTarget(tm->handle);
    backend_->ClearTarget(true);
    bool mixed = false;
    if (td.Kind == gttCrossFade)
    {
        const float phase = td.Phase >= td.PhaseMax ? 1.0f : (float)td.Phase / 256.0f;
        mixed = backend_->DrawCrossFade(g1, g2, 0.0f, 0.0f, (float)bw, (float)bh, 0.0f, 0.0f,
                                        1.0f, 1.0f, phase);
    }
    else if (td.Kind == gttScroll)
    {
        mixed = DrawScrollMix(g1, g2, bw, bh, td);
    }
    else if (td.Kind == gttUniversal && td.Rule)
    {
        void* rgpu = EnsureRuleTexture(td.Rule, bw, bh);
        if (rgpu)
            mixed = backend_->DrawUniversal(g1, g2, rgpu, 0.0f, 0.0f, (float)bw, (float)bh,
                                            0.0f, 0.0f, 1.0f, 1.0f, (float)td.Phase,
                                            (float)td.Vague);
    }
    backend_->SetTarget(ctx.target);
    if (!mixed)
        return GpuFail(__LINE__);

    void* resTex = backend_->GetTargetTexture(tm->handle);
    if (!resTex)
        return GpuFail(__LINE__);
    tTVPRect dst(ox, oy, ox + bw, oy + bh);
    tTVPRect tgt(ctx.ox, ctx.oy, ctx.ox + ctx.targetW, ctx.oy + ctx.targetH);
    tTVPRect vis = IntersectRect(IntersectRect(clip, dst), tgt);
    if (IsEmpty(vis))
        return true;

    int opa = (int)node->Opacity;
    if (opa < 0)
        opa = 0;
    if (opa > 255)
        opa = 255;
    const int type = (int)node->DisplayType;
    int mode = Backend::BM_ALPHA;
    float drawOpacity = (float)opa / 255.0f;
    switch (type)
    {
        case (int)ltOpaque:
            if (opa == 255)
            {
                mode = ctx.premul ? Backend::BM_PREMUL_OPAQUE : Backend::BM_COPY;
                drawOpacity = 1.0f;
            }
            else
            {
                mode = ctx.premul ? Backend::BM_PREMUL_OPAQUE : Backend::BM_CONSTALPHA;
            }
            break;
        case (int)ltAlpha:
            mode = ctx.premul ? Backend::BM_PREMUL_ALPHA : Backend::BM_ALPHA;
            break;
        case (int)ltAddAlpha:
            mode = Backend::BM_PREMUL_OVER;
            break;
        default:
            if (ctx.premul || ctx.insideAlphaGroup)
                return GpuFail(__LINE__);
            if (type == (int)ltAdditive)
                mode = Backend::BM_ADD_RM;
            else if (type == (int)ltSubtractive)
                mode = Backend::BM_SUB;
            else if (type == (int)ltMultiplicative)
                mode = Backend::BM_MUL_RM;
            else
                return GpuFail(__LINE__);
            break;
    }
    backend_->SetBlend(mode, Clamp01(drawOpacity), nullptr, nullptr);
    backend_->DrawRect(resTex, (float)(vis.left - ctx.ox), (float)(vis.top - ctx.oy),
                       (float)vis.get_width(), (float)vis.get_height(),
                       (float)(vis.left - ox) / (float)bw, (float)(vis.top - oy) / (float)bh,
                       (float)(vis.right - ox) / (float)bw, (float)(vis.bottom - oy) / (float)bh);
    prof_.gpuTransLayers++;
    return true;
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
        // GPU 转场：内置 crossfade / scroll handler 实现 iTVPGpuTransProvider，
        // 直接在 GPU 上产出整层转场结果，不再 CPU 逐像素算完整层
        // （DoDivisibleTransition）+ 整张 UpdateTexture 上传。
        //   - crossfade : vk2d_trans.frag 双纹理按 phase 线性混合
        //   - scroll    : 两张源图按 from/stay 平移，拆成互不重叠矩形用 BM_COPY 拼接
        // 其他 handler（universal/插件）暂沿用下面的 CPU 路径。
        bool gpuTransDone = false;
        if (node->TransSrc && node->TransSrc->MainImage && node->DivisibleTransHandler)
        {
            const auto* gpuProv =
                dynamic_cast<const iTVPGpuTransProvider*>(node->DivisibleTransHandler);
            tTVPGpuTransDesc td;
            if (gpuProv && gpuProv->GetGpuTransDesc(&td) &&
                (td.Kind == gttCrossFade || td.Kind == gttScroll || td.Kind == gttUniversal))
            {
                iTVPTexture2D* t1 = bmp->GetTexture();
                iTVPTexture2D* t2 = node->TransSrc->MainImage->GetTexture();
                const int gtw = t1 ? (int)t1->GetWidth() : 0;
                const int gth = t1 ? (int)t1->GetHeight() : 0;
                if (t1 && t2 && gtw > 0 && gth > 0 && (int)t2->GetWidth() == gtw &&
                    (int)t2->GetHeight() == gth)
                {
                    void* g1 = EnsureSourceTexture(t1);
                    void* g2 = EnsureSourceTexture(t2);
                    GroupTarget* tgtTmp = (g1 && g2) ? AcquireGroupTarget(gtw, gth) : nullptr;
                    if (g1 && g2 && tgtTmp)
                    {
                        backend_->SetTarget(tgtTmp->handle);
                        backend_->ClearTarget(true);
                        bool mixed = false;
                        if (td.Kind == gttCrossFade)
                        {
                            // CPU 公式：src1 + ((src2 - src1) * phaseByte >> 8)，
                            // phaseByte = Phase（0..PhaseMax=255）；到 PhaseMax 时整图取 src2。
                            const float phase =
                                td.Phase >= td.PhaseMax ? 1.0f : (float)td.Phase / 256.0f;
                            mixed = backend_->DrawCrossFade(g1, g2, 0.0f, 0.0f, (float)gtw,
                                                            (float)gth, 0.0f, 0.0f, 1.0f, 1.0f,
                                                            phase);
                        }
                        else if (td.Kind == gttScroll)
                        {
                            mixed = DrawScrollMix(g1, g2, gtw, gth, td);
                        }
                        else if (td.Kind == gttUniversal && td.Rule)
                        {
                            // universal：rule 图（8bpp）+ phase/vague 羽化在 GPU 混合，
                            // 对应 CPU 的 TVPInitUnivTransBlendTable + TVPUnivTransBlend。
                            void* rgpu = EnsureRuleTexture(td.Rule, gtw, gth);
                            if (rgpu)
                                mixed = backend_->DrawUniversal(
                                    g1, g2, rgpu, 0.0f, 0.0f, (float)gtw, (float)gth,
                                    0.0f, 0.0f, 1.0f, 1.0f, (float)td.Phase, (float)td.Vague);
                        }
                        backend_->SetTarget(ctx.target);
                        if (mixed)
                        {
                            // 转场结果作为本层图像，下面统一按本层 blend/opacity 画到目标
                            gpu = backend_->GetTargetTexture(tgtTmp->handle);
                            iw = gtw;
                            ih = gth;
                            useGpuSource = false;
                            gpuTransDone = true;
                            prof_.gpuTransLayers++;
                        }
                    }
                }
            }
        }
        if (!gpuTransDone)
        {
            // 叶子层可分割转场（CPU 路径：universal/scroll/无 GPU 后端/插件 handler）：
            // 在 CPU 上按当前进度计算该图层的转场结果，再上传成普通 GPU 纹理参与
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
            const uint64_t tt0 = NowUs();
            tTVPRect sr(0, 0, tw, th);
            transScratch_->Fill(sr, 0);
            node->DoDivisibleTransition(transScratch_, 0, 0, sr);
            backend_->UpdateTexture(tt->gpu,
                                    (const uint8_t*)transScratch_->GetScanLine(0),
                                    tw, th, transScratch_->GetPitchBytes());
            prof_.transMs += (double)(NowUs() - tt0) / 1000.0;
            prof_.transLayers++;
            gpu = tt->gpu;
            iw = tw;
            ih = th;
            useGpuSource = false;
        }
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

    // 边界夹取：vis 已与 bounds 求交，正常不会越界；极端取整/负尺寸时夹取到
    // 源范围内，不再为此整帧回退 CPU（原 GpuFail）。
    const int sx0 = std::max(vis.left - imgX, 0);
    const int sy0 = std::max(vis.top - imgY, 0);
    const int sx1 = std::min(vis.right - imgX, iw);
    const int sy1 = std::min(vis.bottom - imgY, ih);
    if (sx0 >= sx1 || sy0 >= sy1)
        return true;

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

    {
        const uint64_t dt0 = NowUs();
        backend_->SetBlend(blendMode, Clamp01(opacity), nullptr, nullptr);
        backend_->DrawRect(gpu, (float)(vis.left - ctx.ox), (float)(vis.top - ctx.oy),
                           (float)vis.get_width(), (float)vis.get_height(), u0, v0, u1, v1);
        prof_.drawMs += (double)(NowUs() - dt0) / 1000.0;
        prof_.images++;
    }
    return true;
}

void tTVPGPULayerCompositor::DrawSolidRect(const tTVPRect& rectCanvas,
                                           uint32_t colorBytes,
                                           const Ctx& ctx,
                                           int mode,
                                           float opacity)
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
    {
        const uint64_t dt0 = NowUs();
        backend_->SetBlend(mode, Clamp01(opacity), col, nullptr);
        backend_->DrawRect(dummyTex_, (float)(r.left - ctx.ox), (float)(r.top - ctx.oy),
                           (float)r.get_width(), (float)r.get_height());
        prof_.drawMs += (double)(NowUs() - dt0) / 1000.0;
    }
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
    const uint64_t gt0 = NowUs();
    void* handle = backend_->CreateTarget(w, h);
    prof_.targetMs += (double)(NowUs() - gt0) / 1000.0;
    prof_.newTargets++;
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
    prof_.nodes++;
    if (!isRoot)
    {
        if (!node->Visible || node->Opacity == 0)
            return true;
    }
    if (node->InTransition && !node->TransWithChildren)
    {
        // 无子层的 divisible 转场在 DrawImage 内 GPU 混合（crossfade/scroll/universal）；
        // 无位图或非 divisible 的仍交给 CPU 完整路径。
        if (!node->DivisibleTransHandler || !node->MainImage)
            return GpuFail(__LINE__);
    }

    const int ox = parentOriginX + node->Rect.left;
    const int oy = parentOriginY + node->Rect.top;
    const int bw = node->Rect.get_width();
    const int bh = node->Rect.get_height();
    if (bw <= 0 || bh <= 0)
        return true;

    tTVPRect layerBounds(ox, oy, ox + bw, oy + bh);
    // 目标画布限制用 ctx 的目标尺寸（主目标=主画布；子树目标=临时目标）；
    // 之前固定用主画布会把渲染到较小临时目标的子树误裁到主画布范围。
    const int cw = ctx.targetW > 0 ? ctx.targetW : canvasW_;
    const int ch = ctx.targetH > 0 ? ctx.targetH : canvasH_;
    tTVPRect canvas(0, 0, cw, ch);
    tTVPRect clip = IntersectRect(IntersectRect(parentClip, layerBounds), canvas);
    if (IsEmpty(clip))
        return true;

    // 带子层的整树转场（KAG transWithChildren）：GPU 上先把自身/源层两棵子树
    // 分别渲染到临时目标，再复用 crossfade/scroll/universal 混合后整体叠加。
    if (node->InTransition && node->TransWithChildren && node != skipTransNode_)
        return RenderTreeTransition(node, ox, oy, bw, bh, clip, ctx);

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
            // 半透明 ltOpaque：
            //   - 无位图纯色（无子层）：纯色 + opacity 直接画（原来 GpuFail）
            //   - 有位图（可带子层）：与 ltAlpha 组同一路径——先画到预乘组目标，
            //     再整组按 opa/255 预乘合成回父目标（原来带子层直接 GpuFail）
            if (!node->MainImage && !hasSeenChild)
            {
                DrawSolidRect(clip, node->NeutralColor, ctx,
                              ctx.premul ? Backend::BM_PREMUL_ALPHA : Backend::BM_ALPHA,
                              (float)opa / 255.0f);
                return true;
            }
            if (node->MainImage)
            {
                if (ctx.depth >= 16)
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
                if (!DrawImage(node, ox, oy, clip, gctx, Backend::BM_PREMUL_OPAQUE, 1.0f))
                    return false;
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
                {
                    const uint64_t dt0 = NowUs();
                    backend_->SetTarget(ctx.target);
                    backend_->SetBlend(Backend::BM_PREMUL_OVER, (float)opa / 255.0f, nullptr,
                                       nullptr);
                    backend_->DrawRect(groupTex, (float)(clip.left - ctx.ox),
                                       (float)(clip.top - ctx.oy), (float)gw, (float)gh, 0.0f,
                                       0.0f, (float)gw / (float)gt->width,
                                       (float)gh / (float)gt->height);
                    prof_.drawMs += (double)(NowUs() - dt0) / 1000.0;
                }
                return true;
            }
            // 无位图但带子层的半透明 ltOpaque 仍回退（少见）
            return GpuFail(__LINE__);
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
                if (ctx.depth >= 16)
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
                {
                    const uint64_t dt0 = NowUs();
                    backend_->SetTarget(ctx.target);
                    backend_->SetBlend(Backend::BM_PREMUL_OVER, (float)opa / 255.0f, nullptr,
                                       nullptr);
                    backend_->DrawRect(groupTex, (float)(clip.left - ctx.ox),
                                       (float)(clip.top - ctx.oy), (float)gw, (float)gh, 0.0f, 0.0f,
                                       (float)gw / (float)gt->width,
                                       (float)gh / (float)gt->height);
                    prof_.drawMs += (double)(NowUs() - dt0) / 1000.0;
                }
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
            // 加法/减法/乘法等混合类型：叶子直接画到目标；带子层（或位于 alpha
            // 组内）时先把整棵子树渲染到独立临时目标，再整体按该混合模式画回
            // 父目标（原来这两种情况直接 GpuFail 整帧回退 CPU）。
            if (!node->MainImage && !hasSeenChild)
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
            if (!hasSeenChild)
            {
                if (!node->MainImage)
                    return true;
                return DrawImage(node, ox, oy, clip, ctx, mode, (float)opa / 255.0f);
            }
            if (ctx.depth >= 16)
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
            gctx.premul = false;
            gctx.insideAlphaGroup = false;
            gctx.depth = ctx.depth + 1;
            if (node->MainImage)
            {
                if (!DrawImage(node, ox, oy, clip, gctx, mode, 1.0f))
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
            {
                const uint64_t dt0 = NowUs();
                backend_->SetTarget(ctx.target);
                backend_->SetBlend(mode, Clamp01((float)opa / 255.0f), nullptr, nullptr);
                backend_->DrawRect(groupTex, (float)(clip.left - ctx.ox),
                                   (float)(clip.top - ctx.oy), (float)gw, (float)gh, 0.0f, 0.0f,
                                   (float)gw / (float)gt->width,
                                   (float)gh / (float)gt->height);
                prof_.drawMs += (double)(NowUs() - dt0) / 1000.0;
            }
            return true;
        }
    }
}

bool tTVPGPULayerCompositor::Render(tTJSNI_BaseLayer* primary, int width, int height)
{
    // 标记"GPU 合成中"：让 tjsNativeLayer::BeforeCompletion 跳过 CPU 转场才需要的
    // 整树 Complete() 快照（TransWithChildren + tutDivisible 的 Src1/Src2Bmp）。
    struct GpuCompositingScope
    {
        bool prev;
        GpuCompositingScope() : prev(s_gpuLayerCompositing) { s_gpuLayerCompositing = true; }
        ~GpuCompositingScope() { s_gpuLayerCompositing = prev; }
    } gpuScope_;
    const uint64_t rStart = NowUs();
    prof_ = RenderProf();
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
        const uint64_t ct0 = NowUs();
        compositeTarget_ = backend_->CreateTarget(width, height);
        prof_.targetMs += (double)(NowUs() - ct0) / 1000.0;
        prof_.newTargets++;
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
    const bool renderOk = RenderNode(primary, 0, 0, canvas, rootCtx, true);
    prof_.totalMs = (double)(NowUs() - rStart) / 1000.0;
    if (prof_.totalMs >= 100.0)
    {
        std::fprintf(stderr,
                     "[GPUCOMP] total=%.1fms upload=%.1fms(%d张,%.1fMB) trans=%.1fms(%d层) "
                     "draw=%.1fms target=%.1fms(%d) nodes=%d imgs=%d gputrans=%d ok=%d\n",
                     prof_.totalMs, prof_.uploadMs, prof_.uploads,
                     (double)prof_.uploadBytes / (1024.0 * 1024.0), prof_.transMs,
                     prof_.transLayers, prof_.drawMs, prof_.targetMs, prof_.newTargets,
                     prof_.nodes, prof_.images, prof_.gpuTransLayers, (int)renderOk);
    }
    if (!renderOk)
    {
        // 不覆盖内部具体的失败行号（RenderNode 内已通过 GpuFail 记录）
        std::fprintf(stderr,
                     "[GPUFALL] render line=%d type=%d opa=%d img=%d child=%d premul=%d depth=%d\n",
                     g_gpuLayerFailLine.load(), g_failType.load(), g_failOpa.load(),
                     g_failImg.load(), g_failChildren.load(), g_failPremul.load(),
                     g_failDepth.load());
        rendered_ = false;
        return false;
    }
    rendered_ = true;
    TrimSourceCache();
    return true;
}
