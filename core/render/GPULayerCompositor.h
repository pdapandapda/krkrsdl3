#pragma once

#include <stdint.h>
#include <vector>

class tTJSNI_BaseLayer;
class iTVPTexture2D;
struct tTVPRect;
namespace krkrsdl3
{
class iTVPRenderBackend;
}

//---------------------------------------------------------------------------
// GPU 图层合成器（krkrsdl3）
//
// 把整棵 Layer 树直接合成到渲染后端的离屏 RenderTarget，再由 DrawDevice::Show
// 零拷贝呈现（PresentTexture(targetTexture)），跳过 CPU DrawBuffer 的逐层软件
// 混合。设计要点：
//   - 最终目标视为"不透明直通目标"，沿用后端既有 bm* Layer 混合语义；
//   - 带 children 且 Opacity<255 的 ltAlpha 组节点渲染到预乘 alpha 临时目标，
//     再以 BM_PREMUL_OVER 合成回父目标（正确按组应用透明度/累积 alpha）；
//   - 源图层位图按 (纹理 InstanceId, 内容版本) 惰性上传并缓存，静态图层只传一次；
//   - 遇到不支持的图层类型/活动转场/复杂组结构时返回 false，由调用方回退
//     原有 CPU 软件合成路径，保证兼容性优先。
//---------------------------------------------------------------------------
class tTVPGPULayerCompositor
{
public:
    tTVPGPULayerCompositor();
    ~tTVPGPULayerCompositor();

    // 尝试把 Primary 图层树合成到 GPU 目标（调用方需持有合成器锁）。
    // 成功返回 true，否则返回 false（调用方走 CPU 回退）。
    bool Render(tTJSNI_BaseLayer* primary, int width, int height);
    // 释放后端资源（目标/缓存贴图）
    void Release();

    bool HasFrame() const { return rendered_; }
    void* GetPresentTexture() const;
    int GetWidth() const { return canvasW_; }
    int GetHeight() const { return canvasH_; }

private:
    struct Ctx
    {
        void* target = nullptr;
        int ox = 0, oy = 0; // canvas 坐标 -> target 像素坐标平移
        int targetW = 0, targetH = 0;
        bool premul = false; // target 存预乘 alpha（离屏组目标）
        bool insideAlphaGroup = false;
        int depth = 0;
    };
    struct SourceTex
    {
        iTVPTexture2D* cpu = nullptr;
        uint64_t instanceId = 0;
        uint64_t version = 0;
        int width = 0, height = 0;
        void* gpu = nullptr;
        uint64_t lastFrame = 0;
    };
    struct GroupTarget
    {
        void* handle = nullptr;
        int width = 0, height = 0;
        uint64_t usedFrame = 0;
    };
    struct TransTex
    {
        tTJSNI_BaseLayer* node = nullptr;
        void* gpu = nullptr;
        int width = 0, height = 0;
    };

    bool RenderNode(tTJSNI_BaseLayer* node,
                    int parentOriginX,
                    int parentOriginY,
                    const tTVPRect& parentClip,
                    const Ctx& ctx,
                    bool isRoot);
    void* EnsureSourceTexture(iTVPTexture2D* cpuTex);
    bool DrawImage(tTJSNI_BaseLayer* node,
                   int originX,
                   int originY,
                   const tTVPRect& clip,
                   const Ctx& ctx,
                   int blendMode,
                   float opacity);
    void DrawSolidRect(const tTVPRect& rect, uint32_t colorBytes, const Ctx& ctx, int mode);
    GroupTarget* AcquireGroupTarget(int w, int h);

    void DestroyResources();
    void TrimSourceCache();

    krkrsdl3::iTVPRenderBackend* backend_ = nullptr;
    int canvasW_ = 0;
    int canvasH_ = 0;
    void* compositeTarget_ = nullptr;
    void* dummyTex_ = nullptr;
    std::vector<SourceTex> sources_;
    std::vector<GroupTarget*> groups_;
    std::vector<TransTex> transTextures_;
    // CPU 侧转场临时位图（仅用于叶子层 DivisibleTransition 计算，随后上传 GPU 纹理）
    class tTVPBaseTexture* transScratch_ = nullptr;
    uint64_t frameId_ = 0;
    bool rendered_ = false;
};
