#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "TVPCompositor.h"

//---------------------------------------------------------------------------
// OpenGL / OpenGL ES 渲染后端（合并实现）
//
// 一个类同时承担两个角色（同一接口内，见 RenderBackend.h）：
//   - 窗口贴图合成（上屏）。窗口贴图与一般贴图是
//     同一套 GL 纹理实现（CreateWindowTexture == CreateTexture 等）。
//   - 2D 网格渲染：一般贴图 + 离屏网格绘制（FBO 目标/蒙版/混合），
//     由 emoteplayer 的 GL 渲染路径迁移而来（shader/FBO/蒙版语义保持一致）。
//
// 运行时支持三种配置（同一份代码，shader 与 GL 入口按 krkr_gl_profile() 选择）：
//   "opengl" : 桌面 OpenGL Core（3.3 / 3.1 / 3.0 自动降级，GLSL 330 core / 140 / 130）
//   "gles3"  : OpenGL ES 3.0（#version 300 es）
//   "gles2"  : OpenGL ES 2.0（#version 100，VAO 走 OES_vertex_array_object）
// 要求：所有调用发生前，平台入口必须已经创建并 MakeCurrent 了 GL 上下文，
// 并已调用 krkrsdl3::krkr_gl_load(profile)。
// 呈现（EndFrame）通过平台钩子 TVPSwapBuffersBackend() 完成。
//---------------------------------------------------------------------------
namespace krkrsdl3
{
class GLRenderBackend : public iTVPRenderBackend
{
public:
    explicit GLRenderBackend(const char* name = "opengl") : name_(name) {}
    ~GLRenderBackend() override;

    const char* GetName() const override { return name_.c_str(); }
    bool IsHardware() const override { return true; }

    // ---- 窗口贴图合成（iTVPRenderBackend）----
    void BeginFrame(int winWidth, int winHeight) override;
    void EndFrame() override;
    void* CreateWindowTexture(int width, int height) override;
    void UpdateWindowTexture(void* handle, const uint8_t* buff, int width, int height, int pitch) override;
    void DestroyWindowTexture(void* handle) override;
    void DrawWindowTexture(void* handle, float posX, float posY, float width, float height) override;
    void FetchInfo() override;

    // ---- 2D 网格渲染（一般贴图 + 离屏网格绘制）----
    void* CreateTarget(int width, int height) override;
    void DestroyTarget(void* target) override;
    void SetTarget(void* target) override;
    void ClearTarget(bool clearColor) override;
    uint8_t* LockTarget(void* target, int& pitch) override;
    void UnlockTarget(void* target) override;
    void* GetTargetTexture(void* target) override;
    void UpdateTargetTexture(void* target, const uint8_t* pixels, int width, int height, int pitch) override;
    void* CreateTexture(int width, int height) override;
    void UpdateTexture(void* texture, const uint8_t* pixels, int width, int height, int pitch) override;
    void UploadTextureRect(void* texture, int x, int y, int width, int height,
                           const uint8_t* pixels, int pitch) override;
    void DestroyTexture(void* texture) override;
    uint8_t* LockTexture(void* texture, int& pitch) override;
    void SetMask(void* maskTarget) override;
    void SetBlend(int mode, float opacity, const float* uniformColor,
                  const float* colorModulation) override;
    void DrawMesh(const float* vertices,
                  int vertexCount,
                  const uint16_t* indices,
                  int indexCount,
                  void* texture,
                  float opacity,
                  const float* colorModulation = nullptr) override;
    void DrawRect(void* texture,
                  float x,
                  float y,
                  float w,
                  float h,
                  float u0,
                  float v0,
                  float u1,
                  float v1) override;

    // 批绘制：同一 texture/混合状态下整批上传 + 单次 glDrawElements。
    // 基类默认实现是逐 quad 转调 DrawMesh，每个 quad 都要重设一遍
    // VBO/IBO/uniform/program —— CPU 侧 GL 调用量是 quad 数的十倍以上。
    void DrawQuads(void* texture,
                   const float* vertices,
                   int quadCount,
                   const uint16_t* indices = nullptr,
                   int indexCount = 0) override;

    // ---- 覆盖层（FPS 数字 / 虚拟光标）----
    // 统一由后端绘制后，GL 路径的虚拟光标也能用 default.cur 位图，
    // 而不是原来 glScissor+glClear 拼出来的十字线。
    void OverlayRect(float x, float y, float w, float h,
                     float r, float g, float b, float a) override;
    void* OverlayImageCreate(const uint8_t* rgba, int w, int h) override;
    void OverlayImageDraw(void* handle, float x, float y, float w, float h) override;

private:
    // 覆盖层：独立的 program/VAO/VBO，只画到默认 framebuffer。
    // 不复用 mesh 管线是为了不污染 currentTarget_/enableColor_ 等成员状态
    // （覆盖层在帧末追加，下一帧的状态由 DrawDevice 重新 SetBlend 决定，
    // 但中间可能有别处读这些成员）。
    bool EnsureOverlayProgram();
    void DrawOverlayQuad(unsigned int texId, float x, float y, float w, float h,
                         float r, float g, float b, float a);
    unsigned int overlayProgram_ = 0, overlayVao_ = 0, overlayVbo_ = 0, overlayIbo_ = 0;
    int locOvTexture_ = -1, locOvTint_ = -1;
    unsigned int overlayWhiteTex_ = 0;

    std::string name_;
    // ES2 上传子矩形时没有 GL_UNPACK_ROW_LENGTH：pitch 不紧密时暂存用
    std::vector<uint8_t> uploadScratch_;
    void UploadSubImage(int x, int y, int w, int h, const uint8_t* pixels, int pitch);
    bool TexturesUseMipmap() const;

    // ---- 贴图（窗口贴图与一般贴图共用同一实现）----
    struct Texture
    {
        unsigned int id = 0;
        int width = 0, height = 0;
        std::vector<uint8_t> readback; // LockTexture 回读一般贴图用
    };
    Texture* FindTexture(void* handle) const;
    unsigned int readbackFbo_ = 0; // LockTexture 回读一般贴图用的临时 FBO

    // 窗口合成资源
    bool EnsureResources(); // 惰性创建 shader program / VAO / VBO / EBO

    unsigned int program = 0, vao = 0, vbo = 0, ebo = 0;
    int locTexture = -1;
    int locWindowSize = -1;
    int locPosition = -1;
    int locSize = -1;
    int viewportW = 0, viewportH = 0;

    // 2D 网格资源
    struct Target
    {
        unsigned int fbo = 0;
        unsigned int colorTex = 0;
        unsigned int depthRbo = 0; // 深度用 renderbuffer（GL/ES3/ES2 核心都支持）
        int width = 0, height = 0;
        Texture* texture = nullptr; // 颜色纹理的采样包装（注册在 textures_ 中）
        std::vector<uint8_t> readback; // LockTarget 回读缓冲
    };
    Target* FindTarget(void* handle) const;

    bool EnsureMeshProgram();
    bool EnsureLayerProgram(); // 矩形/RM 路径 shader（软件 bm* 语义）
    void applyEmoteBlend(int mode, const float* uniformColor);
    void applyRMBlend(int method, float opacity, const float* uniformColor);

    unsigned int program_ = 0, vao_ = 0, vbo_ = 0, ibo_ = 0;
    size_t vboSize_ = 0, iboSize_ = 0;
    std::vector<uint16_t> quadIdxScratch_; // DrawQuads 展开索引的复用缓冲
    int locTexture_ = -1, locMask_ = -1, locEnableMask_ = -1, locEnableColor_ = -1;
    int locOpa_ = -1, locUniformColor_ = -1, locColorModulation_ = -1, locViewportSize_ = -1;

    // Layer 合成资源
    unsigned int programLayer_ = 0;
    int locLayerTexture_ = -1, locLayerMethod_ = -1, locLayerOpa_ = -1, locLayerUniformColor_ = -1;

    Target* currentTarget_ = nullptr;
    Target* maskTarget_ = nullptr; // 当前蒙版
    int blendMode_ = 0;
    bool skipDraw_ = false;
    bool enableColor_ = false;
    float uniformColor_[4] = {0, 0, 0, 0};
    int layerMethod_ = 0;     // LayerBlendMethod
    float layerOpa_ = 1.0f;   // 0..1
    float layerUniformColor_[4] = {0, 0, 0, 0};
    std::vector<Target*> targets_;
    std::vector<Texture*> textures_;
};
} // namespace krkrsdl3
