// Live2D (Cubism) 在 krkrsdl3 里的 GL 上下文桥。
// 引擎默认后端可能是 Vulkan/software（没有当前 GL 上下文），此时插件建立并切换
// 自己的 EGL surfaceless ES3 上下文；GL 后端则复用引擎上下文。
#pragma once
#include <cstddef>

namespace Live2DGL
{
// 进入插件 GL 作用域（可嵌套）。失败返回 false，此时不应调用 GL。
bool Enter();
void Leave();

// 引擎当前是否为 GL 后端（opengl/gles3/gles2）；以及重新切回插件 EGL 上下文。
bool EngineIsGLBackend();
void MakeOwnContextCurrent();

// 需要在插件入口包裹 GL 调用时使用的 RAII 包装。
class Scope
{
public:
    Scope() : ok_(Enter()) {}
    ~Scope() { if (ok_) Leave(); }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;
    bool ok() const { return ok_; }

private:
    bool ok_;
};
} // namespace Live2DGL

// 把 GL FBO（RGBA8 自下而上）读回并上传到 krkrsdl3 的普通 Layer（MainImage，
// BGRA 自上而下；Layer 的 Update() 走引擎自身 GL/Vulkan/SW 上传路径）。
// layerObj 必须是 Layer 对象（TJS 对象）；返回 true 表示已成功写入。
bool Live2DCopyFBOToTjsLayer(unsigned int fbo, int srcW, int srcH, void *layerObj);

// KTX/PNG 纹理加载（返回当前 GL 上下文里的 GL 纹理 id；失败返回 0）。
extern "C" unsigned int LoadKtxTexture(const unsigned char *data, std::size_t dataSize);
extern "C" unsigned int LoadPngTexture(const unsigned char *data, std::size_t dataSize);
