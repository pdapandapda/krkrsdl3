// Live2D (Cubism) 在 krkrsdl3 里的 GL 上下文桥。
// 引擎默认后端可能是 Vulkan/software（没有当前 GL 上下文），此时插件建立并切换
// 自己的 EGL surfaceless ES3 上下文；GL 后端则复用引擎上下文。
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Live2DGL
{
// 进入插件 GL 作用域（可嵌套）。失败返回 false，此时不应调用 GL。
bool Enter();
void Leave();

// 引擎当前是否为 GL 后端（opengl/gles3/gles2）；以及重新切回插件 EGL 上下文。
bool EngineIsGLBackend();
void MakeOwnContextCurrent();
// 销毁插件自建的 EGL 上下文/display（退出阶段，所有 Live2D GL 使用结束后调用）
void Shutdown();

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

// 把 GL FBO（RGBA8 自下而上，RGBA 通道序）读回并上传到 krkrsdl3 的普通 Layer
// （MainImage，RGBA 自上而下；Layer 的 Update() 走引擎自身 GL/Vulkan/SW 上传路径）。

// 异步后台读回接口（主线程调用）：
// - Live2DPumpPreviousReadback：绘制上一帧前等待后台读回，并把上一帧结果写入图层/上传。
// - Live2DReadbackAfterDraw：当前帧绘制完成后提交异步读回（失败时同步读回并立即上传）。
// - Live2DFlushPendingReadback：销毁/重建 FBO 前等待后台任务结束并丢弃结果。
bool Live2DPumpPreviousReadback(void *layerObj);
// 非阻塞版：0=无任务，1=后台读回仍在进行（调用方应跳过本帧渲染/提交），
// 2=已取回并写入图层，3=读回失败（已消费任务）。
int Live2DTryPumpPreviousReadback(void *layerObj);
bool Live2DReadbackAfterDraw(unsigned int fbo, unsigned int tex, int w, int h, void *layerObj);
void Live2DFlushPendingReadback();
// 退出阶段：停止后台读回线程并销毁插件的 EGL 上下文/display（幂等）
void Live2DShutdown();

// GPU 直通路径（Vulkan 后端可用时）：创建后端导出的外部共享纹理并导入到
// 插件 GL 上下文，作为 Live2D 内部 FBO 的颜色纹理（无需 CPU 回读）。
// 返回可附加到 FBO 的 GL 纹理 id；不支持或失败返回 0（调用方回退到本地纹理）。
unsigned int Live2DCreateExternalFBOTexture(int width, int height);
// 解绑图层 GPU 源并释放外部 FBO 纹理及其后端纹理（FBO 销毁/重建前调用）。
void Live2DDestroyExternalFBOTexture();
// 外部 GL 即将写入共享纹理前调用（等待后端此前采样完成）。
void Live2DWaitExternalTextureIdle();

// 平台无关的 CPU 解码结果（Vulkan/GL 两条路径共用同一套 BC7/ETC2/PNG 解码）
struct Live2DDecodedTexture
{
    int width = 0;
    int height = 0;
    std::vector<std::vector<uint8_t>> mips; // RGBA8，自上而下
};
bool Live2DDecodeKtxRGBA(const uint8_t *data, std::size_t dataSize, Live2DDecodedTexture *out);
bool Live2DDecodePngRGBA(const uint8_t *data, std::size_t dataSize, Live2DDecodedTexture *out);

// KTX/PNG 纹理加载（返回当前 GL 上下文里的 GL 纹理 id；失败返回 0）。
extern "C" unsigned int LoadKtxTexture(const unsigned char *data, std::size_t dataSize);
extern "C" unsigned int LoadPngTexture(const unsigned char *data, std::size_t dataSize);

