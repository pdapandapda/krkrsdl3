#pragma once

#include <vector>
#include <string>

/*
* Windows/View Operation
*/
void TVPSetWindowTitle(const char* title);
std::string TVPGetWindowTitle();
void TVPSetWindowFullscreen(bool isFullscreen);
void TVPGetWindowSize(int* w, int* h);
void TVPGetWindowSizeInPixels(int* w, int* h);
void TVPSetWindowSize(int w, int h);
int TVPDrawSceneOnce(int interval);
int TVPConvertKeyCodeToVKCode(int keyCode);

/*
* Render Operation
*/

struct TVPSprite
{
    // 后端持有的不透明贴图句柄（由渲染后端分配/释放，见 core/render/backend/RenderBackend.h）
    // GL 后端: 内部贴图对象指针；SDL 软渲染: SDL_Texture*；
    // Vulkan 后端: VulkanTexture*；未来 Metal: 持有 id<MTLTexture> 的包装对象指针
    void* texture = nullptr;
    int type = 0; // 0:窗口 1:modal 2:overlay
    int xPos = 0, yPos = 0;
    float scale = 1.0;
    int width = 0, height = 0;
    bool isVisible = false;
    // 纹理是否借用于外部（如 GPU 纹理别名）：借用的句柄不由 sprite 销毁
    bool borrowedTexture = false;
};

// 获取所有渲染可用后端（SDL 渲染驱动列表，仅作信息展示；选择逻辑见 TVPListRenderBackends）
std::vector<std::string> TVPListAllRenderBackend();
// 软件渲染路径是否可用（各平台入口实现；OHOS 等无软渲染的平台返回 false）
bool TVPSoftwareRenderBackendAvailable();
// 软渲染平台接口（由各平台入口实现，供 SWRenderBackend 调用）
void TVPCreateTextureBackend(TVPSprite& sp);
void TVPUpdateTextureBackend(TVPSprite* sp, uint8_t* buff, int width, int height, int pitch);
void TVPDestroyTextureBackend(TVPSprite* sp);
void TVPRenderTextureBackend(TVPSprite* sp, int posX, int posY, int width, int height);
// 软渲染清屏/呈现（由各平台入口实现）
void TVPRenderClearBackend();
void TVPRenderPresentBackend();
// GL 呈现钩子（SDL_GL_SwapWindow / eglSwapBuffers），由 GLRenderBackend 调用
void TVPSwapBuffersBackend();
// 平台覆盖层（FPS 数字 / 虚拟光标）绘制。由 Vulkan 在 EndFrame 内、窗口 pass
// 结束前调用；GL 路径在 TVPSwapBuffersBackend 内调用。各平台入口实现。
void TVPDrawPlatformOverlay();
// 游戏真正产出一帧并送显时调用一次（TVPWindow::PresentTexture）。
// FPS 叠加层用它统计"实际游戏帧率"——独立呈现线程会按 60Hz 重复送同一帧，
// 不能拿来当帧率。
void TVPNotifyGameFrame();
// 诊断：取走并清零上一次调用以来 TVPWindow::UpdateContent() 里
// Update()（CPU 合成各层）与 Show()（上传 DrawBuffer + 送显）的累计毫秒数。
// 宿主用它在一个逻辑帧内区分"脚本/事件/加载"与"合成"、"上传"。
void TVPGetDrawDeviceFrameCosts(double* updateMs, double* showMs);
// GL 上下文归属。单线程平台是空实现；Switch 上逻辑线程与独立呈现线程交替
// 使用同一个 EGL 上下文，每次进入 GL 调用前都要显式 make current（同一
// context 同一时刻只能在一个线程 current，切过去之后另一个线程的调用就失效）。
// 返回 false 表示当前线程拿不到上下文（呈现线程据此判定不可用并回退）。
bool TVPEnsureGLContextCurrent();
// 释放当前线程对 GL 上下文的占用（eglMakeCurrent(NO_CONTEXT)）。
// EGL 规定同一 context 同一时刻只能绑定一个线程，另一个线程要接管就必须先
// 由持有者释放。合成器每段临界区退出时调用一次，呈现线程才能拿到 context。
void TVPReleaseGLContext();
