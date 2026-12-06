#pragma once
#if defined(_KRKRSDL3_SWITCH) && defined(_KRKRSDL3_USE_VULKAN)

#include <vulkan/vulkan.h>

// Switch 平台专属的 Vulkan 初始化。
//
// 桌面/安卓走 SDL3 的 SDL_Vulkan_LoadLibrary + SDL_Vulkan_CreateSurface，
// 但 Switch 上：
//   - libnx 没有动态链接器，SDL_Vulkan_LoadLibrary(nullptr) 必然失败；
//   - SDL3 的 switch video 驱动没有实现 VK_NN_vi_surface，
//     SDL_Vulkan_CreateSurface 拿不到 surface。
// 所以这里直接对 libnx 的默认 NWindow（nwindowGetDefault）创建
// VK_NN_vi_surface，绕开 SDL。驱动由自包含的 loaderless libvulkan.a 提供
// （NVK + NAK），静态链接后 vkCreateInstance/vkCreateViSurfaceNN 均可直接调用。
namespace krkrsdl3 {

// 尽早（SDL 建窗口/加载 EGL 之前）预建 Vulkan 专用 ViLayer + NWindow。
// 必须在 SDL 占用默认 NWindow 之前调用，否则 viOpenDisplay 会被服务拒绝。
bool SwitchVulkanPrepareWindow();

// 内置选择器用 SDL/EGL 画过一屏，退出时会留下 EGL 在默认 NWindow 上注册的
// 显示缓冲；nwindowSetDimensions / swapchain 都会因此失败（-3）。
// 在切到 Vulkan 之前调一次，把那些缓冲还给 nwindow。
// 没注册过缓冲时返回错误码也属正常，只记日志。
void SwitchReclaimDefaultWindow();

bool SwitchCreateVulkanInstance(VkInstance* out_instance);
bool SwitchCreateVulkanSurface(VkInstance instance, VkSurfaceKHR* out_surface);

} // namespace krkrsdl3

#endif // _KRKRSDL3_SWITCH && _KRKRSDL3_USE_VULKAN
