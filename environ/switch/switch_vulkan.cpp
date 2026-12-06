#if defined(_KRKRSDL3_SWITCH) && defined(_KRKRSDL3_USE_VULKAN)

#include "switch/switch_vulkan.h"

#include <switch.h>
#include <SDL3/SDL_log.h>

namespace krkrsdl3 {
namespace {

constexpr uint32_t kWidth = 1280;
constexpr uint32_t kHeight = 720;

// Vulkan 独占 libnx 的默认 NWindow。
//
// 关键前提：Switch + vulkan 时上层完全不调用 SDL_CreateWindow（见 sdl3_app.cpp
// 里的 tvp_switch_no_window）。只要 SDL 不建窗口，EGL 就不会在默认 NWindow 上
// 注册显示缓冲，NVK 的 wsi_common_switch 里 nwindowSetDimensions() 就能成功，
// swapchain 不会再返回 -3 (VK_ERROR_INITIALIZATION_FAILED)。
// vulkan-test（完全没有 SDL）就是这条路径，已验证 clear → present 全通。
//
// 之前尝试过的"自建 ViLayer"在本机不可用：
//   viOpenDefaultDisplay → 0x1272（libnx 启动时已打开默认 display）
//   viCreateLayer(display_id=0) → 0x272
NWindow* AcquireVulkanWindow()
{
    static NWindow* s_window = nullptr;
    if (s_window)
        return s_window;

    s_window = nwindowGetDefault();
    if (!s_window)
    {
        SDL_Log("[SWITCH-VK] nwindowGetDefault failed");
        return nullptr;
    }

    SDL_Log("[SWITCH-VK] using default NWindow %p", static_cast<void*>(s_window));
    return s_window;
}

} // namespace

void SwitchReclaimDefaultWindow()
{
    NWindow* nw = nwindowGetDefault();
    if (!nw)
        return;
    // hasBuffers 为真时 nwindowSetDimensions 会直接失败，NVK 的
    // wsi_common_switch 也就拿不到尺寸 → swapchain 返回 -3。
    // 内置选择器是在同一个进程里用 SDL/EGL 建窗口画的，销毁窗口后
    // 这里显式把缓冲还回去（从未注册过缓冲时返回非 0，忽略即可）。
    Result rc = nwindowReleaseBuffers(nw);
    SDL_Log("[SWITCH-VK] reclaim: nwindowReleaseBuffers -> 0x%x", rc);
}

bool SwitchVulkanPrepareWindow()
{
    // 构建指纹：确认机器上跑的就是这一次编出来的 nro
    SDL_Log("[SWITCH-VK] build %s %s", __DATE__, __TIME__);

    NWindow* nw = AcquireVulkanWindow();
    if (!nw)
        return false;

    // 自检：这一步成功说明默认 NWindow 上还没有注册任何显示缓冲。
    // 如果这里失败，说明进程里已经有 EGL/其他组件占用了它。
    Result rc = nwindowSetDimensions(nw, kWidth, kHeight);
    SDL_Log("[SWITCH-VK] prepare: nwindowSetDimensions(%ux%u) -> 0x%x",
            kWidth, kHeight, rc);
    return R_SUCCEEDED(rc);
}

bool SwitchCreateVulkanInstance(VkInstance* out_instance)
{
    if (!out_instance)
        return false;
    *out_instance = VK_NULL_HANDLE;

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "krkrsdl3";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "krkrsdl3";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    // NVK 目前只保证 1.0 可用
    app_info.apiVersion = VK_API_VERSION_1_0;

    // 只开 VI surface：NVK 没有 KHR_surface 之外的其他平台扩展
    const char* extensions[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };

    VkInstanceCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create_info.pApplicationInfo = &app_info;
    create_info.enabledExtensionCount = static_cast<uint32_t>(sizeof(extensions) / sizeof(extensions[0]));
    create_info.ppEnabledExtensionNames = extensions;

    VkResult result = vkCreateInstance(&create_info, nullptr, out_instance);
    if (result != VK_SUCCESS)
    {
        SDL_Log("[SWITCH-VK] vkCreateInstance failed: %d", static_cast<int>(result));
        *out_instance = VK_NULL_HANDLE;
        return false;
    }

    SDL_Log("[SWITCH-VK] vkCreateInstance OK");
    return true;
}

bool SwitchCreateVulkanSurface(VkInstance instance, VkSurfaceKHR* out_surface)
{
    if (instance == VK_NULL_HANDLE || !out_surface)
        return false;
    *out_surface = VK_NULL_HANDLE;

    NWindow* nw = AcquireVulkanWindow();
    if (!nw)
    {
        SDL_Log("[SWITCH-VK] no NWindow available");
        return false;
    }

    VkViSurfaceCreateInfoNN surface_info{};
    surface_info.sType = VK_STRUCTURE_TYPE_VI_SURFACE_CREATE_INFO_NN;
    surface_info.pNext = nullptr;
    surface_info.flags = 0;
    surface_info.window = nw;

    VkResult result = vkCreateViSurfaceNN(instance, &surface_info, nullptr, out_surface);
    if (result != VK_SUCCESS)
    {
        SDL_Log("[SWITCH-VK] vkCreateViSurfaceNN failed: %d", static_cast<int>(result));
        *out_surface = VK_NULL_HANDLE;
        return false;
    }

    SDL_Log("[SWITCH-VK] vkCreateViSurfaceNN OK (NWindow %p)", static_cast<void*>(nw));
    return true;
}

} // namespace krkrsdl3

#endif // _KRKRSDL3_SWITCH && _KRKRSDL3_USE_VULKAN
