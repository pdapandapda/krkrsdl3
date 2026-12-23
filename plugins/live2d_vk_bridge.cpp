#include "live2d_vk_bridge.h"

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstring>
#include <vector>

#include "TVPCompositor.h"
#include "live2d_log.h"
#include "Rendering/Vulkan/CubismRenderer_Vulkan.hpp"
#include "Rendering/Vulkan/CubismDeviceInfo_Vulkan.hpp"

namespace Live2DVk {
namespace {

struct State
{
    bool tried = false;
    bool ready = false;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
};

State g_vk;

VkResult SubmitAndWait(VkCommandBuffer cb)
{
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(g_vk.device, &fi, nullptr, &fence) != VK_SUCCESS)
        return VK_ERROR_UNKNOWN;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VkResult res = vkQueueSubmit(g_vk.queue, 1, &si, fence);
    if (res == VK_SUCCESS)
    {
        for (;;)
        {
            res = vkWaitForFences(g_vk.device, 1, &fence, VK_TRUE, 2000000000ull);
            if (res != VK_TIMEOUT)
                break;
        }
    }
    vkDestroyFence(g_vk.device, fence, nullptr);
    return res;
}

} // namespace

bool Available()
{
    krkrsdl3::iTVPRenderBackend* be = krkrsdl3::TVPGetRenderBackend();
    if (!be)
        return false;
    krkrsdl3::TVPVulkanInterop info{};
    return be->GetVulkanInterop(&info) && info.dynamicRendering && info.extendedDynamicState;
}

bool EnsureInit()
{
    if (g_vk.ready)
        return true;
    if (g_vk.tried)
        return false;
    g_vk.tried = true;

    krkrsdl3::iTVPRenderBackend* be = krkrsdl3::TVPGetRenderBackend();
    if (!be)
        return false;
    krkrsdl3::TVPVulkanInterop info{};
    if (!be->GetVulkanInterop(&info))
    {
        spdlog::warn("Live2DVk: engine is not a Vulkan backend");
        return false;
    }
    if (!info.dynamicRendering || !info.extendedDynamicState)
    {
        spdlog::warn("Live2DVk: dynamicRendering={} extendedDynamicState={} (need both)",
                     info.dynamicRendering, info.extendedDynamicState);
        return false;
    }
    g_vk.instance = static_cast<VkInstance>(info.instance);
    g_vk.physical = static_cast<VkPhysicalDevice>(info.physicalDevice);
    g_vk.device = static_cast<VkDevice>(info.device);
    g_vk.queue = static_cast<VkQueue>(info.queue);
    g_vk.queueFamily = info.queueFamily;

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = info.queueFamily;
    if (vkCreateCommandPool(g_vk.device, &pci, nullptr, &g_vk.pool) != VK_SUCCESS)
    {
        spdlog::error("Live2DVk: vkCreateCommandPool failed");
        return false;
    }

    // 引擎 Target 固定 RGBA8 + Vulkan 布局 GENERAL；深度仅插件内部使用（带 stencil
    // 位以匹配 SDK 创建视图的 aspect 掩码）。
    Live2D::Cubism::Framework::Rendering::CubismRenderer_Vulkan::SetConstantSettings(
        g_vk.device, g_vk.physical, g_vk.pool, g_vk.queue,
        1, VkExtent2D{1920, 1080}, VK_NULL_HANDLE,
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D24_UNORM_S8_UINT);
    Live2D::Cubism::Framework::Rendering::CubismRenderer_Vulkan::EnableChangeRenderTarget();

    g_vk.ready = true;
    spdlog::info("Live2DVk: initialized (native Vulkan Live2D renderer, zero readback)");
    return true;
}

void Shutdown()
{
    if (!g_vk.ready)
        return;
    Live2D::Cubism::Framework::Rendering::CubismDeviceInfo_Vulkan::ReleaseDeviceInfo(g_vk.device);
    Live2D::Cubism::Framework::Rendering::CubismRenderer_Vulkan::SetConstantSettings(
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, 0,
        VkExtent2D{0, 0}, VK_NULL_HANDLE, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED);
    if (g_vk.pool != VK_NULL_HANDLE)
    {
        vkDestroyCommandPool(g_vk.device, g_vk.pool, nullptr);
        g_vk.pool = VK_NULL_HANDLE;
    }
    g_vk.ready = false;
    g_vk.tried = false;
    g_vk.device = VK_NULL_HANDLE;
    g_vk.physical = VK_NULL_HANDLE;
    g_vk.queue = VK_NULL_HANDLE;
    g_vk.instance = VK_NULL_HANDLE;
}

void PrepareExtent(int width, int height)
{
    if (width <= 0 || height <= 0)
        return;
    Live2D::Cubism::Framework::Rendering::CubismRenderer_Vulkan::SetImageExtent(
        VkExtent2D{(uint32_t)width, (uint32_t)height});
}

void WaitPresentIdle()
{
    krkrsdl3::iTVPRenderBackend* be = krkrsdl3::TVPGetRenderBackend();
    if (be)
        be->WaitPresentIdleForExternal();
}

void WaitQueueIdle()
{
    if (g_vk.ready && g_vk.queue != VK_NULL_HANDLE)
        vkQueueWaitIdle(g_vk.queue);
}

bool CreateTextureRGBA(const Live2DDecodedTexture& decoded, Live2D::Cubism::Framework::CubismImageVulkan* out)
{
    if (!EnsureInit() || !out || decoded.width <= 0 || decoded.height <= 0 || decoded.mips.empty())
        return false;

    const uint32_t levels = (uint32_t)decoded.mips.size();
    const VkFormat fmt = VK_FORMAT_R8G8B8A8_UNORM;
    out->CreateImage(g_vk.device, g_vk.physical, decoded.width, decoded.height,
                     (int32_t)levels, fmt, VK_IMAGE_TILING_OPTIMAL,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    out->CreateView(g_vk.device, fmt, VK_IMAGE_ASPECT_COLOR_BIT, levels);
    out->CreateSampler(g_vk.device, VK_SAMPLER_ADDRESS_MODE_REPEAT,
                       VK_FILTER_LINEAR, VK_FILTER_LINEAR,
                       VK_SAMPLER_MIPMAP_MODE_LINEAR, 0.0f,
                       levels > 1 ? levels - 1 : 0);
    if (out->GetImage() == VK_NULL_HANDLE || out->GetView() == VK_NULL_HANDLE ||
        out->GetSampler() == VK_NULL_HANDLE)
        return false;

    // 打包全部 mip 到一块 host-visible staging buffer
    struct MipInfo { uint32_t w, h; VkDeviceSize offset, size; };
    std::vector<MipInfo> mips(levels);
    VkDeviceSize total = 0;
    uint32_t mw = (uint32_t)decoded.width, mh = (uint32_t)decoded.height;
    for (uint32_t i = 0; i < levels; ++i)
    {
        const size_t bytes = (size_t)mw * (size_t)mh * 4;
        if (decoded.mips[i].size() < bytes)
            return false;
        mips[i] = {mw, mh, total, (VkDeviceSize)bytes};
        total += (VkDeviceSize)bytes;
        mw = mw > 1 ? mw / 2 : 1;
        mh = mh > 1 ? mh / 2 : 1;
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = total;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer stage = VK_NULL_HANDLE;
    if (vkCreateBuffer(g_vk.device, &bci, nullptr, &stage) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_vk.device, stage, &req);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(g_vk.physical, &mp);
    uint32_t memType = 0xFFFFFFFFu;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
    {
        if ((req.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & want) == want)
        {
            memType = i;
            break;
        }
    }
    if (memType == 0xFFFFFFFFu)
    {
        vkDestroyBuffer(g_vk.device, stage, nullptr);
        return false;
    }
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memType;
    VkDeviceMemory stageMem = VK_NULL_HANDLE;
    if (vkAllocateMemory(g_vk.device, &mai, nullptr, &stageMem) != VK_SUCCESS)
    {
        vkDestroyBuffer(g_vk.device, stage, nullptr);
        return false;
    }
    vkBindBufferMemory(g_vk.device, stage, stageMem, 0);
    void* mapped = nullptr;
    vkMapMemory(g_vk.device, stageMem, 0, VK_WHOLE_SIZE, 0, &mapped);
    for (uint32_t i = 0; i < levels; ++i)
        std::memcpy((uint8_t*)mapped + mips[i].offset, decoded.mips[i].data(), (size_t)mips[i].size);
    vkUnmapMemory(g_vk.device, stageMem);

    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g_vk.pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(g_vk.device, &cbai, &cb) != VK_SUCCESS)
    {
        vkDestroyBuffer(g_vk.device, stage, nullptr);
        vkFreeMemory(g_vk.device, stageMem, nullptr);
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    out->SetImageLayout(cb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, levels, VK_IMAGE_ASPECT_COLOR_BIT);
    for (uint32_t i = 0; i < levels; ++i)
    {
        VkBufferImageCopy region{};
        region.bufferOffset = mips[i].offset;
        region.bufferRowLength = mips[i].w;
        region.bufferImageHeight = mips[i].h;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = i;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {mips[i].w, mips[i].h, 1};
        vkCmdCopyBufferToImage(cb, stage, out->GetImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    out->SetImageLayout(cb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, levels, VK_IMAGE_ASPECT_COLOR_BIT);
    vkEndCommandBuffer(cb);

    krkrsdl3::tTVPCompositorLock lock;
    VkResult res = SubmitAndWait(cb);
    vkFreeCommandBuffers(g_vk.device, g_vk.pool, 1, &cb);
    vkDestroyBuffer(g_vk.device, stage, nullptr);
    vkFreeMemory(g_vk.device, stageMem, nullptr);
    if (res != VK_SUCCESS)
    {
        spdlog::error("Live2DVk: texture upload submit failed ({})", (int)res);
        return false;
    }
    return true;
}

} // namespace Live2DVk
