// Live2D Cubism Vulkan 渲染路径的桥接：使用引擎 Vulkan 后端的同一 VkDevice/队列，
// 把 Cubism 直接渲染进引擎离屏 Target（零 CPU 回读），并负责模型贴图的 Vulkan 上传。
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "live2d_gl_bridge.h"
#include "Rendering/Vulkan/CubismClass_Vulkan.hpp"

namespace Live2DVk
{
// 引擎是否为启用动态渲染/扩展动态状态的 Vulkan 后端且已初始化
bool Available();
// 首次调用：取引擎 Vulkan 句柄、创建插件命令池并配置 Cubism Vulkan 渲染器
bool EnsureInit();
// 脚本引擎销毁后调用：释放 Cubism 管线缓存与插件命令池（Vulkan 设备仍在时）
void Shutdown();
// 在 CreateRenderer(w,h) 之前设置渲染范围
void PrepareExtent(int width, int height);
// 上传一份 CPU 解码 RGBA8（含可选 mip 链）为 CubismImageVulkan（SHADER_READ_ONLY_OPTIMAL）
bool CreateTextureRGBA(const Live2DDecodedTexture &decoded, Live2D::Cubism::Framework::CubismImageVulkan *out);
// 外部即将写入引擎 Target 前，等待此前引擎帧/提交完成对它的采样
void WaitPresentIdle();
// 强制等引擎图形队列空闲（销毁 Target / 命令池前用，需持合成器锁）
void WaitQueueIdle();
} // namespace Live2DVk
