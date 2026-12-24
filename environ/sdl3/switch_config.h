#pragma once
#ifdef _KRKRSDL3_SWITCH

#include <string>

namespace krkrsdl3 {

// 内置选择器/启动流程共用的持久化配置（sdmc:/krkrsdl3.ini）。
// 原来那条 sdmc:/krkrsdl3_target.txt 只为了把路径传给 nro，现在选择器
// 已经在进程内部，路径改由 ini 的 last_target 记录，txt 那条路已废弃。
constexpr const char* kSwitchConfigPath = "sdmc:/krkrsdl3.ini";

struct SwitchConfig {
    // "" / "auto" 表示跟随默认（Switch 上优先 vulkan）
    std::string renderer;
    // 上次运行的目标，仅用于选择器预选中
    std::string last_target;
    // FPS 叠加层开关（默认关；游戏内 Y 键仍可临时切换，不会写回这里）
    bool show_fps = false;
    // 诊断：perf=1 时每 120 个逻辑帧输出一行 [perf]，并按帧分解
    // 合成(Update)/上传(Show)/其余(脚本·事件·加载) 的耗时；同时打开 Vulkan 后端的
    // [vkprof] 阶段日志（等价于 KRKR_VK_PROF=1）。平时保持关闭，排查卡顿时再开。
    bool perf = false;
    // 是否把日志镜像到 sdmc:/krkrsdl3.log。
    // 默认关闭：SD 卡写入很贵（逐行落盘一度把单个逻辑帧拖到 19 秒），而正常游玩
    // 不需要这个文件。排查从 hbmenu 启动就黑屏/闪退、又没有 nxlink 控制台时再打开。
    bool logfile = false;
};

SwitchConfig LoadSwitchConfig();
void SaveSwitchConfig(const SwitchConfig& cfg);

} // namespace krkrsdl3

#endif
