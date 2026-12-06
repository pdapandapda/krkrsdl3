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
    // FPS 叠加层开关（游戏内 Y 键仍可临时切换，不会写回这里）
    bool show_fps = true;
};

SwitchConfig LoadSwitchConfig();
void SaveSwitchConfig(const SwitchConfig& cfg);

} // namespace krkrsdl3

#endif
