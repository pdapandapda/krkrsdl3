#pragma once
#ifdef _KRKRSDL3_SWITCH

#include <string>

#include "switch_config.h"

namespace krkrsdl3 {
// 内置游戏选择器（与游戏同一个 NRO，不额外产出启动器）。
// cfg 进：last_target 用于预选中，renderer 用于设置页当前值；
// cfg 出：用户在设置页改了渲染后端、或选定了新游戏，都会就地更新并写回 ini。
// 返回 true 表示用户选定，路径写入 out_target_path；false 表示用户退出。
bool RunSwitchGameLauncher(std::string& out_target_path, SwitchConfig& cfg);
} // namespace krkrsdl3

#endif
