#include "tjsCommHead.h"
#if defined(_KRKRSDL3_LINUX)
#include <unistd.h>
#endif
#include "TVPSettings.h"

#include "TVPWindow.h"

#include "TVPSystem.h"
#include "TVPStorage.h"
#include "TVPDebug.h"
#include "TVPMsg.h"
#include "Platform.h"
#include "PlatformView.h"
#include "PlatformFile.h"

#include "TVPCompositor.h"

TVPGlobalSettings TVPSettings;
static std::vector<ttstr> TVPProgramArguments;
static void TVPDumpOptions()
{
    std::vector<ttstr>::const_iterator i;
    ttstr options("(info) Specified option :");
    if (TVPProgramArguments.size())
    {
        for (i = TVPProgramArguments.begin(); i != TVPProgramArguments.end(); i++)
        {
            options += TJS_N(" ");
            options += *i;
        }
    }
    else
    {
        options += (const tjs_char*)TVPNone;
    }
    TVPAddImportantLog(options);
}
static ttstr TVPParseCommandLineOne(const ttstr& i)
{
    // value is specified
    const tjs_char *p, *o;
    p = o = i.c_str();
    p = TJS_strchr(p, '=');

    if (p == NULL)
    {
        return i + TJS_N("=yes");
    }

    p++;

    ttstr optname(o, (int)(p - o));
    // as a string
    return optname + p;
}
static void TVPInitProgramArguments(int tvp_argc, char* tvp_argv[])
{
    // find options from self executable image
    bool argument_stopped = false;
    int file_argument_count = 0;
    for (tjs_int i = 1; i < tvp_argc; i++)
    {
        if (argument_stopped)
        {
            ttstr arg_name_and_value =
                TJS_N("-arg") + ttstr(file_argument_count) + TJS_N("=") + ttstr(tvp_argv[i]);
            file_argument_count++;
            TVPProgramArguments.push_back(arg_name_and_value);
        }
        else
        {
            if (tvp_argv[i][0] == TJS_N('-'))
            {
                if (tvp_argv[i][1] == TJS_N('-') && tvp_argv[i][2] == 0)
                {
                    // argument stopper
                    argument_stopped = true;
                }
                else
                {
                    ttstr value(tvp_argv[i]);
                    if (!TJS_strchr(value.c_str(), TJS_N('=')))
                        value += TJS_N("=yes");
                    TVPProgramArguments.push_back(TVPParseCommandLineOne(value));
                }
            }
        }
    }
}
static void TVPDetectRender()
{
    // SDL 渲染驱动列表（仅信息展示）
    TVPListAllRenderBackend();
    // 已注册且平台可用的渲染后端（见 core/render/backend/RenderBackend.h）
    std::vector<std::string> backends = krkrsdl3::TVPListRenderBackends();
    auto hasBackend = [&backends](const char* name)
    { return std::find(backends.begin(), backends.end(), name) != backends.end(); };

    // 统一优先级：Vulkan > OpenGL ES 3 > OpenGL ES 2 > OpenGL > software
    auto pickAuto = [&]() -> std::string
    {
        // 平台专属后端优先（macOS Metal / Windows D3D）
        if (hasBackend("metal")) return "metal";
        if (hasBackend("d3d11")) return "d3d11";
        if (hasBackend("d3d12")) return "d3d12";
        if (hasBackend("d3d9")) return "d3d9";
        static const char* const kPriority[] = {"vulkan", "gles3", "gles2", "opengl", "software"};
        for (const char* name : kPriority)
        {
            if (hasBackend(name))
                return name;
        }
        return "software";
    };
    auto toLower = [](std::string v)
    {
        for (auto& c : v)
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        return v;
    };

    bool handled = false;
    tTJSVariant opt;
    TVPSettings.renderer = "software"; // 软渲染保底
    if (TVPGetCommandLine(TJS_N("-render"), &opt))
    {
        ttstr raw(opt);
        std::string str = toLower(std::string(raw.AsStdString()));
        std::string name;
        if (str == "opengl" || str == "gl" || str == "gpu") name = "opengl";
        else if (str == "vulkan" || str == "vk") name = "vulkan";
        else if (str == "gles3" || str == "opengles3" || str == "es3" || str == "glesv3") name = "gles3";
        else if (str == "gles2" || str == "opengles2" || str == "es2" || str == "glesv2") name = "gles2";
        else if (str == "gles" || str == "opengles" || str == "gles1") name = "gles3";
        else if (str == "software" || str == "sw" || str == "cpu") name = "software";
        else if (str == "metal" || str == "mtl") name = "metal";
        else if (str == "d3d11" || str == "d3d") name = "d3d11";
        else if (str == "d3d12") name = "d3d12";
        else if (str == "d3d9") name = "d3d9";

        if (!name.empty())
        {
            handled = true;
            if (hasBackend(name.c_str()))
            {
                TVPSettings.renderer = name;
            }
            else
            {
                TVPSettings.renderer = pickAuto();
                TVPAddImportantLog(ttstr(TJS_N("Renderer '")) + ttstr(name.c_str()) +
                                   TJS_N("' is not available, using '") +
                                   ttstr(TVPSettings.renderer) + TJS_N("'"));
            }
        }
        else if (str != "auto")
        {
            handled = true;
            TVPSettings.renderer = pickAuto();
            TVPAddImportantLog(ttstr(TJS_N("Unknown renderer '")) + raw +
                               TJS_N("', using default '") + ttstr(TVPSettings.renderer) +
                               TJS_N("'"));
        }
    }
    if (!handled)
        TVPSettings.renderer = pickAuto();
    TVPAddImportantLog(ttstr("Selected Render: ") + TVPSettings.renderer);

    // 初始窗口尺寸：-window=WxH（默认 1280x720）
    TVPSettings.window_width = 1280;
    TVPSettings.window_height = 720;
    if (TVPGetCommandLine(TJS_N("-window"), &opt))
    {
        ttstr str(opt);
        const tjs_char* p = str.c_str();
        int w = 0, h = 0;
        while (*p >= '0' && *p <= '9')
        {
            w = w * 10 + (*p - '0');
            p++;
        }
        if (*p == 'x' || *p == 'X')
        {
            p++;
            while (*p >= '0' && *p <= '9')
            {
                h = h * 10 + (*p - '0');
                p++;
            }
        }
        if (w > 0 && h > 0)
        {
            TVPSettings.window_width = w;
            TVPSettings.window_height = h;
            TVPAddImportantLog(ttstr("Window size: ") + ttstr(w) + TJS_N("x") + ttstr(h));
        }
        else
        {
            TVPAddImportantLog(ttstr("Invalid -window value '") + str +
                               TJS_N("', using default 1280x720"));
        }
    }

    // 垂直同步：-vsync=0/1（默认开启）
    TVPSettings.vsync = 1;
    if (TVPGetCommandLine(TJS_N("-vsync"), &opt))
    {
        ttstr str(opt);
        if (str == TJS_N("0"))
            TVPSettings.vsync = 0;
        else if (str == TJS_N("1"))
            TVPSettings.vsync = 1;
        else
            TVPAddImportantLog(ttstr(TJS_N("Invalid -vsync value '")) + str + TJS_N("', using 1"));
    }

    // 画面比例：-stretch=0/1（默认 0=保持比例 letterbox；1=拉伸铺满窗口）
    krkrsdl3::TVPSetStretchMode(false);
    if (TVPGetCommandLine(TJS_N("-stretch"), &opt))
    {
        ttstr str(opt);
        if (str == TJS_N("1"))
            krkrsdl3::TVPSetStretchMode(true);
        else if (str != TJS_N("0"))
            TVPAddImportantLog(ttstr(TJS_N("Invalid -stretch value '")) + str + TJS_N("', using 0"));
    }
}

//---------------------------------------------------------------------------
// 独立存档目录参数（隔离存档）
//---------------------------------------------------------------------------
static bool TVPIsAbsolutePath(const ttstr& path)
{
    if (path.IsEmpty())
        return false;
    const tjs_char* p = path.c_str();
    if (p[0] == '/' || p[0] == '\\')
        return true;
    // Windows 盘符：C:\... / C:/...
    return ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) && p[1] == ':';
}
static ttstr TVPGetSaveDirArgument(int argc, char* argv[])
{
    static const char kPrefix[] = "-save-dir=";

    for (int i = 1; i < argc; i++)
    {
        const char* a = argv[i];
        if (!a || TJS_strncmp(a, kPrefix, sizeof(kPrefix) - 1))
            continue;
        if (a[sizeof(kPrefix) - 1])
            return ttstr(a + sizeof(kPrefix) - 1);
    }
    return ttstr();
}
//---------------------------------------------------------------------------

bool TVPParseArguments(int argc, char* argv[])
{
    // exeName
#if defined(_KRKRSDL3_LINUX)
    // 合并仓库适配：用 /proc/self/exe 的真实路径，避免以相对路径启动时
    // TVPNativeExeDir 为空（随后拼接 Res/ 报 Not supported media type ""）。
    {
        char exe_path_buf[4096];
        ssize_t exe_path_len = readlink("/proc/self/exe", exe_path_buf, sizeof(exe_path_buf) - 1);
        if (exe_path_len > 0)
        {
            exe_path_buf[exe_path_len] = '\0';
            TVPNativeExeName = ttstr(exe_path_buf);
        }
        else
            TVPNativeExeName = argv[0];
    }
#else
    TVPNativeExeName = argv[0];
#endif
    TVPNativeExeDir = TVPExtractStoragePath(TVPNativeExeName);
    TVPAddImportantLog(TVPFormatMessage("(info) Exe path : %1", TVPNativeExeName));
    // datas
    TVPNativeProjectData = argv[1];
    if (TVPCheckExistentLocalFolder(TVPNativeProjectData))
    {
        const tjs_char* last = TVPNativeProjectData.c_str();
        tjs_int len = TVPNativeProjectData.GetLen();
        if (len == 0 || (last[len - 1] != '/' && last[len - 1] != '\\'))
            TVPNativeProjectData += TJS_N("/");
        TVPNativeProjectDir = TVPNativeProjectData;
    }
    else if (TVPCheckExistentLocalFile(TVPNativeProjectData))
    {
        TVPNativeProjectDir = TVPExtractStoragePath(TVPNativeProjectData);
    }
    else
    {
        TVPAddImportantLog(TVPFormatMessage("%1 not found.", TVPNativeProjectData));
        return false;
    }
    // TVPNormalizeStorageName->file://
    TVPProjectData = TVPNormalizeStorageName(TVPNativeProjectData);
    TVPProjectDir = TVPNormalizeStorageName(TVPNativeProjectDir);
    TVPAddImportantLog(TVPFormatMessage("(info) Game path : %1", TVPProjectData));

    // savedata path
    // 宿主传了 -save-dir 就用它（隔离存档）；没传仍是 <游戏目录>/savedata/。
    ttstr save_dir = TVPGetSaveDirArgument(argc, argv);
    if (!save_dir.IsEmpty())
    {
        // 相对路径按进程当前目录补全：桌面端手写 -save-dir=save 时很常见。
        // 已经绝对就原样保留，不再做路径字符串的二次转换。
        if (!TVPIsAbsolutePath(save_dir))
        {
            ttstr cwd = TVPGetDefaultFileDir().c_str();
            if (!cwd.IsEmpty())
            {
                if (cwd.GetLastChar() != '/' && cwd.GetLastChar() != '\\')
                    cwd += TJS_N("/");
                save_dir = cwd + save_dir;
            }
        }
        if (save_dir.GetLastChar() != '/' && save_dir.GetLastChar() != '\\')
            save_dir += TJS_N("/");

        const ttstr normalized = TVPNormalizeStorageName(save_dir);
        const ttstr native =
            normalized.IsEmpty() ? ttstr() : TVPGetLocallyAccessibleName(normalized);
        if (native.IsEmpty())
        {
            TVPAddImportantLog(
                TVPFormatMessage("(warn) invalid -save-dir '%1', using default", save_dir));
        }
        else
        {
            TVPDataPath = normalized;
            TVPNativeDataPath = native;
            // 引擎后面只做 open(..., "wb")，不会自己建目录。
            TVPCreateFolders(TVPNativeDataPath);
        }
    }
    if (TVPDataPath.IsEmpty())
    {
        TVPDataPath = TVPProjectDir + TJS_N("savedata/");
        TVPNativeDataPath = TVPGetLocallyAccessibleName(TVPDataPath);
    }
    TVPAddImportantLog(TVPFormatMessage("(info) Savedata path : %1", TVPDataPath));

    // set log output directory
    TVPSetLogLocation(TVPNativeDataPath);

    // args 
    TVPInitProgramArguments(argc, argv);
    TVPDumpOptions();

    // check CPU type
    TVPDetectCPU();

    // check render
    TVPDetectRender();

    // 其他设置
    TVPSettings.ogl_accurate_render = false;
    TVPSettings.default_font = "";
    TVPSettings.force_default_font = false;
    TVPSettings.software_draw_thread = 0;

    return true;
}
void TVPClearAllArguments()
{
    TVPProgramArguments.clear();
    TVPNativeExeName.Clear();
    TVPNativeExeDir.Clear();
    TVPNativeProjectData.Clear();
    TVPNativeProjectDir.Clear();
    TVPNativeDataPath.Clear();
    TVPProjectData.Clear();
    TVPProjectDir.Clear();
    TVPDataPath.Clear();
}
bool TVPGetCommandLine(const tjs_char* name, tTJSVariant* value)
{
    tjs_int namelen = (tjs_int)TJS_strlen(name);
    std::vector<ttstr>::const_iterator i;
    for (i = TVPProgramArguments.begin(); i != TVPProgramArguments.end(); i++)
    {
        if (!TJS_strncmp(i->c_str(), name, namelen))
        {
            if (i->c_str()[namelen] == TJS_N('='))
            {
                // value is specified
                const tjs_char* p = i->c_str() + namelen + 1;
                if (value)
                    *value = p;
                return true;
            }
            else if (i->c_str()[namelen] == 0)
            {
                // value is not specified
                if (value)
                    *value = TJS_N("yes");
                return true;
            }
        }
    }
    return false;
}
void TVPSetCommandLine(const tjs_char* name, const ttstr& value)
{
    tjs_int namelen = (tjs_int)TJS_strlen(name);
    std::vector<ttstr>::iterator i;
    for (i = TVPProgramArguments.begin(); i != TVPProgramArguments.end(); i++)
    {
        if (!TJS_strncmp(i->c_str(), name, namelen))
        {
            if (i->c_str()[namelen] == TJS_N('=') || i->c_str()[namelen] == 0)
            {
                // value found
                *i = ttstr(i->c_str(), namelen) + TJS_N("=") + value;
                return;
            }
        }
    }

    // value not found; insert argument into front
    TVPProgramArguments.insert(TVPProgramArguments.begin(), ttstr(name) + TJS_N("=") + value);
}