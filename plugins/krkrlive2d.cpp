#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "tjs.h"
#include "tjsArray.h"
#include "tjsDictionary.h"
#include "ncbind/ncbind.hpp"
#include "TVPStorage.h"
#include "TVPDebug.h"
#include "TVPEvent.h"
#include "TVPWindow.h"
#include "tjsNativeWindow.h"
#include "WindowManager.h"
#include "live2d_log.h"
#include "live2d_gl_bridge.h"
#include "live2d_vk_bridge.h"
#include "tjsNativeLayer.h"
#include "TVPCompositor.h"
#include <GLES3/gl3.h>
#include <vulkan/vulkan.h>

#include "Kirikiroid2/minizip/unzip.h"
#include "Kirikiroid2/minizip/ioapi.h"

#include "live2d_shaders_inc.h"

// Cubism SDK
#include "CubismFramework.hpp"
#include "CubismModelSettingJson.hpp"
#include "Model/CubismMoc.hpp"
#include "Model/CubismModel.hpp"
#include "Model/CubismModelUserData.hpp"
#include "Model/CubismUserModel.hpp"
#include "Motion/CubismMotion.hpp"
#include "Motion/CubismMotionManager.hpp"
#include "Rendering/OpenGL/CubismRenderer_OpenGLES2.hpp"
#include "Rendering/Vulkan/CubismRenderer_Vulkan.hpp"
#include "Math/CubismMatrix44.hpp"
#include "Id/CubismIdManager.hpp"

extern bool g_vnDiagEnabled;

#define NCB_MODULE_NAME TJS_N("krkrlive2d.dll")

using namespace Live2D::Cubism::Framework;

// OpenGLES2 渲染器的 CubismRenderer::Create 会调用它选择 Vulkan 渲染器
static bool g_useVulkanRenderer = false;
bool KrkrLive2DUseVulkanRenderer() { return g_useVulkanRenderer; }

static tTJSNI_BaseLayer *ResolveBaseLayer(iTJSDispatch2 *obj) {
    if (!obj) return nullptr;
    // 窗口关闭/销毁时 KAGWindow 会先 invalidate 其所有图层对象；registered layer
    // 在插件里仍持有 AddRef，但 native instance 已 Shutdown（MainImage/Manager 已
    // 释放）。若继续拿它 Update/SetImageModified 会踩空崩溃，这里必须校验有效。
    if (!TJSIsObjectValid(obj->IsValid(0, NULL, NULL, obj)))
        return nullptr;
    tTJSNI_BaseLayer *layer = nullptr;
    if (TJS_FAILED(obj->NativeInstanceSupport(TJS_NIS_GETINSTANCE,
                                              tTJSNC_Layer::ClassID,
                                              (iTJSNativeInstance **)&layer)) || !layer)
        return nullptr;
    if (layer->IsShutdown())
        return nullptr;
    return layer;
}

// Texture loaders defined in krkrgles.cpp
extern "C" GLuint LoadKtxTexture(const uint8_t *data, size_t dataSize);
extern "C" GLuint LoadPngTexture(const uint8_t *data, size_t dataSize);
extern void KrkrGLES_SetRegisteredLayer(iTJSDispatch2 *layer);

// Shared render target so krkrgles.cpp copyLayer can read from
// the Live2D model's internal FBO.
struct Live2DRenderTarget {
    GLuint fbo   = 0;
    GLuint tex   = 0;
    GLsizei width  = 0;
    GLsizei height = 0;
};
Live2DRenderTarget g_live2dRenderTarget;


// Registered Layer from krkrgles.cpp — used to blit Live2D content
extern iTJSDispatch2 *KrkrGLES_GetRegisteredLayer();

// 异步读回（live2d_gl_bridge.cpp）：主线程每帧绘制前 pump 上一帧结果，绘制后提交读回。
extern bool Live2DPumpPreviousReadback(void *layerObj);
extern int Live2DTryPumpPreviousReadback(void *layerObj);
extern bool Live2DReadbackAfterDraw(unsigned int fbo, unsigned int tex, int w, int h, void *layerObj);
extern void Live2DFlushPendingReadback();

// ---------------------------------------------------------------------------
// Live2D 帧率/耗时诊断（[L2D] 行，每 ~60 帧或 1.5s 输出一次；stderr → nxlink）
// ---------------------------------------------------------------------------
namespace
{
struct L2DPerfStats
{
    std::chrono::steady_clock::time_point winStart {};
    std::chrono::steady_clock::time_point lastDraw {};
    int draws = 0, cbDraws = 0, scriptDraws = 0;
    int skipDt = 0, skipScript = 0, pumpBusy = 0, cbCalls = 0, scriptSkip = 0;
    double drawSum = 0, drawMax = 0;
    double waitSum = 0, waitMax = 0;
    double postSum = 0, postMax = 0;
    double ivSum = 0, ivMax = 0;
    int ivCount = 0;
};
L2DPerfStats g_l2dPerf;
bool g_l2dInScriptRender = false;

inline double L2DMillis(std::chrono::steady_clock::time_point a,
                        std::chrono::steady_clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void L2DPerfReport(std::chrono::steady_clock::time_point now)
{
    L2DPerfStats &st = g_l2dPerf;
    if (st.winStart.time_since_epoch().count() == 0)
    {
        st.winStart = now;
        return;
    }
    const double wall = std::chrono::duration<double>(now - st.winStart).count();
    if (wall < 1.2 && st.draws < 60)
        return;
    const double n = st.draws > 0 ? (double)st.draws : 1.0;
    const double ni = st.ivCount > 0 ? (double)st.ivCount : 1.0;
    if (!::g_vnDiagEnabled)
        return;
    std::printf("[L2D] draws=%d rate=%.1f/s drwAvg=%.2fms max=%.2f waitAvg=%.2f max=%.2f "
                "postAvg=%.2f ivAvg=%.1fms ivMax=%.1fms skipDt=%d skipScript=%d pumpBusy=%d "
                "cb=%d scriptSkip=%d cbDraw=%d scDraw=%d\n",
                st.draws, wall > 0.001 ? st.draws / wall : 0.0,
                st.drawSum / n, st.drawMax, st.waitSum / n, st.waitMax,
                st.postSum / n, st.ivSum / ni, st.ivMax,
                st.skipDt, st.skipScript, st.pumpBusy, st.cbCalls, st.scriptSkip,
                st.cbDraws, st.scriptDraws);
    std::fflush(stdout);
    st.winStart = now;
    st.draws = st.cbDraws = st.scriptDraws = 0;
    st.skipDt = st.skipScript = st.pumpBusy = st.cbCalls = st.scriptSkip = 0;
    st.drawSum = st.drawMax = st.waitSum = st.waitMax = 0;
    st.postSum = st.postMax = 0;
    st.ivSum = st.ivMax = 0;
    st.ivCount = 0;
}

void L2DPerfOnDraw(std::chrono::steady_clock::time_point tStart,
                   std::chrono::steady_clock::time_point tEnd,
                   double waitMs, double postMs)
{
    L2DPerfStats &st = g_l2dPerf;
    if (st.winStart.time_since_epoch().count() == 0)
        st.winStart = tStart;
    if (st.lastDraw.time_since_epoch().count() != 0)
    {
        const double iv = L2DMillis(st.lastDraw, tStart);
        st.ivSum += iv;
        if (iv > st.ivMax)
            st.ivMax = iv;
        ++st.ivCount;
    }
    st.lastDraw = tStart;
    const double d = L2DMillis(tStart, tEnd);
    st.drawSum += d;
    if (d > st.drawMax)
        st.drawMax = d;
    st.waitSum += waitMs;
    if (waitMs > st.waitMax)
        st.waitMax = waitMs;
    if (postMs >= 0.0)
    {
        st.postSum += postMs;
        if (postMs > st.postMax)
            st.postMax = postMs;
    }
    ++st.draws;
    if (g_l2dInScriptRender)
        ++st.scriptDraws;
    else
        ++st.cbDraws;
    L2DPerfReport(tEnd);
}
void L2DPerfPost(double postMs)
{
    if (postMs >= 0.0)
    {
        g_l2dPerf.postSum += postMs;
        if (postMs > g_l2dPerf.postMax)
            g_l2dPerf.postMax = postMs;
    }
}
} // namespace

class CubismLive2DModel; // forward
static std::vector<CubismLive2DModel*> g_activeModels;
static void EnsureContinuousHook(); // forward

// ---------------------------------------------------------------------------
// Cubism Allocator — uses standard malloc/free
// ---------------------------------------------------------------------------
namespace {

class CubismAllocator : public ICubismAllocator {
public:
    void *Allocate(const csmSizeType size) override { return std::malloc(size); }
    void Deallocate(void *mem) override { std::free(mem); }
    void *AllocateAligned(const csmSizeType size, const csmUint32 alignment) override {
        size_t offset = alignment - 1 + sizeof(void *);
        void *raw = std::malloc(size + offset);
        if (!raw) return nullptr;
        void **aligned = reinterpret_cast<void **>(
            (reinterpret_cast<size_t>(raw) + offset) & ~(size_t(alignment) - 1));
        aligned[-1] = raw;
        return aligned;
    }
    void DeallocateAligned(void *mem) override {
        if (mem) std::free(static_cast<void **>(mem)[-1]);
    }
};

static CubismAllocator s_allocator;
static bool s_cubismInitialized = false;

static csmByte *Live2DLoadShaderFile(const std::string filePath, csmSizeInt *outSize)
{
    std::string key = filePath;
    const auto slash = key.find_last_of('/');
    if (slash != std::string::npos) key = key.substr(slash + 1);
    auto it = kLive2DShaderSources.find(key);
    if (it != kLive2DShaderSources.end())
    {
        const std::string &text = it->second;
        csmByte *buf = new csmByte[text.size()];
        std::memcpy(buf, text.data(), text.size());
        if (outSize) *outSize = static_cast<csmSizeInt>(text.size());
        return buf;
    }
    if (outSize) *outSize = 0;
    spdlog::error("krkrlive2d: shader resource not found: {}", filePath);
    return nullptr;
}

static void Live2DReleaseShaderFile(csmByte *bytes)
{
    delete[] bytes;
}

void EnsureCubismInitialized() {
    if (s_cubismInitialized) return;
    CubismFramework::Option opt;
    opt.LogFunction = [](const char *msg) { spdlog::debug("Cubism: {}", msg ? msg : ""); };
    opt.LoggingLevel = CubismFramework::Option::LogLevel_Warning;
    opt.LoadFileFunction = Live2DLoadShaderFile;
    opt.ReleaseBytesFunction = Live2DReleaseShaderFile;
    CubismFramework::StartUp(&s_allocator, &opt);
    CubismFramework::Initialize();
    s_cubismInitialized = true;
    spdlog::info("krkrlive2d: Cubism SDK initialized");
}

// ---------------------------------------------------------------------------
// ZIP helper — extract ALL entries from a ZIP archive in one pass.
// Uses minizip custom IO to read directly from memory (no temp file).
// ---------------------------------------------------------------------------
using ZipArchive = std::unordered_map<std::string, std::vector<uint8_t>>;

struct MemZipStream {
    const uint8_t *data;
    size_t         size;
    size_t         pos;
};

static voidpf ZCALLBACK mem_open_func(voidpf opaque, const char *, int) {
    return opaque;
}
static uLong ZCALLBACK mem_read_func(voidpf, voidpf stream, void *buf, uLong sz) {
    auto *s = static_cast<MemZipStream *>(stream);
    size_t avail = (s->pos < s->size) ? s->size - s->pos : 0;
    size_t n = (sz < avail) ? sz : avail;
    if (n > 0) { std::memcpy(buf, s->data + s->pos, n); s->pos += n; }
    return static_cast<uLong>(n);
}
static uLong ZCALLBACK mem_write_func(voidpf, voidpf, const void *, uLong) {
    return 0;
}
static long ZCALLBACK mem_tell_func(voidpf, voidpf stream) {
    return static_cast<long>(static_cast<MemZipStream *>(stream)->pos);
}
static long ZCALLBACK mem_seek_func(voidpf, voidpf stream, uLong offset, int origin) {
    auto *s = static_cast<MemZipStream *>(stream);
    size_t newpos = 0;
    switch (origin) {
    case ZLIB_FILEFUNC_SEEK_SET: newpos = offset; break;
    case ZLIB_FILEFUNC_SEEK_CUR: newpos = s->pos + offset; break;
    case ZLIB_FILEFUNC_SEEK_END: newpos = s->size + offset; break;
    default: return -1;
    }
    if (newpos > s->size) return -1;
    s->pos = newpos;
    return 0;
}
static int ZCALLBACK mem_close_func(voidpf, voidpf) { return 0; }
static int ZCALLBACK mem_error_func(voidpf, voidpf) { return 0; }

static bool ExtractZipToMemory(const uint8_t *zipData, size_t zipSize,
                               ZipArchive &out) {
    out.clear();
    MemZipStream ms = { zipData, zipSize, 0 };

    zlib_filefunc_def funcs = {};
    funcs.zopen_file  = mem_open_func;
    funcs.zread_file  = mem_read_func;
    funcs.zwrite_file = mem_write_func;
    funcs.ztell_file  = mem_tell_func;
    funcs.zseek_file  = mem_seek_func;
    funcs.zclose_file = mem_close_func;
    funcs.zerror_file = mem_error_func;
    funcs.opaque      = &ms;

    unzFile zf = unzOpen2(nullptr, &funcs);
    if (!zf) return false;

    int ret = unzGoToFirstFile(zf);
    while (ret == UNZ_OK) {
        char name[512];
        unz_file_info info;
        unzGetCurrentFileInfo(zf, &info, name, sizeof(name), nullptr, 0, nullptr, 0);
        if (info.uncompressed_size > 0 && unzOpenCurrentFile(zf) == UNZ_OK) {
            std::vector<uint8_t> buf(info.uncompressed_size);
            int bytesRead = unzReadCurrentFile(zf, buf.data(),
                                               static_cast<unsigned>(buf.size()));
            if (bytesRead == static_cast<int>(buf.size()))
                out[std::string(name)] = std::move(buf);
            unzCloseCurrentFile(zf);
        }
        ret = unzGoToNextFile(zf);
    }
    unzClose(zf);
    return !out.empty();
}

// ---------------------------------------------------------------------------
// Load file from krkr2 storage system (XP3 / filesystem)
// ---------------------------------------------------------------------------
static bool LoadFromStorage(const ttstr &path, std::vector<uint8_t> &out) {
    try {
        tTJSBinaryStream *stream = TVPCreateStream(path, TJS_BS_READ);
        if (!stream) return false;
        tjs_uint64 size = stream->GetSize();
        out.resize(static_cast<size_t>(size));
        stream->ReadBuffer(out.data(), static_cast<tjs_uint>(size));
        delete stream;
        return true;
    } catch (...) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// Helper conversions
// ---------------------------------------------------------------------------
inline ttstr ToTTStr(const tTJSVariant &v) {
    return (v.Type() == tvtVoid) ? ttstr() : ttstr(v);
}

inline std::string ToKey(const tTJSVariant &v) { return ToTTStr(v).AsStdString(); }

inline tjs_real ToReal(const tTJSVariant &v, tjs_real fb = 0.0) {
    switch (v.Type()) {
    case tvtInteger: case tvtReal: return static_cast<tjs_real>(v);
    default: return fb;
    }
}

inline tjs_int ToInt(const tTJSVariant &v, tjs_int fb = 0) {
    switch (v.Type()) {
    case tvtInteger: return static_cast<tjs_int>(v);
    case tvtReal:    return static_cast<tjs_int>(static_cast<tjs_real>(v));
    default: return fb;
    }
}

inline void SetResultObject(tTJSVariant *r, iTJSDispatch2 *o) {
    if (r && o) *r = tTJSVariant(o, o);
}

inline iTJSDispatch2 *CreateStringArray(const std::vector<ttstr> &items) {
    iTJSDispatch2 *arr = TJSCreateArrayObject();
    if (!arr) return nullptr;
    for (tjs_int i = 0; i < static_cast<tjs_int>(items.size()); ++i) {
        tTJSVariant v(items[static_cast<size_t>(i)]);
        arr->PropSetByNum(TJS_MEMBERENSURE, i, &v, arr);
    }
    return arr;
}

inline iTJSDispatch2 *CreateIdNameDict(const ttstr &id, const ttstr &name) {
    iTJSDispatch2 *dict = TJSCreateDictionaryObject();
    if (!dict) return nullptr;
    tTJSVariant vId(id), vName(name);
    dict->PropSet(TJS_MEMBERENSURE, TJS_N("id"), nullptr, &vId, dict);
    dict->PropSet(TJS_MEMBERENSURE, TJS_N("name"), nullptr, &vName, dict);
    return dict;
}

} // namespace

// ---------------------------------------------------------------------------
// CubismLive2DModel — wraps CubismUserModel for the engine
// ---------------------------------------------------------------------------
class CubismLive2DModel : public CubismUserModel {
public:
    struct MosaicRect {
        GLint x = 0;
        GLint y = 0;
        GLsizei w = 0;
        GLsizei h = 0;
    };

    CubismLive2DModel() : CubismUserModel() {
        g_activeModels.push_back(this);
    }
    ~CubismLive2DModel() override {
        g_activeModels.erase(
            std::remove(g_activeModels.begin(), g_activeModels.end(), this),
            g_activeModels.end());
        if (useVulkan_) {
            DestroyVulkanTarget();
            return;
        }
        // 析构发生在脚本引擎销毁阶段/退出阶段，主线程当前可能没有插件 EGL
        // 上下文（Vulkan 后端无 GL 上下文）：直接调 glDelete* 会崩溃/报错退出。
        Live2DGL::Scope glScope;
        if (glScope.ok())
        {
            DestroyInternalFBO();
            ReleaseTextures();
        }
    }

    bool LoadFromL2D(const std::vector<uint8_t> &zipData, const std::string &baseName) {
        EnsureCubismInitialized();
        baseName_ = baseName;

        // 引擎 Vulkan 后端可用且启用动态渲染时，Cubism 直接用 Vulkan 渲染进
        // 引擎离屏 Target（零 CPU 回读）；否则保留旧 EGL/GLES + 异步回读路径。
        useVulkan_ = Live2DVk::Available() && Live2DVk::EnsureInit();
        std::unique_ptr<Live2DGL::Scope> glLoadScope;
        if (!useVulkan_)
            glLoadScope = std::make_unique<Live2DGL::Scope>();
        spdlog::info("krkrlive2d: renderer={}", useVulkan_ ? "vulkan(direct)" : "gles2(readback)");

        ZipArchive archive;
        if (!ExtractZipToMemory(zipData.data(), zipData.size(), archive)) {
            spdlog::error("krkrlive2d: failed to extract ZIP for {}", baseName);
            return false;
        }

        // Find and parse model3.json
        std::string modelJsonName = baseName + ".model3.json";
        auto jsonIt = archive.find(modelJsonName);
        if (jsonIt == archive.end()) {
            spdlog::error("krkrlive2d: model3.json not found in {}", modelJsonName);
            return false;
        }

        setting_ = CSM_NEW CubismModelSettingJson(jsonIt->second.data(),
                                                  static_cast<csmSizeType>(jsonIt->second.size()));
        if (!setting_) return false;

        // Load .moc3
        std::string mocName;
        if (setting_->GetModelFileName()) {
            csmString s = setting_->GetModelFileName();
            mocName = std::string(s.GetRawString());
        }
        if (mocName.empty()) mocName = baseName + ".moc3";

        auto mocIt = archive.find(mocName);
        if (mocIt == archive.end()) {
            spdlog::error("krkrlive2d: moc3 not found: {}", mocName);
            return false;
        }

        LoadModel(mocIt->second.data(), static_cast<csmSizeType>(mocIt->second.size()));
        if (!_moc || !_model) {
            spdlog::error("krkrlive2d: failed to create model from moc");
            return false;
        }

        DetectMosaicDrawables(archive);

        // Load textures
        csmInt32 texCount = setting_->GetTextureCount();
        for (csmInt32 i = 0; i < texCount; ++i) {
            std::string texPath;
            if (setting_->GetTextureFileName(i)) {
                csmString s = setting_->GetTextureFileName(i);
                texPath = std::string(s.GetRawString());
            }
            if (texPath.empty()) continue;

            std::string ktxPath = texPath;
            auto dotPos = ktxPath.rfind('.');
            if (dotPos != std::string::npos)
                ktxPath = ktxPath.substr(0, dotPos) + ".ktx";

            L2D_LOGI("tex #{}: texPath='{}' ktxPath='{}'", i, texPath, ktxPath);

            if (useVulkan_) {
                Live2DDecodedTexture decoded;
                bool ok = false;
                const char *srcKind = "none";
                auto ktxIt = archive.find(ktxPath);
                if (ktxIt != archive.end()) {
                    ok = Live2DDecodeKtxRGBA(ktxIt->second.data(), ktxIt->second.size(), &decoded);
                    if (ok) srcKind = "ktx";
                }
                if (!ok) {
                    auto texIt = archive.find(texPath);
                    if (texIt != archive.end()) {
                        ok = Live2DDecodePngRGBA(texIt->second.data(), texIt->second.size(), &decoded);
                        if (ok) srcKind = "png";
                    }
                }
                if (!ok) {
                    decoded.width = 1;
                    decoded.height = 1;
                    decoded.mips.assign(1, std::vector<uint8_t>{255, 255, 255, 255});
                    srcKind = "white";
                    L2D_LOGW("tex #{}: decode failed, using 1x1 white placeholder", i);
                }
                CubismImageVulkan img;
                if (!Live2DVk::CreateTextureRGBA(decoded, &img)) {
                    spdlog::error("krkrlive2d: Vulkan texture upload failed for tex #{}", i);
                    return false;
                }
                vkTextures_.push_back(img);
                L2D_LOGI("tex #{}: Vulkan texture {} {}x{} mips={}", i, srcKind,
                         decoded.width, decoded.height, (int)decoded.mips.size());
                continue;
            }

            GLuint texId = 0;

            auto ktxIt = archive.find(ktxPath);
            if (ktxIt != archive.end()) {
                L2D_LOGI("tex #{}: found KTX in archive ({} bytes)", i, ktxIt->second.size());
                texId = LoadKtxTexture(ktxIt->second.data(), ktxIt->second.size());
                if (texId)
                    L2D_LOGI("tex #{}: KTX loaded OK (texId={})", i, texId);
                else
                    L2D_LOGW("tex #{}: KTX load FAILED", i);
            } else {
                L2D_LOGI("tex #{}: KTX not found in archive", i);
            }

            if (!texId) {
                auto texIt = archive.find(texPath);
                if (texIt != archive.end()) {
                    L2D_LOGI("tex #{}: found PNG in archive ({} bytes)", i, texIt->second.size());
                    texId = LoadPngTexture(texIt->second.data(), texIt->second.size());
                    if (texId)
                        L2D_LOGI("tex #{}: PNG loaded OK (texId={})", i, texId);
                    else
                        L2D_LOGW("tex #{}: PNG decode FAILED", i);
                } else {
                    L2D_LOGW("tex #{}: PNG not found in archive either", i);
                }
            }

            if (!texId) {
                glGenTextures(1, &texId);
                glBindTexture(GL_TEXTURE_2D, texId);
                uint32_t white = 0xFFFFFFFF;
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0,
                             GL_RGBA, GL_UNSIGNED_BYTE, &white);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glBindTexture(GL_TEXTURE_2D, 0);
                L2D_LOGW("tex #{}: using 1x1 white placeholder", i);
            }

            textureIds_.push_back(texId);
        }

        const int canvasW = (int)std::max<float>(1.0f, GetModel()->GetCanvasWidthPixel());
        const int canvasH = (int)std::max<float>(1.0f, GetModel()->GetCanvasHeightPixel());
        fboW_ = canvasW;
        fboH_ = canvasH;
        if (useVulkan_) {
            // 呈现线程可能同时在提交队列：渲染器初始化会做一次性命令提交，
            // 用合成器锁串行化。
            krkrsdl3::tTVPCompositorLock initLock;
            Live2DVk::PrepareExtent(canvasW, canvasH);
            g_useVulkanRenderer = true;
            CreateRenderer(static_cast<csmUint32>(canvasW), static_cast<csmUint32>(canvasH));
            g_useVulkanRenderer = false;
            auto *renderer = GetRenderer<Rendering::CubismRenderer_Vulkan>();
            if (!renderer) {
                spdlog::error("krkrlive2d: failed to create Vulkan renderer");
                return false;
            }
            for (int i = 0; i < static_cast<int>(vkTextures_.size()); ++i)
                renderer->BindTexture(vkTextures_[static_cast<size_t>(i)]);
            renderer->SetMvpMatrix(&projMatrix_);
            renderer->IsPremultipliedAlpha(false);
        } else {
            CreateRenderer(static_cast<csmUint32>(canvasW), static_cast<csmUint32>(canvasH));
            auto *renderer = GetRenderer<Rendering::CubismRenderer_OpenGLES2>();
            if (!renderer) {
                spdlog::error("krkrlive2d: failed to create renderer");
                return false;
            }
            for (int i = 0; i < static_cast<int>(textureIds_.size()); ++i)
                renderer->BindTexture(static_cast<csmUint32>(i),
                                      textureIds_[static_cast<size_t>(i)]);
            renderer->SetMvpMatrix(&projMatrix_);
            renderer->IsPremultipliedAlpha(false);
        }

        csmInt32 eyeBlinkCount = setting_->GetEyeBlinkParameterCount();
        for (csmInt32 i = 0; i < eyeBlinkCount; ++i) {
            CubismIdHandle pid = setting_->GetEyeBlinkParameterId(i);
            if (pid) _eyeBlinkIds.PushBack(pid);
        }
        if (_eyeBlinkIds.GetSize() > 0) {
            _eyeBlink = CubismEyeBlink::Create(setting_);
        }
        csmInt32 lipSyncCount = setting_->GetLipSyncParameterCount();
        for (csmInt32 i = 0; i < lipSyncCount; ++i) {
            CubismIdHandle pid = setting_->GetLipSyncParameterId(i);
            if (pid) _lipSyncIds.PushBack(pid);
        }

        // Load motions
        csmInt32 groupCount = setting_->GetMotionGroupCount();
        for (csmInt32 g = 0; g < groupCount; ++g) {
            const csmChar *group = setting_->GetMotionGroupName(g);
            if (!group) continue;
            csmInt32 motionCount = setting_->GetMotionCount(group);
            for (csmInt32 m = 0; m < motionCount; ++m) {
                const csmChar *motionFile = setting_->GetMotionFileName(group, m);
                if (!motionFile) continue;
                std::string motionPath(motionFile);
                auto motionIt = archive.find(motionPath);
                if (motionIt != archive.end()) {
                    CubismMotion *motion = static_cast<CubismMotion *>(
                        CubismMotion::Create(motionIt->second.data(),
                                            static_cast<csmSizeType>(motionIt->second.size())));
                    if (motion) {
                        csmFloat32 fadeIn = setting_->GetMotionFadeInTimeValue(group, m);
                        csmFloat32 fadeOut = setting_->GetMotionFadeOutTimeValue(group, m);
                        if (fadeIn >= 0.f) motion->SetFadeInTime(fadeIn);
                        if (fadeOut >= 0.f) motion->SetFadeOutTime(fadeOut);
                        motion->SetEffectIds(_eyeBlinkIds, _lipSyncIds);
                        std::string key = std::string(group) + "_" + std::to_string(m);
                        motions_[key] = motion;
                    }
                }
            }
        }

        if (_motionManager && !motions_.empty()) {
            auto it = motions_.begin();
            _motionManager->StartMotionPriority(it->second, false, 1);
            spdlog::debug("krkrlive2d: auto-started motion '{}'", it->first);
        }

        loaded_ = true;
        if (!useVulkan_)
            EnsureBlitProgram();
        EnsureContinuousHook();
        spdlog::info("krkrlive2d: model loaded: {} ({} parts, {} drawables, {} textures, {} motions) "
                     "canvas={}x{} canvasPx={}x{} ppu={}",
                     baseName,
                     GetModel()->GetPartCount(),
                     GetModel()->GetDrawableCount(),
                     texCount,
                     static_cast<int>(motions_.size()),
                     GetModel()->GetCanvasWidth(),
                     GetModel()->GetCanvasHeight(),
                     static_cast<int>(GetModel()->GetCanvasWidthPixel()),
                     static_cast<int>(GetModel()->GetCanvasHeightPixel()),
                     GetModel()->GetPixelsPerUnit());
        return true;
    }

    bool UsesVulkan() const { return useVulkan_; }

    void DestroyVulkanTarget() {
        gpuSource_.Detach();
        if (vkTarget_) {
            auto *backend = krkrsdl3::TVPGetRenderBackend();
            if (backend) {
                krkrsdl3::tTVPCompositorLock lock;
                Live2DVk::WaitPresentIdle();
                Live2DVk::WaitQueueIdle();
                backend->DestroyTarget(vkTarget_);
            }
            vkTarget_ = nullptr;
            vkTargetW_ = vkTargetH_ = 0;
        }
    }

    void EnsureVulkanTarget(int w, int h) {
        if (vkTarget_ && vkTargetW_ == w && vkTargetH_ == h) return;
        auto *backend = krkrsdl3::TVPGetRenderBackend();
        if (!backend) return;
        DestroyVulkanTarget();
        krkrsdl3::tTVPCompositorLock lock;
        vkTarget_ = backend->CreateTarget(w, h);
        if (vkTarget_) {
            vkTargetW_ = w;
            vkTargetH_ = h;
            spdlog::info("krkrlive2d: created Vulkan target {}x{}", w, h);
        }
    }

    static void MaterializeCb(void *opaque, tTJSNI_BaseLayer *layer) {
        auto *self = static_cast<CubismLive2DModel *>(opaque);
        if (self && layer) self->MaterializeLayer(layer);
    }

    void MaterializeLayer(tTJSNI_BaseLayer *layer) {
        if (!vkTarget_ || !layer) return;
        auto *backend = krkrsdl3::TVPGetRenderBackend();
        if (!backend) return;
        krkrsdl3::tTVPCompositorLock lock;
        Live2DVk::WaitPresentIdle();
        Live2DVk::WaitQueueIdle();
        int pitch = 0;
        uint8_t *src = backend->LockTarget(vkTarget_, pitch);
        if (!src) return;
        tjs_int lw = layer->GetImageWidth();
        tjs_int lh = layer->GetImageHeight();
        if (lw <= 0 || lh <= 0) {
            layer->SetImageSize(vkTargetW_, vkTargetH_);
            lw = layer->GetImageWidth();
            lh = layer->GetImageHeight();
        }
        const int copyW = std::min(vkTargetW_, (int)lw);
        const int copyH = std::min(vkTargetH_, (int)lh);
        uint8_t *dst = (uint8_t *)layer->GetMainImagePixelBufferForWrite();
        const int dstPitch = layer->GetMainImagePixelBufferPitch();
        if (dst && dstPitch > 0 && pitch > 0 && copyW > 0 && copyH > 0) {
            for (int y = 0; y < copyH; ++y)
                std::memcpy(dst + (size_t)y * dstPitch, src + (size_t)y * pitch,
                            (size_t)copyW * 4);
        }
        backend->UnlockTarget(vkTarget_);
        layer->SetImageModified(true);
        tTVPRect rc(0, 0, copyW, copyH);
        layer->Update(rc);
    }

    bool UpdateVulkan() {
        if (!loaded_ || !GetModel() || !useVulkan_) return false;
        // 主窗口已被关闭/销毁（退出流程中 TVPDeliverContinuousEvent 仍可能在本帧
        // 末尾被派发一次）：此时图层树正在失效/释放，绝不能再触碰图层 Update。
        if (TVPGetWindowCount() <= 0) return false;
        const auto tStart = std::chrono::steady_clock::now();
        auto now = tStart;
        float dt = 0.016f;
        if (lastUpdateTime_.time_since_epoch().count() > 0) {
            dt = std::chrono::duration<float>(now - lastUpdateTime_).count();
            constexpr float kMinFrameInterval = 0.015f;
            if (dt < kMinFrameInterval)
                return false;
            if (dt > 0.1f) dt = 0.1f;
        }
        lastUpdateTime_ = now;

        GetModel()->LoadParameters();
        if (_motionManager && _motionManager->IsFinished() && !motions_.empty()) {
            auto it = motions_.begin();
            _motionManager->StartMotionPriority(it->second, false, 1);
        }
        if (_motionManager) _motionManager->UpdateMotion(GetModel(), dt);
        GetModel()->SaveParameters();
        if (_eyeBlink) _eyeBlink->UpdateParameters(GetModel(), dt);
        GetModel()->Update();
        UpdateMosaicPartOpacity();

        int canvasW = (int)GetModel()->GetCanvasWidthPixel();
        int canvasH = (int)GetModel()->GetCanvasHeightPixel();
        if (canvasW <= 0) canvasW = 1920;
        if (canvasH <= 0) canvasH = 1080;

        tTJSNI_BaseLayer *layer = ResolveBaseLayer(KrkrGLES_GetRegisteredLayer());
        tTJSNI_BaseLayer *bindLayer = nullptr;
        if (layer) {
            bindLayer = layer->FindVisibleAliasLayer();
            if (!bindLayer) bindLayer = layer;
            if (bindLayer->IsShutdown()) bindLayer = nullptr;
        }
        // 窗口关闭/销毁后图层可能已失效：不再触碰图层，也不继续提交 Live2D 绘制
        if (!layer || !bindLayer) return false;
        // GPU 合成器要求 GpuSource 纹理尺寸与图层 MainImage 一致，否则会回退采样
        // 图层自己的 CPU 纹理（没有新像素 → Live2D 不显示）。因此优先用图层尺寸
        // 作为渲染目标尺寸；图层还没有尺寸时按模型 canvas 尺寸并设置图层尺寸。
        int targetW = canvasW, targetH = canvasH;
        bool setLayerSize = false;
        if (bindLayer) {
            const int lw = (int)bindLayer->GetImageWidth();
            const int lh = (int)bindLayer->GetImageHeight();
            if (lw <= 0 || lh <= 0) {
                setLayerSize = true;
            } else {
                if (lw != canvasW || lh != canvasH) {
                    static bool sWarned = false;
                    if (!sWarned) {
                        sWarned = true;
                        spdlog::warn("krkrlive2d: layer image {}x{} differs from canvas {}x{} (rendering at layer size)",
                                     lw, lh, canvasW, canvasH);
                    }
                }
                targetW = lw;
                targetH = lh;
            }
        }
        EnsureVulkanTarget(targetW, targetH);
        if (!vkTarget_) return false;

        auto *backend = krkrsdl3::TVPGetRenderBackend();
        if (!backend) return false;
        krkrsdl3::tTVPCompositorLock lock;
        Live2DVk::WaitPresentIdle();
        krkrsdl3::TVPTargetVulkanInfo tinfo{};
        if (!backend->GetTargetVulkanInfo(vkTarget_, &tinfo) ||
            !tinfo.image || !tinfo.imageView)
            return false;
        Rendering::CubismRenderer_Vulkan::SetRenderTarget(
            (VkImage)tinfo.image, (VkImageView)tinfo.imageView,
            (VkFormat)tinfo.format, VkExtent2D{(uint32_t)targetW, (uint32_t)targetH});

        auto *renderer = GetRenderer<Rendering::CubismRenderer_Vulkan>();
        if (!renderer) return false;
        UpdateProjection(targetW, targetH);
        renderer->SetMvpMatrix(&projMatrix_);
        renderer->DrawModel();

        // 把渲染完成的引擎 Target 绑定到图层 GPU 源（零回读）
        if (bindLayer) {
            void *tex = backend->GetTargetTexture(vkTarget_);
            if (tex) {
                if (setLayerSize)
                    bindLayer->SetImageSize(targetW, targetH);
                gpuSource_.SetMaterialize(&CubismLive2DModel::MaterializeCb, this);
                gpuSource_.Attach(bindLayer);
                gpuSource_.SetFlipY(false);
                gpuSource_.SetTexture(tex, targetW, targetH);
                bindLayer->SetImageModified(true);
                tTVPRect rc(0, 0, targetW, targetH);
                bindLayer->Update(rc);
                if (!vkActiveLogged_) {
                    vkActiveLogged_ = true;
                    spdlog::info("krkrlive2d: Vulkan direct render active (target {}x{} layer={} gray={} engineTex={})",
                                 targetW, targetH, (void *)bindLayer,
                                 (void *)backend->GetTargetTexture(vkTarget_), tex);
                }
            }
        } else if (!vkNoLayerWarned_) {
            vkNoLayerWarned_ = true;
            spdlog::warn("krkrlive2d: Vulkan render target ready but no registered layer yet");
        }
        L2DPerfOnDraw(tStart, std::chrono::steady_clock::now(), 0.0, -1.0);
        return true;
    }

    bool UpdateAndDrawVulkan() {
        if (!loaded_ || !GetModel()) return false;
        return UpdateVulkan();
    }

    void MarkScriptDriven(std::chrono::steady_clock::time_point now) {
        lastScriptRenderTime_ = now;
    }

    bool IsScriptDrivenActive(std::chrono::steady_clock::time_point now) const {
        if (lastScriptRenderTime_.time_since_epoch().count() == 0) return false;
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   now - lastScriptRenderTime_).count() < 250;
    }

    bool ContinuousUpdate(GLint savedFBO, const GLint savedVP[4]) {
        if (!loaded_ || !GetModel()) return false;
        const auto tStart = std::chrono::steady_clock::now();
        // 非阻塞取回上一帧读回：后台仍在读回时直接跳过本帧渲染/新任务，
        // 主线程不再等待 8MB glReadPixels（此前约 15ms 阻塞主导帧间隔）。
        const int pump = Live2DTryPumpPreviousReadback(KrkrGLES_GetRegisteredLayer());
        if (pump == 1) {
            ++g_l2dPerf.pumpBusy;
            return false;
        }

        auto now = std::chrono::steady_clock::now();
        float dt = 0.016f;
        if (lastUpdateTime_.time_since_epoch().count() > 0) {
            dt = std::chrono::duration<float>(now - lastUpdateTime_).count();
            // 帧率上限：逻辑循环 ~1kHz，原来 2ms 下限意味着最高 500fps 地重复
            // Cubism 更新 + 全屏 GL 绘制 + GPU 同步，既浪费 CPU/GPU 又让帧间隔抖动。
            // 按 60Hz 显示对齐到 ~15ms 最小间隔（上限 ~66fps）。
            constexpr float kMinFrameInterval = 0.015f;
            if (dt < kMinFrameInterval) {
                if (g_l2dInScriptRender) ++g_l2dPerf.skipScript;
                else ++g_l2dPerf.skipDt;
                return false;
            }
            if (dt > 0.1f) dt = 0.1f;
        }
        lastUpdateTime_ = now;

        GetModel()->LoadParameters();
        if (_motionManager && _motionManager->IsFinished() && !motions_.empty()) {
            auto it = motions_.begin();
            _motionManager->StartMotionPriority(it->second, false, 1);
        }
        if (_motionManager) _motionManager->UpdateMotion(GetModel(), dt);
        GetModel()->SaveParameters();
        if (_eyeBlink) _eyeBlink->UpdateParameters(GetModel(), dt);
        GetModel()->Update();
        UpdateMosaicPartOpacity();

        GLsizei canvasW = static_cast<GLsizei>(GetModel()->GetCanvasWidthPixel());
        GLsizei canvasH = static_cast<GLsizei>(GetModel()->GetCanvasHeightPixel());
        if (canvasW <= 0) canvasW = 1920;
        if (canvasH <= 0) canvasH = 1080;
        EnsureInternalFBO(canvasW, canvasH);
        // 外部共享纹理即将被 GL 写入：先等待后端此前对该纹理的合成采样完成
        const auto tWait0 = std::chrono::steady_clock::now();
        Live2DWaitExternalTextureIdle();
        const double waitMs = L2DMillis(tWait0, std::chrono::steady_clock::now());

        glBindFramebuffer(GL_FRAMEBUFFER, internalFbo_);
        glViewport(0, 0, fboW_, fboH_);
        glClearColor(0.f, 0.f, 0.f, 0.f);
        glClear(GL_COLOR_BUFFER_BIT);

        auto *renderer = GetRenderer<Rendering::CubismRenderer_OpenGLES2>();
        if (renderer) {
            UpdateProjection();
            renderer->SetMvpMatrix(&projMatrix_);
            renderer->DrawModel();
        }
        ApplyMosaicPostEffect();

        g_live2dRenderTarget = { internalFbo_, fboTex_, fboW_, fboH_ };

        glBindFramebuffer(GL_FRAMEBUFFER, savedFBO);
        glViewport(savedVP[0], savedVP[1], savedVP[2], savedVP[3]);
        L2DPerfOnDraw(tStart, std::chrono::steady_clock::now(), waitMs, -1.0);
        return true;
    }

    void BlitOverlay(GLint curFBO, const GLint vp[4]) {
        if (!loaded_ || !internalFbo_ || !fboTex_) return;
        BlitFBOToTarget(curFBO, vp[0], vp[1], vp[2], vp[3]);
    }

    bool UpdateAndDraw(GLint savedFBO, const GLint savedVP[4]) {
        if (!loaded_ || !GetModel()) return false;
        return ContinuousUpdate(savedFBO, savedVP);
    }

    void UpdateProjection(int targetW = 0, int targetH = 0) {
        CubismMatrix44 proj;
        proj.LoadIdentity();

        if (GetModel() && _modelMatrix) {
            float cw = GetModel()->GetCanvasWidth();
            float ch = GetModel()->GetCanvasHeight();
            if (cw > 0.f && ch > 0.f) {
                // _modelMatrix SetHeight(2.0) maps model to NDC height [-1,1],
                // width to [-cw/ch, cw/ch]. FBO aspect matches model aspect,
                // so scale X by ch/cw to fit width into [-1,1].
                float sx = 1.0f;
                // 目标尺寸（图层 Image 尺寸）与模型 canvas 比例不同时按比例修正，
                // 保持像素为正方形（通常两者都是 1920x1080）。
                if (targetW > 0 && targetH > 0) {
                    const float canvasAspect = cw / ch;
                    const float targetAspect = (float)targetW / (float)targetH;
                    if (std::fabs(targetAspect - canvasAspect) > 1e-4f)
                        sx = canvasAspect / targetAspect;
                }
                proj.Scale((ch / cw) * sx, 1.0f);
            }
            proj.MultiplyByMatrix(_modelMatrix);
        }

        projMatrix_ = proj;
    }

    void SetRenderSize(int w, int h) {
        renderWidth_ = w;
        renderHeight_ = h;
    }

    void StartMotionByIndex(const std::string &group, int index) {
        std::string key = group + "_" + std::to_string(index);
        auto it = motions_.find(key);
        if (it != motions_.end() && _motionManager) {
            _motionManager->StartMotionPriority(it->second, false, 2);
        }
    }

    bool IsLoaded() const { return loaded_; }

    void SetMosaicSize(float x, float y) {
        mosaicSizeX_ = x;
        mosaicSizeY_ = y;
    }

    bool HasMosaicDrawables() const { return !mosaicDrawableIndices_.empty(); }

private:
    static bool EqualsAsciiIgnoreCase(const char *lhs, const char *rhs) {
        if (!lhs || !rhs) return false;
        while (*lhs && *rhs) {
            if (std::tolower(static_cast<unsigned char>(*lhs)) !=
                std::tolower(static_cast<unsigned char>(*rhs)))
                return false;
            ++lhs;
            ++rhs;
        }
        return *lhs == '\0' && *rhs == '\0';
    }

    void DetectMosaicDrawables(const ZipArchive &archive) {
        mosaicDrawableIndices_.clear();
        mosaicParentPartIndices_.clear();
        mosaicParentOpacityDefaults_.clear();
        mosaicRects_.clear();
        mosaicCpuScratch_.clear();

        if (GetModel()) {
            GetModel()->ClearDrawableForceHiddenFlags();
        }
        if (!GetModel() || !setting_) return;

        std::string userDataPath;
        if (setting_->GetUserDataFile()) {
            csmString s = setting_->GetUserDataFile();
            userDataPath = s.GetRawString();
        }
        if (userDataPath.empty()) userDataPath = baseName_ + ".userdata3.json";

        auto userDataIt = archive.find(userDataPath);
        if (userDataIt == archive.end()) {
            const size_t slash = userDataPath.find_last_of("/\\");
            if (slash != std::string::npos) {
                userDataIt = archive.find(userDataPath.substr(slash + 1));
            }
        }
        if (userDataIt == archive.end()) return;

        CubismModelUserData *userData = CubismModelUserData::Create(
            userDataIt->second.data(),
            static_cast<csmSizeInt>(userDataIt->second.size()));
        if (!userData) return;

        std::unordered_set<csmInt32> drawableSet;
        std::unordered_set<csmInt32> partSet;
        const auto &nodes = userData->GetArtMeshUserDatas();
        for (csmUint32 i = 0; i < nodes.GetSize(); ++i) {
            const auto *node = nodes[i];
            if (!node) continue;
            if (!EqualsAsciiIgnoreCase(node->Value.GetRawString(), "mosaic")) continue;

            const csmInt32 drawableIndex = GetModel()->GetDrawableIndex(node->TargetId);
            if (drawableIndex < 0) continue;

            if (drawableSet.insert(drawableIndex).second) {
                mosaicDrawableIndices_.push_back(drawableIndex);
            }

            const csmInt32 partIndex =
                GetModel()->GetDrawableParentPartIndex(static_cast<csmUint32>(drawableIndex));
            if (partIndex >= 0 && partSet.insert(partIndex).second) {
                mosaicParentPartIndices_.push_back(partIndex);
                mosaicParentOpacityDefaults_[partIndex] = GetModel()->GetPartOpacity(partIndex);
            }
        }

        CubismModelUserData::Delete(userData);

        if (!mosaicDrawableIndices_.empty()) {
            spdlog::info("krkrlive2d: detected {} mosaic drawables ({} parent parts) in {}",
                         static_cast<int>(mosaicDrawableIndices_.size()),
                         static_cast<int>(mosaicParentPartIndices_.size()),
                         baseName_);
        }
    }

    bool IsMosaicEnabled() const {
        if (mosaicDrawableIndices_.empty()) return false;
        const float x = (mosaicSizeX_ > 0.0f) ? mosaicSizeX_ : mosaicSizeY_;
        const float y = (mosaicSizeY_ > 0.0f) ? mosaicSizeY_ : mosaicSizeX_;
        return x >= 2.0f || y >= 2.0f;
    }

    int GetMosaicBlockX() const {
        float v = (mosaicSizeX_ > 0.0f) ? mosaicSizeX_ : mosaicSizeY_;
        if (v < 1.0f) v = 1.0f;
        int iv = static_cast<int>(std::lround(v));
        if (iv < 1) iv = 1;
        if (iv > 256) iv = 256;
        return iv;
    }

    int GetMosaicBlockY() const {
        float v = (mosaicSizeY_ > 0.0f) ? mosaicSizeY_ : mosaicSizeX_;
        if (v < 1.0f) v = 1.0f;
        int iv = static_cast<int>(std::lround(v));
        if (iv < 1) iv = 1;
        if (iv > 256) iv = 256;
        return iv;
    }

    void UpdateMosaicPartOpacity() {
        if (!GetModel()) return;
        // Mosaic effect is disabled globally; always hide mosaic-tagged overlay meshes.
        const bool hideSourceMesh = !mosaicEffectEnabled_ || IsMosaicEnabled();
        for (csmInt32 drawableIndex : mosaicDrawableIndices_) {
            if (drawableIndex < 0) continue;
            GetModel()->SetDrawableForceHidden(drawableIndex, hideSourceMesh);
        }

        if (mosaicParentPartIndices_.empty()) return;
        for (csmInt32 partIndex : mosaicParentPartIndices_) {
            if (partIndex < 0) continue;
            auto it = mosaicParentOpacityDefaults_.find(partIndex);
            GetModel()->SetPartOpacity(partIndex,
                                       (it != mosaicParentOpacityDefaults_.end())
                                           ? it->second
                                           : 1.0f);
        }
    }

    static bool RectsOverlapOrTouch(const MosaicRect &a, const MosaicRect &b, GLint pad) {
        const GLint ax1 = a.x + a.w + pad;
        const GLint ay1 = a.y + a.h + pad;
        const GLint bx1 = b.x + b.w + pad;
        const GLint by1 = b.y + b.h + pad;
        return !(ax1 < b.x || bx1 < a.x || ay1 < b.y || by1 < a.y);
    }

    static MosaicRect MergeRects(const MosaicRect &a, const MosaicRect &b) {
        const GLint x0 = std::min(a.x, b.x);
        const GLint y0 = std::min(a.y, b.y);
        const GLint x1 = std::max(a.x + a.w, b.x + b.w);
        const GLint y1 = std::max(a.y + a.h, b.y + b.h);
        MosaicRect r;
        r.x = x0;
        r.y = y0;
        r.w = x1 - x0;
        r.h = y1 - y0;
        return r;
    }

    void CollectMosaicRects() {
        mosaicRects_.clear();
        auto *model = GetModel();
        if (!model || mosaicDrawableIndices_.empty() || fboW_ <= 0 || fboH_ <= 0) return;

        constexpr GLint pad = 2;
        for (const csmInt32 drawableIndex : mosaicDrawableIndices_) {
            if (drawableIndex < 0 || drawableIndex >= model->GetDrawableCount()) continue;

            const csmInt32 vertexCount = model->GetDrawableVertexCount(drawableIndex);
            const Live2D::Cubism::Core::csmVector2 *positions =
                model->GetDrawableVertexPositions(drawableIndex);
            if (vertexCount <= 0 || !positions) continue;

            float minX = std::numeric_limits<float>::max();
            float minY = std::numeric_limits<float>::max();
            float maxX = std::numeric_limits<float>::lowest();
            float maxY = std::numeric_limits<float>::lowest();

            for (csmInt32 i = 0; i < vertexCount; ++i) {
                const float ndcX = projMatrix_.TransformX(positions[i].X);
                const float ndcY = projMatrix_.TransformY(positions[i].Y);
                const float px = (ndcX * 0.5f + 0.5f) * static_cast<float>(fboW_);
                const float py = (ndcY * 0.5f + 0.5f) * static_cast<float>(fboH_);
                minX = std::min(minX, px);
                minY = std::min(minY, py);
                maxX = std::max(maxX, px);
                maxY = std::max(maxY, py);
            }

            if (maxX <= minX || maxY <= minY) continue;

            const GLint x0 = std::max<GLint>(0, static_cast<GLint>(std::floor(minX)) - pad);
            const GLint y0 = std::max<GLint>(0, static_cast<GLint>(std::floor(minY)) - pad);
            const GLint x1 = std::min<GLint>(fboW_, static_cast<GLint>(std::ceil(maxX)) + pad);
            const GLint y1 = std::min<GLint>(fboH_, static_cast<GLint>(std::ceil(maxY)) + pad);
            if (x1 <= x0 || y1 <= y0) continue;

            MosaicRect rect;
            rect.x = x0;
            rect.y = y0;
            rect.w = x1 - x0;
            rect.h = y1 - y0;
            mosaicRects_.push_back(rect);
        }

        // Merge touching/overlapping rects to reduce readback/update count.
        bool merged = true;
        while (merged) {
            merged = false;
            for (size_t i = 0; i < mosaicRects_.size() && !merged; ++i) {
                for (size_t j = i + 1; j < mosaicRects_.size(); ++j) {
                    if (!RectsOverlapOrTouch(mosaicRects_[i], mosaicRects_[j], 2)) continue;
                    mosaicRects_[i] = MergeRects(mosaicRects_[i], mosaicRects_[j]);
                    mosaicRects_.erase(mosaicRects_.begin() + j);
                    merged = true;
                    break;
                }
            }
        }
    }

    void EnsureMosaicProgram() {
        if (mosaicProgram_ || !mosaicGpuEnabled_) return;
        const char *vs =
            "#version 100\n"
            "attribute vec2 a_pos;\n"
            "varying vec2 v_uv;\n"
            "void main() {\n"
            "  gl_Position = vec4(a_pos, 0.0, 1.0);\n"
            "  v_uv = a_pos * 0.5 + 0.5;\n"
            "}\n";
        const char *fs =
            "#version 100\n"
            "precision mediump float;\n"
            "varying vec2 v_uv;\n"
            "uniform sampler2D u_tex;\n"
            "uniform vec2 u_texSize;\n"
            "uniform vec2 u_blockSize;\n"
            "uniform vec2 u_uvOffset;\n"
            "uniform vec2 u_uvScale;\n"
            "void main() {\n"
            "  vec2 uv = u_uvOffset + v_uv * u_uvScale;\n"
            "  vec2 block = max(u_blockSize, vec2(1.0));\n"
            "  vec2 pix = floor((uv * u_texSize) / block) * block + 0.5 * block;\n"
            "  vec2 suv = clamp(pix / u_texSize, vec2(0.0), vec2(1.0));\n"
            "  gl_FragColor = texture2D(u_tex, suv);\n"
            "}\n";
        GLuint vsh = glCreateShader(GL_VERTEX_SHADER);
        if (!vsh) {
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: disable GPU mosaic (create vertex shader failed)");
            return;
        }
        glShaderSource(vsh, 1, &vs, nullptr);
        glCompileShader(vsh);
        GLint vCompiled = GL_FALSE;
        glGetShaderiv(vsh, GL_COMPILE_STATUS, &vCompiled);
        GLuint fsh = glCreateShader(GL_FRAGMENT_SHADER);
        if (!fsh) {
            glDeleteShader(vsh);
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: disable GPU mosaic (create fragment shader failed)");
            return;
        }
        glShaderSource(fsh, 1, &fs, nullptr);
        glCompileShader(fsh);
        GLint fCompiled = GL_FALSE;
        glGetShaderiv(fsh, GL_COMPILE_STATUS, &fCompiled);
        if (vCompiled != GL_TRUE || fCompiled != GL_TRUE) {
            glDeleteShader(vsh);
            glDeleteShader(fsh);
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: disable GPU mosaic (shader compile failed)");
            return;
        }
        mosaicProgram_ = glCreateProgram();
        if (!mosaicProgram_) {
            glDeleteShader(vsh);
            glDeleteShader(fsh);
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: disable GPU mosaic (create program failed)");
            return;
        }
        glAttachShader(mosaicProgram_, vsh);
        glAttachShader(mosaicProgram_, fsh);
        glBindAttribLocation(mosaicProgram_, 0, "a_pos");
        glLinkProgram(mosaicProgram_);
        glDeleteShader(vsh);
        glDeleteShader(fsh);
        GLint linked = GL_FALSE;
        glGetProgramiv(mosaicProgram_, GL_LINK_STATUS, &linked);
        if (linked != GL_TRUE) {
            glDeleteProgram(mosaicProgram_);
            mosaicProgram_ = 0;
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: disable GPU mosaic (program link failed)");
            return;
        }
        mosaicLocPos_ = glGetAttribLocation(mosaicProgram_, "a_pos");
        mosaicLocTex_ = glGetUniformLocation(mosaicProgram_, "u_tex");
        mosaicLocTexSize_ = glGetUniformLocation(mosaicProgram_, "u_texSize");
        mosaicLocBlock_ = glGetUniformLocation(mosaicProgram_, "u_blockSize");
        mosaicLocUvOffset_ = glGetUniformLocation(mosaicProgram_, "u_uvOffset");
        mosaicLocUvScale_ = glGetUniformLocation(mosaicProgram_, "u_uvScale");
        if (mosaicLocPos_ < 0 || mosaicLocTex_ < 0 || mosaicLocTexSize_ < 0 ||
            mosaicLocBlock_ < 0 || mosaicLocUvOffset_ < 0 || mosaicLocUvScale_ < 0) {
            glDeleteProgram(mosaicProgram_);
            mosaicProgram_ = 0;
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: disable GPU mosaic (uniform/attrib lookup failed)");
        }
    }

    void EnsureMosaicSourceTexture(GLsizei w, GLsizei h) {
        if (w <= 0 || h <= 0 || !mosaicGpuEnabled_) return;
        if (!mosaicSrcTex_) glGenTextures(1, &mosaicSrcTex_);
        if (!mosaicSrcTex_) {
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: disable GPU mosaic (create source texture failed)");
            return;
        }
        glBindTexture(GL_TEXTURE_2D, mosaicSrcTex_);
        if (mosaicTexW_ != w || mosaicTexH_ != h) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            mosaicTexW_ = w;
            mosaicTexH_ = h;
        }
        if (glGetError() != GL_NO_ERROR) {
            glBindTexture(GL_TEXTURE_2D, 0);
            glDeleteTextures(1, &mosaicSrcTex_);
            mosaicSrcTex_ = 0;
            mosaicTexW_ = mosaicTexH_ = 0;
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: disable GPU mosaic (source texture upload failed)");
            return;
        }
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    bool ApplyMosaicPostEffectGPU() {
        if (!mosaicGpuEnabled_) return false;
        EnsureMosaicProgram();
        EnsureMosaicSourceTexture(fboW_, fboH_);
        if (!mosaicProgram_ || !mosaicSrcTex_) return false;

        while (glGetError() != GL_NO_ERROR) {}
        glBindFramebuffer(GL_FRAMEBUFFER, internalFbo_);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, mosaicSrcTex_);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, fboW_, fboH_);
        if (glGetError() != GL_NO_ERROR) {
            glBindTexture(GL_TEXTURE_2D, 0);
            glUseProgram(0);
            if (mosaicProgram_) { glDeleteProgram(mosaicProgram_); mosaicProgram_ = 0; }
            if (mosaicSrcTex_) { glDeleteTextures(1, &mosaicSrcTex_); mosaicSrcTex_ = 0; }
            mosaicTexW_ = mosaicTexH_ = 0;
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: GPU mosaic failed at copy stage, switching to CPU");
            return false;
        }

        glUseProgram(mosaicProgram_);
        glUniform1i(mosaicLocTex_, 0);
        glUniform2f(mosaicLocTexSize_, static_cast<float>(fboW_), static_cast<float>(fboH_));
        glUniform2f(mosaicLocBlock_, static_cast<float>(GetMosaicBlockX()),
                    static_cast<float>(GetMosaicBlockY()));

        glDisable(GL_BLEND);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);

        static const float quad[] = { -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f, 1.f };
        glEnableVertexAttribArray(mosaicLocPos_);
        glVertexAttribPointer(mosaicLocPos_, 2, GL_FLOAT, GL_FALSE, 0, quad);

        for (const auto &rect : mosaicRects_) {
            if (rect.w <= 0 || rect.h <= 0) continue;
            glViewport(rect.x, rect.y, rect.w, rect.h);
            const float uvOffsetX = static_cast<float>(rect.x) / static_cast<float>(fboW_);
            const float uvOffsetY = static_cast<float>(rect.y) / static_cast<float>(fboH_);
            const float uvScaleX = static_cast<float>(rect.w) / static_cast<float>(fboW_);
            const float uvScaleY = static_cast<float>(rect.h) / static_cast<float>(fboH_);
            glUniform2f(mosaicLocUvOffset_, uvOffsetX, uvOffsetY);
            glUniform2f(mosaicLocUvScale_, uvScaleX, uvScaleY);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }

        const bool ok = (glGetError() == GL_NO_ERROR);
        glDisableVertexAttribArray(mosaicLocPos_);
        glBindTexture(GL_TEXTURE_2D, 0);
        glUseProgram(0);
        if (!ok) {
            if (mosaicProgram_) { glDeleteProgram(mosaicProgram_); mosaicProgram_ = 0; }
            if (mosaicSrcTex_) { glDeleteTextures(1, &mosaicSrcTex_); mosaicSrcTex_ = 0; }
            mosaicTexW_ = mosaicTexH_ = 0;
            mosaicGpuEnabled_ = false;
            spdlog::warn("krkrlive2d: GPU mosaic failed at draw stage, switching to CPU");
        }
        return ok;
    }

    void ApplyMosaicPostEffectCPU() {
        if (!internalFbo_ || !fboTex_) return;

        const int blockX = GetMosaicBlockX();
        const int blockY = GetMosaicBlockY();
        if (blockX <= 1 && blockY <= 1) return;

        GLint prevPack = 4;
        GLint prevUnpack = 4;
        glGetIntegerv(GL_PACK_ALIGNMENT, &prevPack);
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &prevUnpack);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glBindTexture(GL_TEXTURE_2D, fboTex_);

        for (const auto &rect : mosaicRects_) {
            if (rect.w <= 0 || rect.h <= 0) continue;

            const size_t pixCount = static_cast<size_t>(rect.w) * static_cast<size_t>(rect.h);
            const size_t byteCount = pixCount * 4u;
            if (mosaicCpuScratch_.size() < byteCount) mosaicCpuScratch_.resize(byteCount);

            uint8_t *buf = mosaicCpuScratch_.data();
            glReadPixels(rect.x, rect.y, rect.w, rect.h, GL_RGBA, GL_UNSIGNED_BYTE, buf);
            if (glGetError() != GL_NO_ERROR) continue;

            for (int by = 0; by < rect.h; by += blockY) {
                const int sampleY = by;
                const int yMax = std::min(by + blockY, static_cast<int>(rect.h));
                for (int bx = 0; bx < rect.w; bx += blockX) {
                    const int sampleX = bx;
                    const int xMax = std::min(bx + blockX, static_cast<int>(rect.w));
                    const size_t sidx =
                        (static_cast<size_t>(sampleY) * static_cast<size_t>(rect.w) +
                         static_cast<size_t>(sampleX)) * 4u;
                    const uint8_t r = buf[sidx + 0];
                    const uint8_t g = buf[sidx + 1];
                    const uint8_t b = buf[sidx + 2];
                    const uint8_t a = buf[sidx + 3];

                    for (int y = by; y < yMax; ++y) {
                        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(rect.w);
                        for (int x = bx; x < xMax; ++x) {
                            const size_t didx = (row + static_cast<size_t>(x)) * 4u;
                            buf[didx + 0] = r;
                            buf[didx + 1] = g;
                            buf[didx + 2] = b;
                            buf[didx + 3] = a;
                        }
                    }
                }
            }

            glTexSubImage2D(GL_TEXTURE_2D, 0, rect.x, rect.y, rect.w, rect.h,
                            GL_RGBA, GL_UNSIGNED_BYTE, buf);
        }

        glBindTexture(GL_TEXTURE_2D, 0);
        glPixelStorei(GL_PACK_ALIGNMENT, prevPack);
        glPixelStorei(GL_UNPACK_ALIGNMENT, prevUnpack);
    }

    void ApplyMosaicPostEffect() {
        if (!mosaicEffectEnabled_) return;
        if (!IsMosaicEnabled() || !internalFbo_ || !fboTex_) return;
        CollectMosaicRects();
        if (mosaicRects_.empty()) return;

        if (!ApplyMosaicPostEffectGPU()) {
            ApplyMosaicPostEffectCPU();
        }
    }

    void ReleaseTextures() {
        for (auto texId : textureIds_) {
            if (texId) glDeleteTextures(1, &texId);
        }
        textureIds_.clear();
    }

    void EnsureInternalFBO(GLsizei w, GLsizei h) {
        if (w > 4096) w = 4096;
        if (h > 4096) h = 4096;
        if (internalFbo_ && fboW_ == w && fboH_ == h) return;
        DestroyInternalFBO();
        glGenFramebuffers(1, &internalFbo_);
        // 引擎 Vulkan 后端可用时，FBO 颜色纹理使用后端导出的共享纹理（EGL 导入），
        // 后续 GPU 合成器可直接采样，无需 glReadPixels 回读。
        fboTex_ = Live2DCreateExternalFBOTexture(w, h);
        externalFbo_ = (fboTex_ != 0);
        if (!externalFbo_) {
            glGenTextures(1, &fboTex_);
            glBindTexture(GL_TEXTURE_2D, fboTex_);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, internalFbo_);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, fboTex_, 0);
        fboW_ = w;
        fboH_ = h;
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glBindTexture(GL_TEXTURE_2D, 0);
        spdlog::debug("krkrlive2d: created internal FBO {}x{} fbo={} tex={}",
                      w, h, internalFbo_, fboTex_);
    }

    void DestroyInternalFBO() {
        Live2DFlushPendingReadback();
        if (mosaicProgram_) { glDeleteProgram(mosaicProgram_); mosaicProgram_ = 0; }
        if (mosaicSrcTex_) { glDeleteTextures(1, &mosaicSrcTex_); mosaicSrcTex_ = 0; }
        mosaicTexW_ = mosaicTexH_ = 0;
        if (blitProgram_) { glDeleteProgram(blitProgram_); blitProgram_ = 0; }
        if (externalFbo_) {
            Live2DDestroyExternalFBOTexture();
            externalFbo_ = false;
            fboTex_ = 0;
        } else if (fboTex_) {
            glDeleteTextures(1, &fboTex_);
            fboTex_ = 0;
        }
        if (internalFbo_) { glDeleteFramebuffers(1, &internalFbo_); internalFbo_ = 0; }
        fboW_ = fboH_ = 0;
    }

    void EnsureBlitProgram() {
        if (blitProgram_) return;
        const char *vs =
            "#version 100\n"
            "attribute vec2 a_pos;\n"
            "uniform vec2 u_scale;\n"
            "uniform float u_flipY;\n"
            "varying vec2 v_uv;\n"
            "void main() {\n"
            "  gl_Position = vec4(a_pos * u_scale, 0.0, 1.0);\n"
            "  v_uv = vec2(a_pos.x * 0.5 + 0.5, u_flipY * a_pos.y * 0.5 + 0.5);\n"
            "}\n";
        const char *fs =
            "#version 100\n"
            "precision mediump float;\n"
            "varying vec2 v_uv;\n"
            "uniform sampler2D u_tex;\n"
            "void main() { gl_FragColor = texture2D(u_tex, v_uv); }\n";
        GLuint vsh = glCreateShader(GL_VERTEX_SHADER);
        glShaderSource(vsh, 1, &vs, nullptr);
        glCompileShader(vsh);
        GLuint fsh = glCreateShader(GL_FRAGMENT_SHADER);
        glShaderSource(fsh, 1, &fs, nullptr);
        glCompileShader(fsh);
        blitProgram_ = glCreateProgram();
        glAttachShader(blitProgram_, vsh);
        glAttachShader(blitProgram_, fsh);
        glBindAttribLocation(blitProgram_, 0, "a_pos");
        glLinkProgram(blitProgram_);
        glDeleteShader(vsh);
        glDeleteShader(fsh);
        locPos_   = glGetAttribLocation(blitProgram_, "a_pos");
        locTex_   = glGetUniformLocation(blitProgram_, "u_tex");
        locScale_ = glGetUniformLocation(blitProgram_, "u_scale");
        locFlipY_ = glGetUniformLocation(blitProgram_, "u_flipY");
    }

    void BlitFBOToTarget(GLint targetFBO, GLint vpX, GLint vpY,
                         GLsizei vpW, GLsizei vpH) {
        EnsureBlitProgram();
        if (!blitProgram_ || !fboTex_) return;

        glBindFramebuffer(GL_FRAMEBUFFER, targetFBO);
        glViewport(vpX, vpY, vpW, vpH);

        glUseProgram(blitProgram_);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, fboTex_);
        glUniform1i(locTex_, 0);

        float modelAspect = (fboH_ > 0) ? static_cast<float>(fboW_) / fboH_ : 1.78f;
        float vpAspect    = (vpH > 0)   ? static_cast<float>(vpW)  / vpH   : 1.78f;
        float sx = 1.0f, sy = 1.0f;
        if (modelAspect > vpAspect)
            sy = vpAspect / modelAspect;
        else if (modelAspect < vpAspect)
            sx = modelAspect / vpAspect;
        glUniform2f(locScale_, sx, sy);
#if defined(__ANDROID__)
        glUniform1f(locFlipY_, 1.0f);   // Android: flip Y so display is right-side up
#else
        glUniform1f(locFlipY_, -1.0f);  // Mac/desktop: keep current orientation
#endif
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);

        static const float quad[] = { -1,-1, 1,-1, -1,1, 1,1 };
        glEnableVertexAttribArray(locPos_);
        glVertexAttribPointer(locPos_, 2, GL_FLOAT, GL_FALSE, 0, quad);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glDisableVertexAttribArray(locPos_);

        glBindTexture(GL_TEXTURE_2D, 0);
        glUseProgram(0);
    }

    bool loaded_ = false;
    bool useVulkan_ = false;
    bool vkNoLayerWarned_ = false;
    bool vkActiveLogged_ = false;
    void *vkTarget_ = nullptr;
    int vkTargetW_ = 0;
    int vkTargetH_ = 0;
    std::vector<CubismImageVulkan> vkTextures_;
    tTVPLayerGPUSource gpuSource_;
    int renderWidth_ = 1920;
    int renderHeight_ = 1080;
    std::string baseName_;
    CubismModelSettingJson *setting_ = nullptr;
    std::vector<GLuint> textureIds_;
    CubismMatrix44 projMatrix_;
    std::unordered_map<std::string, ACubismMotion *> motions_;
    csmVector<const CubismId *> _eyeBlinkIds;
    csmVector<const CubismId *> _lipSyncIds;
    std::vector<csmInt32> mosaicDrawableIndices_;
    std::vector<csmInt32> mosaicParentPartIndices_;
    std::unordered_map<csmInt32, csmFloat32> mosaicParentOpacityDefaults_;
    std::vector<MosaicRect> mosaicRects_;
    float mosaicSizeX_ = 24.0f;
    float mosaicSizeY_ = 24.0f;

    GLuint internalFbo_ = 0;
    GLuint fboTex_ = 0;
    bool externalFbo_ = false;
    GLsizei fboW_ = 0;
    GLsizei fboH_ = 0;
    GLuint blitProgram_ = 0;
    GLint locPos_ = 0, locTex_ = 0, locScale_ = 0, locFlipY_ = -1;
    GLuint mosaicProgram_ = 0;
    GLint mosaicLocPos_ = 0, mosaicLocTex_ = -1;
    GLint mosaicLocTexSize_ = -1, mosaicLocBlock_ = -1;
    GLint mosaicLocUvOffset_ = -1, mosaicLocUvScale_ = -1;
    GLuint mosaicSrcTex_ = 0;
    GLsizei mosaicTexW_ = 0, mosaicTexH_ = 0;
    bool mosaicGpuEnabled_ = true;
    bool mosaicEffectEnabled_ = false;
    std::vector<uint8_t> mosaicCpuScratch_;
    std::chrono::steady_clock::time_point lastUpdateTime_;
    std::chrono::steady_clock::time_point lastScriptRenderTime_;
};

// ---------------------------------------------------------------------------
// Continuous animation driver — updates all active Live2D models every frame.
// When a registered Layer is available, copies the FBO via the async readback worker.
// Otherwise falls back to PostDrawHook overlay blit.
// ---------------------------------------------------------------------------
class Live2DContinuousCallback : public tTVPContinuousEventCallbackIntf {
public:
    void OnContinuousCallback(tjs_uint64 /*tick*/) override {
        const auto now = std::chrono::steady_clock::now();
        ++g_l2dPerf.cbCalls;

        bool anyActive = false, anyGl = false;
        for (auto *m : g_activeModels) {
            if (m && m->IsLoaded()) {
                anyActive = true;
                if (!m->UsesVulkan()) anyGl = true;
            }
        }

        std::unique_ptr<Live2DGL::Scope> glScope;
        GLint savedFBO = 0;
        GLint savedVP[4] = {0, 0, 0, 0};
        if (anyGl) {
            glScope = std::make_unique<Live2DGL::Scope>();
            glGetIntegerv(GL_FRAMEBUFFER_BINDING, &savedFBO);
            glGetIntegerv(GL_VIEWPORT, savedVP);
        }
        iTJSDispatch2 *layer = KrkrGLES_GetRegisteredLayer();

        for (auto *m : g_activeModels) {
            if (!m || !m->IsLoaded()) continue;
            // 脚本每帧通过 drawAffine -> model.render() 驱动时，连续回调不再重复渲染/拷贝。
            if (m->IsScriptDrivenActive(now)) { ++g_l2dPerf.scriptSkip; continue; }
            if (m->UsesVulkan()) {
                m->UpdateVulkan();
                continue;
            }
            if (m->ContinuousUpdate(savedFBO, savedVP)) {
                if (layer && g_live2dRenderTarget.fbo) {
                    const auto tp0 = std::chrono::steady_clock::now();
                    Live2DReadbackAfterDraw(g_live2dRenderTarget.fbo,
                                            g_live2dRenderTarget.tex,
                                            g_live2dRenderTarget.width,
                                            g_live2dRenderTarget.height, layer);
                    L2DPerfPost(L2DMillis(tp0, std::chrono::steady_clock::now()));
                }
            }
        }
        L2DPerfReport(std::chrono::steady_clock::now());
        if (anyActive && !layer && TVPGetWindowCount() > 0) {
            TVPWindow *win = TVPGetWindowListAt(0);
            if (win) TVPPostWindowUpdate(win);
        }
    }
};
static Live2DContinuousCallback g_live2dContinuousCb;
static bool g_continuousHookRegistered = false;

static void Live2DPostDrawHook() {
    if (KrkrGLES_GetRegisteredLayer()) return;
    bool anyGl = false;
    for (auto *m : g_activeModels)
        if (m && m->IsLoaded() && !m->UsesVulkan()) { anyGl = true; break; }
    if (!anyGl) return;

    GLint curFBO = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &curFBO);
    GLint vp[4];
    glGetIntegerv(GL_VIEWPORT, vp);

    for (auto *m : g_activeModels) {
        if (m && m->IsLoaded() && !m->UsesVulkan()) {
            m->BlitOverlay(curFBO, vp);
        }
    }
}

static void EnsureContinuousHook() {
    if (g_continuousHookRegistered) return;
    TVPAddContinuousEventHook(&g_live2dContinuousCb);
    g_continuousHookRegistered = true;
    spdlog::info("krkrlive2d: continuous animation hook registered");
}

// ---------------------------------------------------------------------------
// Live2DMatrix — simple 2x3 affine matrix (TJS interface)
// ---------------------------------------------------------------------------
class Live2DMatrix {
public:
    Live2DMatrix() = default;

    static tjs_error setMatrixCb(tTJSVariant *, tjs_int n, tTJSVariant **p,
                                 Live2DMatrix *s) {
        if (!s || !p) return TJS_S_OK;
        for (int i = 0; i < 6 && i < n; ++i)
            s->m_[i] = ToReal(*p[i], s->m_[i]);
        return TJS_S_OK;
    }

private:
    std::array<tjs_real, 6> m_ { 1.0, 0.0, 0.0, 1.0, 0.0, 0.0 };
};

// ---------------------------------------------------------------------------
// Live2DDevice — rendering device wrapper
// ---------------------------------------------------------------------------
class Live2DDevice {
public:
    Live2DDevice() = default;

    static void CaptureLayerArg(tjs_int n, tTJSVariant **p)
    {
        if (n > 0 && p && p[0] && p[0]->Type() == tvtObject)
        {
            iTJSDispatch2 *obj = p[0]->AsObjectNoAddRef();
            if (obj)
            {
                tTJSVariant test;
                if (TJS_SUCCEEDED(obj->PropGet(0, TJS_N("imageWidth"), nullptr, &test, obj)))
                    KrkrGLES_SetRegisteredLayer(obj);
            }
        }
    }

    static tjs_error beginSceneCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DDevice *s)
    {
        if (s) s->inScene_ = true;
        CaptureLayerArg(n, p);
        if (r) *r = true;
        return TJS_S_OK;
    }
    static tjs_error endSceneCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DDevice *s)
    {
        if (s) s->inScene_ = false;
        if (r) *r = true;
        return TJS_S_OK;
    }
    static tjs_error onBeginSceneCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DDevice *s)
    {
        return beginSceneCb(r, n, p, s);
    }
    static tjs_error onEndSceneCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DDevice *s)
    {
        return endSceneCb(r, n, p, s);
    }

    static tjs_error renderCb(tTJSVariant *r, tjs_int numparams, tTJSVariant **param,
                              Live2DDevice *) {
        if (numparams > 0 && param && param[0] && param[0]->Type() == tvtObject) {
            iTJSDispatch2 *obj = param[0]->AsObjectNoAddRef();
            if (obj) {
                tjs_uint hint = 0;
                obj->FuncCall(0, TJS_N("sync"), &hint, nullptr, 0, nullptr, obj);
            }
        }
        if (r) *r = true;
        return TJS_S_OK;
    }

private:
    bool inScene_ = false;
};

// ---------------------------------------------------------------------------
// Live2DModel — TJS class wrapping CubismLive2DModel
// ---------------------------------------------------------------------------
class Live2DModel {
public:
    Live2DModel() { ensureDeviceObject(); }

    ~Live2DModel() {
        if (cubismModel_) { CSM_DELETE(cubismModel_); cubismModel_ = nullptr; }
        if (deviceObj_) { deviceObj_->Release(); deviceObj_ = nullptr; }
    }

    // Non-copyable for simplicity with Cubism resources
    Live2DModel(const Live2DModel &) = delete;
    Live2DModel &operator=(const Live2DModel &) = delete;

    // --- Core callbacks ---

    static tjs_error loadCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!s) return TJS_S_OK;
        if (n <= 0 || !p) { if (r) *r = false; return TJS_S_OK; }

        ttstr storagePath = ToTTStr(*p[0]);
        s->storage_ = storagePath;

        // Load the .l2d file from the engine's storage
        std::vector<uint8_t> zipData;
        if (!LoadFromStorage(storagePath, zipData)) {
            spdlog::error("krkrlive2d: failed to load from storage: {}",
                          storagePath.AsStdString());
            if (r) *r = false;
        return TJS_S_OK;
    }

        // Extract base name from filename (e.g., "ev_cg003_02s" from path)
        std::string fullPath = storagePath.AsStdString();
        std::string baseName;
        auto slash = fullPath.rfind('/');
        auto bslash = fullPath.rfind('\\');
        size_t start = 0;
        if (slash != std::string::npos) start = slash + 1;
        if (bslash != std::string::npos && bslash + 1 > start) start = bslash + 1;
        baseName = fullPath.substr(start);
        auto dot = baseName.rfind('.');
        if (dot != std::string::npos) baseName = baseName.substr(0, dot);

        EnsureCubismInitialized();

        if (s->cubismModel_) { CSM_DELETE(s->cubismModel_); s->cubismModel_ = nullptr; }
        s->cubismModel_ = CSM_NEW CubismLive2DModel();
        if (!s->cubismModel_->LoadFromL2D(zipData, baseName)) {
            spdlog::error("krkrlive2d: model load failed: {}", baseName);
            CSM_DELETE(s->cubismModel_);
            s->cubismModel_ = nullptr;
            if (r) *r = false;
        return TJS_S_OK;
    }
        s->cubismModel_->SetMosaicSize(static_cast<float>(s->mosaicX_),
                                       static_cast<float>(s->mosaicY_));

        s->loaded_ = true;
        s->progress_ = 1.0;
        if (r) *r = true;
        return TJS_S_OK;
    }

    static tjs_error renderCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (s && s->cubismModel_ && s->cubismModel_->IsLoaded()) {
            const auto now = std::chrono::steady_clock::now();
            s->cubismModel_->MarkScriptDriven(now);
            const bool useVk = s->cubismModel_->UsesVulkan();
            std::unique_ptr<Live2DGL::Scope> glScope;
            GLint savedFBO = 0;
            GLint savedVP[4] = {0, 0, 0, 0};
            if (!useVk) {
                glScope = std::make_unique<Live2DGL::Scope>();
                glGetIntegerv(GL_FRAMEBUFFER_BINDING, &savedFBO);
                glGetIntegerv(GL_VIEWPORT, savedVP);
            }
            g_l2dInScriptRender = true;
            bool drew = false;
            if (useVk) {
                drew = s->cubismModel_->UpdateAndDrawVulkan();
            } else {
                drew = s->cubismModel_->UpdateAndDraw(savedFBO, savedVP);
            }
            g_l2dInScriptRender = false;
            if (!useVk && drew) {
                iTJSDispatch2 *layer = KrkrGLES_GetRegisteredLayer();
                if (layer && g_live2dRenderTarget.fbo) {
                    const auto tp0 = std::chrono::steady_clock::now();
                    Live2DReadbackAfterDraw(g_live2dRenderTarget.fbo,
                                            g_live2dRenderTarget.tex,
                                            g_live2dRenderTarget.width,
                                            g_live2dRenderTarget.height, layer);
                    L2DPerfPost(L2DMillis(tp0, std::chrono::steady_clock::now()));
                }
            }
            L2DPerfReport(std::chrono::steady_clock::now());
        }
        if (s) s->progress_ = 1.0;
        if (r) *r = true;
        return TJS_S_OK;
    }

    static tjs_error showCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error hideCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error getDeviceCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (!r) return TJS_S_OK;
        if (!s || !s->deviceObj_) { r->Clear(); return TJS_S_OK; }
        *r = tTJSVariant(s->deviceObj_, s->deviceObj_);
        return TJS_S_OK;
    }

    static tjs_error setDeviceCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!s || !p || n <= 0 || !p[0]) return TJS_S_OK;
        iTJSDispatch2 *obj = (p[0]->Type() == tvtObject) ? p[0]->AsObjectNoAddRef() : nullptr;
        if (obj == s->deviceObj_) return TJS_S_OK;
        if (obj) obj->AddRef();
        if (s->deviceObj_) s->deviceObj_->Release();
        s->deviceObj_ = obj;
        if (!s->deviceObj_) s->ensureDeviceObject();
        return TJS_S_OK;
    }

    // --- Parameter / Part / Motion stubs that work with Cubism model ---

    static tjs_error setScaleCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 0) s->scale_ = ToReal(*p[0], s->scale_);
        return TJS_S_OK;
    }

    static tjs_error getScaleCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r && s) *r = s->scale_;
        return TJS_S_OK;
    }

    static tjs_error setMatrixCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!s || !p) return TJS_S_OK;
        for (int i = 0; i < 6 && i < n; ++i)
            s->matrix_[i] = ToReal(*p[i], s->matrix_[i]);
        return TJS_S_OK;
    }

    static tjs_error setVoiceValueCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 0) s->voiceValue_ = ToReal(*p[0], s->voiceValue_);
        return TJS_S_OK;
    }

    static tjs_error setVoiceWeightCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 0) s->voiceWeight_ = ToReal(*p[0], s->voiceWeight_);
        return TJS_S_OK;
    }

    static tjs_error setVoiceModeCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 0) s->voiceMode_ = ToInt(*p[0], s->voiceMode_);
        return TJS_S_OK;
    }

    static tjs_error setBlinkingIntervalCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 0) s->blinkingInterval_ = ToReal(*p[0], s->blinkingInterval_);
        return TJS_S_OK;
    }

    static tjs_error setBlinkingSettingsCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!s || !p) return TJS_S_OK;
        if (n > 0) s->blinkingInterval_ = ToReal(*p[0], s->blinkingInterval_);
        if (n > 1) s->blinkingMode_ = ToInt(*p[1], s->blinkingMode_);
        return TJS_S_OK;
    }

    static tjs_error setBlinkingModeCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 0) s->blinkingMode_ = ToInt(*p[0], s->blinkingMode_);
        return TJS_S_OK;
    }

    static tjs_error setMosaicParamCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!s || !p) return TJS_S_OK;
        if (n > 0) s->mosaicX_ = ToReal(*p[0], s->mosaicX_);
        if (n > 1) s->mosaicY_ = ToReal(*p[1], s->mosaicY_);
        if (s->cubismModel_) {
            s->cubismModel_->SetMosaicSize(static_cast<float>(s->mosaicX_),
                                           static_cast<float>(s->mosaicY_));
        }
        return TJS_S_OK;
    }

    static tjs_error getExpressionCountCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r) *r = static_cast<tjs_int>(s ? s->expressionNames_.size() : 0);
        return TJS_S_OK;
    }

    static tjs_error getExpressionNameCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s) return TJS_S_OK;
        tjs_int idx = (n > 0 && p) ? ToInt(*p[0], 0) : 0;
        if (idx >= 0 && idx < static_cast<tjs_int>(s->expressionNames_.size()))
            *r = s->expressionNames_[static_cast<size_t>(idx)];
        else *r = ttstr();
        return TJS_S_OK;
    }

    static tjs_error setExpressionCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && n > 0 && p) s->expression_ = ToTTStr(*p[0]);
        if (r) *r = true;
        return TJS_S_OK;
    }

    static tjs_error getExpressionCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r && s) *r = s->expression_;
        return TJS_S_OK;
    }

    static tjs_error fixExpressionCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error getMotionGroupCountCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r) *r = static_cast<tjs_int>(s ? s->motionGroupNames_.size() : 0);
        return TJS_S_OK;
    }

    static tjs_error getMotionGroupNameCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s) return TJS_S_OK;
        tjs_int idx = (n > 0 && p) ? ToInt(*p[0], 0) : 0;
        *r = (idx >= 0 && idx < static_cast<tjs_int>(s->motionGroupNames_.size()))
             ? s->motionGroupNames_[static_cast<size_t>(idx)] : ttstr();
        return TJS_S_OK;
    }

    static tjs_error getMotionCountCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s) return TJS_S_OK;
        ttstr group = (n > 0 && p) ? ToTTStr(*p[0]) : TJS_N("main");
        auto it = s->motionNames_.find(group.AsStdString());
        *r = (it == s->motionNames_.end()) ? 0 : static_cast<tjs_int>(it->second.size());
        return TJS_S_OK;
    }

    static tjs_error getMotionNameCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s) return TJS_S_OK;
        ttstr group = (n > 0 && p) ? ToTTStr(*p[0]) : TJS_N("main");
        tjs_int idx = (n > 1 && p) ? ToInt(*p[1], 0) : 0;
        auto it = s->motionNames_.find(group.AsStdString());
        if (it != s->motionNames_.end() && idx >= 0 &&
            idx < static_cast<tjs_int>(it->second.size()))
            *r = it->second[static_cast<size_t>(idx)];
        else *r = ttstr();
        return TJS_S_OK;
    }

    static tjs_error startMotionCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!s) return TJS_S_OK;
        s->playing_ = true;
        ttstr motion = (n > 0 && p) ? ToTTStr(*p[0]) : TJS_N("idle");
        if (motion.IsEmpty()) motion = TJS_N("idle");
        s->currentMotions_.clear();
        s->currentMotions_.push_back(motion);
        if (r) *r = true;
        return TJS_S_OK;
    }

    static tjs_error stopMotionCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (s) { s->playing_ = false; s->currentMotions_.clear(); }
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error getCurrentMotionsCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (!r || !s) return TJS_S_OK;
        iTJSDispatch2 *arr = CreateStringArray(s->currentMotions_);
        SetResultObject(r, arr);
        if (arr) arr->Release();
        return TJS_S_OK;
    }

    static tjs_error getParameterCountCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r) {
            if (s && s->cubismModel_ && s->cubismModel_->GetModel())
                *r = s->cubismModel_->GetModel()->GetParameterCount();
            else
                *r = static_cast<tjs_int>(s ? s->parameterNames_.size() : 0);
        }
        return TJS_S_OK;
    }

    static tjs_error getParameterInfoCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s) return TJS_S_OK;
        tjs_int idx = (n > 0 && p) ? ToInt(*p[0], 0) : 0;
        if (s->cubismModel_ && s->cubismModel_->GetModel()) {
            auto *model = s->cubismModel_->GetModel();
            if (idx >= 0 && idx < model->GetParameterCount()) {
                const char *id = model->GetParameterId(idx)->GetString().GetRawString();
                ttstr tid(id);
                iTJSDispatch2 *dict = CreateIdNameDict(tid, tid);
                SetResultObject(r, dict);
                if (dict) dict->Release();
        return TJS_S_OK;
    }
        }
        r->Clear();
        return TJS_S_OK;
    }

    static tjs_error getParameterValueCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s || n <= 0 || !p) return TJS_S_OK;
        if (s->cubismModel_ && s->cubismModel_->GetModel()) {
            std::string key = ToKey(*p[0]);
            auto *id = CubismFramework::GetIdManager()->GetId(key.c_str());
            csmInt32 idx = s->cubismModel_->GetModel()->GetParameterIndex(id);
            if (idx >= 0)
                *r = static_cast<tjs_real>(s->cubismModel_->GetModel()->GetParameterValue(idx));
            else
                *r = 0.0;
        } else {
            auto it = s->parameterValues_.find(ToKey(*p[0]));
            *r = (it == s->parameterValues_.end()) ? 0.0 : it->second;
        }
        return TJS_S_OK;
    }

    static tjs_error setParameterValueCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!s || !p || n <= 1) return TJS_S_OK;
        if (s->cubismModel_ && s->cubismModel_->GetModel()) {
            std::string key = ToKey(*p[0]);
            auto *id = CubismFramework::GetIdManager()->GetId(key.c_str());
            csmInt32 idx = s->cubismModel_->GetModel()->GetParameterIndex(id);
            if (idx >= 0)
                s->cubismModel_->GetModel()->SetParameterValue(
                    idx, static_cast<csmFloat32>(ToReal(*p[1], 0.0)));
        }
        s->parameterValues_[ToKey(*p[0])] = ToReal(*p[1], 0.0);
        return TJS_S_OK;
    }

    static tjs_error setParameterTypeCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 1) s->parameterTypes_[ToKey(*p[0])] = ToInt(*p[1], 0);
        return TJS_S_OK;
    }

    static tjs_error setDiffParameterValueCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 1) s->diffParameterValues_[ToKey(*p[0])] = ToReal(*p[1], 0.0);
        return TJS_S_OK;
    }

    static tjs_error getDiffParameterValueCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s || !p || n <= 0) return TJS_S_OK;
        auto it = s->diffParameterValues_.find(ToKey(*p[0]));
        *r = (it == s->diffParameterValues_.end()) ? 0.0 : it->second;
        return TJS_S_OK;
    }

    static tjs_error addEyeBlinkIdCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error addLipSyncIdCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error canSyncCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r) *r = (s != nullptr); return TJS_S_OK;
    }

    static tjs_error syncCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (s) s->progress_ = 1.0;
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error progressCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 0) s->progress_ = ToReal(*p[0], s->progress_);
        if (r && s) *r = s->progress_;
        return TJS_S_OK;
    }

    static tjs_error cloneCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        // Clone not supported for Cubism models (shared GPU resources)
        if (r) r->Clear();
        return TJS_S_OK;
    }

    static tjs_error isPlayingCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r && s) *r = s->playing_;
        return TJS_S_OK;
    }

    static tjs_error getPartCountCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r) {
            if (s && s->cubismModel_ && s->cubismModel_->GetModel())
                *r = s->cubismModel_->GetModel()->GetPartCount();
            else
                *r = static_cast<tjs_int>(s ? s->partNames_.size() : 0);
        }
        return TJS_S_OK;
    }

    static tjs_error getPartInfoCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s) return TJS_S_OK;
        tjs_int idx = (n > 0 && p) ? ToInt(*p[0], 0) : 0;
        if (s->cubismModel_ && s->cubismModel_->GetModel()) {
            auto *model = s->cubismModel_->GetModel();
            if (idx >= 0 && idx < model->GetPartCount()) {
                const char *id = model->GetPartId(idx)->GetString().GetRawString();
                ttstr tid(id);
                iTJSDispatch2 *dict = CreateIdNameDict(tid, tid);
                SetResultObject(r, dict);
                if (dict) dict->Release();
        return TJS_S_OK;
    }
        }
        r->Clear();
        return TJS_S_OK;
    }

    static tjs_error getPartValueCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s || !p || n <= 0) return TJS_S_OK;
        if (s->cubismModel_ && s->cubismModel_->GetModel()) {
            auto *id = CubismFramework::GetIdManager()->GetId(ToKey(*p[0]).c_str());
            csmInt32 idx = s->cubismModel_->GetModel()->GetPartIndex(id);
            if (idx >= 0) {
                *r = static_cast<tjs_real>(s->cubismModel_->GetModel()->GetPartOpacity(idx));
                return TJS_S_OK;
            }
        }
        auto it = s->partValues_.find(ToKey(*p[0]));
        *r = (it == s->partValues_.end()) ? 1.0 : it->second;
        return TJS_S_OK;
    }

    static tjs_error setPartValueCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!s || !p || n <= 1) return TJS_S_OK;
        if (s->cubismModel_ && s->cubismModel_->GetModel()) {
            auto *id = CubismFramework::GetIdManager()->GetId(ToKey(*p[0]).c_str());
            csmInt32 idx = s->cubismModel_->GetModel()->GetPartIndex(id);
            if (idx >= 0)
                s->cubismModel_->GetModel()->SetPartOpacity(
                    idx, static_cast<csmFloat32>(ToReal(*p[1], 1.0)));
        }
        s->partValues_[ToKey(*p[0])] = ToReal(*p[1], 1.0);
        return TJS_S_OK;
    }

    static tjs_error setPartFadeTimeCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 0) s->partFadeTime_ = ToReal(*p[0], s->partFadeTime_);
        return TJS_S_OK;
    }

    static tjs_error getEventCountCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = 0; return TJS_S_OK;
    }

    static tjs_error getEventNameCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = ttstr(); return TJS_S_OK;
    }

    static tjs_error addVriableMotionCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error delVariableMotionCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error getVariableMotionCountCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = 0; return TJS_S_OK;
    }

    static tjs_error getVariableMotionNameCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = ttstr(); return TJS_S_OK;
    }

    static tjs_error getVariableMotionInfoCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) r->Clear(); return TJS_S_OK;
    }

    static tjs_error getVariableCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (!r || !s || !p || n <= 0) return TJS_S_OK;
        auto it = s->variables_.find(ToKey(*p[0]));
        if (it == s->variables_.end()) r->Clear();
        else *r = it->second;
        return TJS_S_OK;
    }

    static tjs_error setVariableCb(tTJSVariant *, tjs_int n, tTJSVariant **p, Live2DModel *s) {
        if (s && p && n > 1) s->variables_[ToKey(*p[0])] = *p[1];
        return TJS_S_OK;
    }

    static tjs_error isMosaicModelCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (r) *r = (s && s->cubismModel_ && s->cubismModel_->HasMosaicDrawables());
        return TJS_S_OK;
    }

    static tjs_error reloadCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *) {
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error resetPartsCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (s) s->partValues_.clear();
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error resetVariablesCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (s) s->variables_.clear();
        if (r) *r = true; return TJS_S_OK;
    }

    static tjs_error resetExpressionVariablesCb(tTJSVariant *r, tjs_int, tTJSVariant **, Live2DModel *s) {
        if (s) s->expression_ = ttstr();
        if (r) *r = true; return TJS_S_OK;
    }

private:
    void ensureDeviceObject() {
        if (deviceObj_) return;
        auto *dev = ncbInstanceAdaptor<Live2DDevice>::CreateAdaptor(new Live2DDevice());
        if (dev) deviceObj_ = dev;
    }

    bool loaded_ = false;
    bool playing_ = false;
    iTJSDispatch2 *deviceObj_ = nullptr;
    CubismLive2DModel *cubismModel_ = nullptr;

    ttstr storage_;
    ttstr expression_;
    tjs_real scale_ = 1.0;
    std::array<tjs_real, 6> matrix_ { 1.0, 0.0, 0.0, 1.0, 0.0, 0.0 };
    tjs_real voiceValue_ = 0.0, voiceWeight_ = 1.0;
    tjs_int voiceMode_ = 0;
    tjs_real blinkingInterval_ = 0.0;
    tjs_int blinkingMode_ = 0;
    tjs_real mosaicX_ = 24.0, mosaicY_ = 24.0;
    tjs_real partFadeTime_ = 0.0;
    tjs_real progress_ = 0.0;
    tjs_int renderWidth_ = 1920, renderHeight_ = 1080;

    std::vector<ttstr> expressionNames_{ TJS_N("default") };
    std::vector<ttstr> motionGroupNames_{ TJS_N("main") };
    std::unordered_map<std::string, std::vector<ttstr>> motionNames_;
    std::vector<ttstr> parameterNames_;
    std::vector<ttstr> partNames_{ TJS_N("PartMain") };
    std::vector<ttstr> currentMotions_;
    std::unordered_map<std::string, tjs_real> parameterValues_;
    std::unordered_map<std::string, tjs_real> diffParameterValues_;
    std::unordered_map<std::string, tjs_real> partValues_;
    std::unordered_map<std::string, tjs_int> parameterTypes_;
    std::unordered_map<std::string, tTJSVariant> variables_;
};

// ---------------------------------------------------------------------------
// NCB Registration
// ---------------------------------------------------------------------------
NCB_REGISTER_CLASS(Live2DMatrix) {
    Constructor();
    NCB_METHOD_RAW_CALLBACK(setMatrix, &Live2DMatrix::setMatrixCb, 0);
}

NCB_REGISTER_CLASS(Live2DDevice) {
    Constructor();
    NCB_METHOD_RAW_CALLBACK(beginScene, &Live2DDevice::beginSceneCb, 0);
    NCB_METHOD_RAW_CALLBACK(endScene, &Live2DDevice::endSceneCb, 0);
    NCB_METHOD_RAW_CALLBACK(onBeginScene, &Live2DDevice::onBeginSceneCb, 0);
    NCB_METHOD_RAW_CALLBACK(onEndScene, &Live2DDevice::onEndSceneCb, 0);
    NCB_METHOD_RAW_CALLBACK(render, &Live2DDevice::renderCb, 0);
}

NCB_REGISTER_CLASS(Live2DModel) {
    Constructor();
    NCB_PROPERTY_RAW_CALLBACK(device, Live2DModel::getDeviceCb, Live2DModel::setDeviceCb, 0);
    NCB_METHOD_RAW_CALLBACK(render, &Live2DModel::renderCb, 0);
    NCB_METHOD_RAW_CALLBACK(show, &Live2DModel::showCb, 0);
    NCB_METHOD_RAW_CALLBACK(hide, &Live2DModel::hideCb, 0);
    NCB_METHOD_RAW_CALLBACK(progress, &Live2DModel::progressCb, 0);
    NCB_METHOD_RAW_CALLBACK(load, &Live2DModel::loadCb, 0);
    NCB_METHOD_RAW_CALLBACK(clone, &Live2DModel::cloneCb, 0);
    NCB_METHOD_RAW_CALLBACK(setScale, &Live2DModel::setScaleCb, 0);
    NCB_METHOD_RAW_CALLBACK(getScale, &Live2DModel::getScaleCb, 0);
    NCB_METHOD_RAW_CALLBACK(setMatrix, &Live2DModel::setMatrixCb, 0);
    NCB_METHOD_RAW_CALLBACK(setVoiceValue, &Live2DModel::setVoiceValueCb, 0);
    NCB_METHOD_RAW_CALLBACK(setVoiceWeight, &Live2DModel::setVoiceWeightCb, 0);
    NCB_METHOD_RAW_CALLBACK(setVoiceMode, &Live2DModel::setVoiceModeCb, 0);
    NCB_METHOD_RAW_CALLBACK(setBlinkingInterval, &Live2DModel::setBlinkingIntervalCb, 0);
    NCB_METHOD_RAW_CALLBACK(setBlinkingSettings, &Live2DModel::setBlinkingSettingsCb, 0);
    NCB_METHOD_RAW_CALLBACK(setBlinkingMode, &Live2DModel::setBlinkingModeCb, 0);
    NCB_METHOD_RAW_CALLBACK(setMosaicParam, &Live2DModel::setMosaicParamCb, 0);
    NCB_METHOD_RAW_CALLBACK(getExpressionCount, &Live2DModel::getExpressionCountCb, 0);
    NCB_METHOD_RAW_CALLBACK(getExpressionName, &Live2DModel::getExpressionNameCb, 0);
    NCB_METHOD_RAW_CALLBACK(setExpression, &Live2DModel::setExpressionCb, 0);
    NCB_METHOD_RAW_CALLBACK(getExpression, &Live2DModel::getExpressionCb, 0);
    NCB_METHOD_RAW_CALLBACK(fixExpression, &Live2DModel::fixExpressionCb, 0);
    NCB_METHOD_RAW_CALLBACK(getMotionGroupCount, &Live2DModel::getMotionGroupCountCb, 0);
    NCB_METHOD_RAW_CALLBACK(getMotionGroupName, &Live2DModel::getMotionGroupNameCb, 0);
    NCB_METHOD_RAW_CALLBACK(getMotionCount, &Live2DModel::getMotionCountCb, 0);
    NCB_METHOD_RAW_CALLBACK(getMotionName, &Live2DModel::getMotionNameCb, 0);
    NCB_METHOD_RAW_CALLBACK(startMotion, &Live2DModel::startMotionCb, 0);
    NCB_METHOD_RAW_CALLBACK(stopMotion, &Live2DModel::stopMotionCb, 0);
    NCB_METHOD_RAW_CALLBACK(getCurrentMotions, &Live2DModel::getCurrentMotionsCb, 0);
    NCB_METHOD_RAW_CALLBACK(isPlaying, &Live2DModel::isPlayingCb, 0);
    NCB_METHOD_RAW_CALLBACK(getParameterCount, &Live2DModel::getParameterCountCb, 0);
    NCB_METHOD_RAW_CALLBACK(getParameterInfo, &Live2DModel::getParameterInfoCb, 0);
    NCB_METHOD_RAW_CALLBACK(getParameterValue, &Live2DModel::getParameterValueCb, 0);
    NCB_METHOD_RAW_CALLBACK(setParameterValue, &Live2DModel::setParameterValueCb, 0);
    NCB_METHOD_RAW_CALLBACK(setParameterType, &Live2DModel::setParameterTypeCb, 0);
    NCB_METHOD_RAW_CALLBACK(setDiffParameterValue, &Live2DModel::setDiffParameterValueCb, 0);
    NCB_METHOD_RAW_CALLBACK(getDiffParameterValue, &Live2DModel::getDiffParameterValueCb, 0);
    NCB_METHOD_RAW_CALLBACK(addEyeBlinkId, &Live2DModel::addEyeBlinkIdCb, 0);
    NCB_METHOD_RAW_CALLBACK(addLipSyncId, &Live2DModel::addLipSyncIdCb, 0);
    NCB_METHOD_RAW_CALLBACK(canSync, &Live2DModel::canSyncCb, 0);
    NCB_METHOD_RAW_CALLBACK(sync, &Live2DModel::syncCb, 0);
    NCB_METHOD_RAW_CALLBACK(getPartCount, &Live2DModel::getPartCountCb, 0);
    NCB_METHOD_RAW_CALLBACK(getPartInfo, &Live2DModel::getPartInfoCb, 0);
    NCB_METHOD_RAW_CALLBACK(setPart, &Live2DModel::setPartValueCb, 0);
    NCB_METHOD_RAW_CALLBACK(getPartValue, &Live2DModel::getPartValueCb, 0);
    NCB_METHOD_RAW_CALLBACK(setPartValue, &Live2DModel::setPartValueCb, 0);
    NCB_METHOD_RAW_CALLBACK(setPartFadeTime, &Live2DModel::setPartFadeTimeCb, 0);
    NCB_METHOD_RAW_CALLBACK(getEventCount, &Live2DModel::getEventCountCb, 0);
    NCB_METHOD_RAW_CALLBACK(getEventName, &Live2DModel::getEventNameCb, 0);
    NCB_METHOD_RAW_CALLBACK(addVriableMotion, &Live2DModel::addVriableMotionCb, 0);
    NCB_METHOD_RAW_CALLBACK(delVariableMotion, &Live2DModel::delVariableMotionCb, 0);
    NCB_METHOD_RAW_CALLBACK(getVariableMotionCount, &Live2DModel::getVariableMotionCountCb, 0);
    NCB_METHOD_RAW_CALLBACK(getVariableMotionName, &Live2DModel::getVariableMotionNameCb, 0);
    NCB_METHOD_RAW_CALLBACK(getVariableMotionInfo, &Live2DModel::getVariableMotionInfoCb, 0);
    NCB_METHOD_RAW_CALLBACK(getVariable, &Live2DModel::getVariableCb, 0);
    NCB_METHOD_RAW_CALLBACK(setVariable, &Live2DModel::setVariableCb, 0);
    NCB_METHOD_RAW_CALLBACK(isMosaicModel, &Live2DModel::isMosaicModelCb, 0);
    NCB_METHOD_RAW_CALLBACK(reload, &Live2DModel::reloadCb, 0);
    NCB_METHOD_RAW_CALLBACK(resetParts, &Live2DModel::resetPartsCb, 0);
    NCB_METHOD_RAW_CALLBACK(resetVariables, &Live2DModel::resetVariablesCb, 0);
    NCB_METHOD_RAW_CALLBACK(resetExpressionVariables, &Live2DModel::resetExpressionVariablesCb, 0);
}

extern "C" void TVPRegisterKrkrLive2DPluginAnchor() {}

// 退出阶段由宿主调用（SDL_AppQuit，Application->OnExit 之后）：停后台读回线程、
// 销毁插件 EGL 上下文，确保过程干净、不报错退出。
extern "C" void TVPShutdownLive2D()
{
    Live2DShutdown();
    Live2DVk::Shutdown();
    if (CubismFramework::IsInitialized())
        CubismFramework::Dispose();
}
