#include "GLRenderBackend.h"

#include "krkr_gl.h"

#include "tjsCommHead.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

#include "Platform.h"
#include "PlatformView.h"
#include "TVPDebug.h"

//---------------------------------------------------------------------------
// OpenGL / OpenGL ES 渲染后端（合并实现）
//
// 同一份代码在运行时支持三种配置（由平台入口创建上下文后调用 krkr_gl_load 设置）：
//   "opengl" : 桌面 OpenGL Core（3.3 / 3.1 / 3.0 自动降级，GLSL 330 core / 140 / 130）
//   "gles3"  : OpenGL ES 3.0，shader 用 #version 300 es
//   "gles2"  : OpenGL ES 2.0，shader 用 #version 100；VAO 走 GL_OES_vertex_array_object，
//              无 GL_UNPACK_ROW_LENGTH（自行按紧密排列上传）、不做 NPOT mipmap
// 1. 窗口贴图合成后端（原 TVPCompositor.cpp 的 GL 路径）
// 2. 2D 网格渲染器（原 emoteplayer/emoterunner.cpp 的 GL 路径）
//---------------------------------------------------------------------------
namespace krkrsdl3
{
static std::unordered_set<std::string> sTVPGLExtensions;

namespace
{
inline bool IsES2Profile() { return krkr_gl_profile() == KRKR_GL_ES2; }
inline bool IsDesktopProfile() { return krkr_gl_profile() == KRKR_GL_DESKTOP; }

std::string GLSLPrefix()
{
    const int prof = krkr_gl_profile();
    if (prof == KRKR_GL_ES2)
        return "#version 100\n";
    if (prof == KRKR_GL_ES3)
        return "#version 300 es\nprecision highp float;\nprecision highp sampler2D;\n";
    // 桌面 GL：按实际 GLSL 版本选 330 core / 140（后者覆盖 Mali-G610 的 OpenGL 3.1）
    static int glslCode = 0;
    if (glslCode == 0)
    {
        glslCode = 140;
        const char* v = (const char*)glGetString(GL_SHADING_LANGUAGE_VERSION);
        if (v)
        {
            int a = 0, b = 0;
            if (sscanf(v, "%d.%d", &a, &b) == 2)
                glslCode = a * 100 + b;
        }
    }
    return (glslCode >= 330) ? "#version 330 core\n" : "#version 140\n";
}

std::string MakeShaderSource(const char* modernBody, const char* es2Body)
{
    if (IsES2Profile())
        return GLSLPrefix() + es2Body;
    return GLSLPrefix() + modernBody;
}

// ---- 窗口合成 shader ----
const char* kWindowVSModern = R"SHDR(in vec3 aPos;
in vec2 aTexCoord;
out vec2 TexCoord;

uniform vec2 windowSize;
uniform vec2 texture_Position;
uniform vec2 texture_Size;

void main()
{
    vec2 pixelPos = texture_Position + vec2(texture_Size.x * aPos.x, texture_Size.y * aPos.y);
    vec2 ndcPos = pixelPos * 2.0 - 1.0;

    gl_Position = vec4(ndcPos, 0.0, 1.0);
    TexCoord = aTexCoord;
}
)SHDR";
const char* kWindowVSEs2 = R"SHDR(attribute vec3 aPos;
attribute vec2 aTexCoord;
varying vec2 TexCoord;

uniform vec2 windowSize;
uniform vec2 texture_Position;
uniform vec2 texture_Size;

void main()
{
    vec2 pixelPos = texture_Position + vec2(texture_Size.x * aPos.x, texture_Size.y * aPos.y);
    vec2 ndcPos = pixelPos * 2.0 - 1.0;

    gl_Position = vec4(ndcPos, 0.0, 1.0);
    TexCoord = aTexCoord;
}
)SHDR";
const char* kWindowFSModern = R"SHDR(in vec2 TexCoord;
uniform sampler2D texture1;
out vec4 FragColor;

void main()
{
    FragColor = texture(texture1, TexCoord);
}
)SHDR";
const char* kWindowFSEs2 = R"SHDR(precision mediump float;
varying vec2 TexCoord;
uniform sampler2D texture1;

void main()
{
    gl_FragColor = texture2D(texture1, TexCoord);
}
)SHDR";

// ---- 2D 网格 shader ----
const char* kMeshVSModern = R"SHDR(in vec2 aPos;
in vec2 aTexCoord;
out vec2 texCoord;

void main()
{
    gl_Position = vec4(aPos.xy, 0.0, 1.0);
    texCoord = aTexCoord;
}
)SHDR";
const char* kMeshVSEs2 = R"SHDR(attribute vec2 aPos;
attribute vec2 aTexCoord;
varying vec2 texCoord;

void main()
{
    gl_Position = vec4(aPos.xy, 0.0, 1.0);
    texCoord = aTexCoord;
}
)SHDR";
const char* kMeshFSModern = R"SHDR(in vec2 texCoord;
out vec4 FragColor;
uniform sampler2D texture1;
uniform bool enableMask;
uniform vec2 viewportSize;
uniform sampler2D maskTexture;
uniform float opa;
uniform bool enableColor;
uniform vec4 uniformColor;
uniform vec4 colorModulation;
void main()
{
    vec4 maskColor = vec4(1.0);
    if (enableMask) {
        vec2 normalizedCoord = gl_FragCoord.xy / viewportSize;
        maskColor = texture(maskTexture, normalizedCoord);
    }

    vec4 color = texture(texture1, texCoord);
    if (enableMask && maskColor.a < 0.5) {
        discard;
    } else {
        if (enableColor)
        {
            color = vec4(uniformColor.xyz, uniformColor.a * color.a);
        }
        color *= colorModulation;
        color.a = color.a * opa;
        FragColor = color;
    }
}
)SHDR";
const char* kMeshFSEs2 = R"SHDR(precision mediump float;
varying vec2 texCoord;
uniform sampler2D texture1;
uniform bool enableMask;
uniform vec2 viewportSize;
uniform sampler2D maskTexture;
uniform float opa;
uniform bool enableColor;
uniform vec4 uniformColor;
uniform vec4 colorModulation;
void main()
{
    vec4 maskColor = vec4(1.0);
    if (enableMask) {
        vec2 normalizedCoord = gl_FragCoord.xy / viewportSize;
        maskColor = texture2D(maskTexture, normalizedCoord);
    }

    vec4 color = texture2D(texture1, texCoord);
    if (enableMask && maskColor.a < 0.5) {
        discard;
    } else {
        if (enableColor)
        {
            color = vec4(uniformColor.xyz, uniformColor.a * color.a);
        }
        color *= colorModulation;
        color.a = color.a * opa;
        gl_FragColor = color;
    }
}
)SHDR";

// ---- Layer 合成 shader ----
const char* kLayerFSModern = R"SHDR(in vec2 texCoord;
out vec4 FragColor;
uniform sampler2D texture1;
uniform int method;
uniform float opa;
uniform vec4 uniformColor;
void main()
{
    vec4 c = texture(texture1, texCoord);
    if (method == 7) {
        c = uniformColor;
    } else if (method == 2) {
        c.a = floor(opa * 255.0 * (255.0 / 256.0)) / 255.0;
    } else if (method == 1) {
        c.a = floor(c.a * opa * 255.0 * (255.0 / 256.0)) / 255.0;
    } else if (method == 3) {
        c.rgb = c.rgb * opa * (255.0 / 256.0);
        c.a = 0.0;
    } else if (method == 4 || method == 5 || method == 6) {
        c.rgb = 1.0 - (1.0 - c.rgb) * opa * (255.0 / 256.0);
    } else if (method == 9) {
        c.a = 1.0;
    } else if (method == 11) {
        float f = (opa >= 0.999999) ? 1.0 : opa * (255.0 / 256.0);
        float a = c.a * f;
        c.rgb *= a;
        c.a = a;
    } else if (method == 12) {
        float f = (opa >= 0.999999) ? 1.0 : opa * (255.0 / 256.0);
        c.rgb *= f;
        c.a = f;
    } else if (method == 13) {
        float f = (opa >= 0.999999) ? 1.0 : opa * (255.0 / 256.0);
        c.rgb *= f;
        c.a *= f;
    } else if (method == 14) {
        c = uniformColor;
    }
    FragColor = c;
}
)SHDR";
const char* kLayerFSEs2 = R"SHDR(precision mediump float;
varying vec2 texCoord;
uniform sampler2D texture1;
uniform int method;
uniform float opa;
uniform vec4 uniformColor;
void main()
{
    vec4 c = texture2D(texture1, texCoord);
    if (method == 7) {
        c = uniformColor;
    } else if (method == 2) {
        c.a = floor(opa * 255.0 * (255.0 / 256.0)) / 255.0;
    } else if (method == 1) {
        c.a = floor(c.a * opa * 255.0 * (255.0 / 256.0)) / 255.0;
    } else if (method == 3) {
        c.rgb = c.rgb * opa * (255.0 / 256.0);
        c.a = 0.0;
    } else if (method == 4 || method == 5 || method == 6) {
        c.rgb = 1.0 - (1.0 - c.rgb) * opa * (255.0 / 256.0);
    } else if (method == 9) {
        c.a = 1.0;
    } else if (method == 11) {
        float f = (opa >= 0.999999) ? 1.0 : opa * (255.0 / 256.0);
        float a = c.a * f;
        c.rgb *= a;
        c.a = a;
    } else if (method == 12) {
        float f = (opa >= 0.999999) ? 1.0 : opa * (255.0 / 256.0);
        c.rgb *= f;
        c.a = f;
    } else if (method == 13) {
        float f = (opa >= 0.999999) ? 1.0 : opa * (255.0 / 256.0);
        c.rgb *= f;
        c.a *= f;
    } else if (method == 14) {
        c = uniformColor;
    }
    gl_FragColor = c;
}
)SHDR";

// ---- 覆盖层 shader（顶点复用 mesh VS）----
const char* kOverlayFSModern = R"SHDR(in vec2 texCoord;
out vec4 FragColor;
uniform sampler2D texture1;
uniform vec4 tint;
void main()
{
    FragColor = texture(texture1, texCoord) * tint;
}
)SHDR";
const char* kOverlayFSEs2 = R"SHDR(precision mediump float;
varying vec2 texCoord;
uniform sampler2D texture1;
uniform vec4 tint;
void main()
{
    gl_FragColor = texture2D(texture1, texCoord) * tint;
}
)SHDR";

const char* WindowVS() { static const std::string s = MakeShaderSource(kWindowVSModern, kWindowVSEs2); return s.c_str(); }
const char* WindowFS() { static const std::string s = MakeShaderSource(kWindowFSModern, kWindowFSEs2); return s.c_str(); }
const char* MeshVS() { static const std::string s = MakeShaderSource(kMeshVSModern, kMeshVSEs2); return s.c_str(); }
const char* MeshFS() { static const std::string s = MakeShaderSource(kMeshFSModern, kMeshFSEs2); return s.c_str(); }
const char* LayerFS() { static const std::string s = MakeShaderSource(kLayerFSModern, kLayerFSEs2); return s.c_str(); }
const char* OverlayFS() { static const std::string s = MakeShaderSource(kOverlayFSModern, kOverlayFSEs2); return s.c_str(); }

inline bool HasGLExtension(const char* name) { return sTVPGLExtensions.find(name) != sTVPGLExtensions.end(); }

// 顶点属性固定位置：location 0 = aPos，location 1 = aTexCoord
inline void BindAttribLocations(GLuint prog)
{
    glBindAttribLocation(prog, 0, "aPos");
    glBindAttribLocation(prog, 1, "aTexCoord");
}
} // namespace

namespace
{
// Switch 上逻辑线程与呈现线程共用同一个 EGL 上下文：GL 调用前必须确认
// 上下文在本线程 current（其他平台此函数为空实现，开销为零）。
inline void ensureGLCurrent() { TVPEnsureGLContextCurrent(); }

unsigned int CompileShader(unsigned int type, const char* src)
{
    unsigned int shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);
    int success = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success)
    {
        char log[512];
        glGetShaderInfoLog(shader, 512, nullptr, log);
        TVPConsoleLog("GLRenderBackend shader compile error: %s", log);
    }
    return shader;
}
} // namespace

GLRenderBackend::~GLRenderBackend()
{
    // 窗口合成资源
    if (program)
    {
        glDeleteProgram(program);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        glDeleteBuffers(1, &ebo);
        program = vao = vbo = ebo = 0;
    }
    // 2D 网格资源
    if (program_)
    {
        glDeleteProgram(program_);
        glDeleteVertexArrays(1, &vao_);
        glDeleteBuffers(1, &vbo_);
        glDeleteBuffers(1, &ibo_);
        program_ = vao_ = vbo_ = ibo_ = 0;
    }
    // Layer 合成资源
    if (programLayer_)
    {
        glDeleteProgram(programLayer_);
        programLayer_ = 0;
    }
    // 目标（FBO）
    for (Target* t : targets_)
    {
        if (t->fbo)
            glDeleteFramebuffers(1, &t->fbo);
        if (t->colorTex)
            glDeleteTextures(1, &t->colorTex);
        if (t->depthRbo)
            glDeleteRenderbuffers(1, &t->depthRbo);
        delete t;
    }
    targets_.clear();
    // 贴图（窗口贴图与一般贴图共用）
    for (Texture* t : textures_)
    {
        if (t->id)
            glDeleteTextures(1, &t->id);
        delete t;
    }
    textures_.clear();
}

GLRenderBackend::Texture* GLRenderBackend::FindTexture(void* handle) const
{
    for (Texture* t : textures_)
    {
        if (t == handle)
            return t;
    }
    return nullptr;
}

GLRenderBackend::Target* GLRenderBackend::FindTarget(void* handle) const
{
    for (Target* t : targets_)
    {
        if (t == handle)
            return t;
    }
    return nullptr;
}

void GLRenderBackend::FetchInfo()
{
    sTVPGLExtensions.clear();
    const GLubyte* vendor = glGetString(GL_VENDOR);
    const GLubyte* renderer = glGetString(GL_RENDERER);
    const GLubyte* version = glGetString(GL_VERSION);
    const GLubyte* glslVersion = glGetString(GL_SHADING_LANGUAGE_VERSION);

    ttstr log(TJS_N("OpenGL Profile: "));
    log += ttstr(krkr_gl_profile_name());
    TVPAddImportantLog(log);
    log = TJS_N("OpenGL Vendor: ");
    log += ttstr((const char*)vendor) + TJS_N(" / ") + ttstr((const char*)renderer);
    TVPAddImportantLog(log);
    log = TJS_N("OpenGL Version: ") + ttstr((const char*)version);
    TVPAddImportantLog(log);
    log = TJS_N("GLSL Version: ") + ttstr((const char*)glslVersion);
    TVPAddImportantLog(log);

    log = TJS_N("OpenGL extensions:");
    if (IsES2Profile() || !g_glGetStringi)
    {
        // GLES2 只能用 glGetString(GL_EXTENSIONS)（空格分隔的单个字符串）
        const GLubyte* exts = glGetString(GL_EXTENSIONS);
        if (exts)
        {
            std::string all((const char*)exts);
            size_t pos = 0;
            while (pos < all.size())
            {
                size_t end = all.find(' ', pos);
                if (end == std::string::npos) end = all.size();
                if (end > pos)
                {
                    std::string e = all.substr(pos, end - pos);
                    sTVPGLExtensions.emplace(e);
                    log += " " + ttstr(e.c_str());
                }
                pos = end + 1;
            }
        }
    }
    else
    {
        GLint numExtensions = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &numExtensions);
        log += " (" + ttstr((int)numExtensions) + "):";
        for (int i = 0; i < numExtensions; i++)
        {
            const GLubyte* ext = glGetStringi(GL_EXTENSIONS, i);
            if (!ext) continue;
            sTVPGLExtensions.emplace(std::string((const char*)ext));
            log += " " + ttstr((const char*)ext);
        }
    }
    TVPAddImportantLog(log);
}

//---------------------------------------------------------------------------
// 窗口合成（iTVPRenderBackend）
//---------------------------------------------------------------------------
bool GLRenderBackend::EnsureResources()
{
    if (program != 0 && glIsProgram(program) == GL_TRUE)
        return true;

    // 创建 shader program
    GLuint vs = CompileShader(GL_VERTEX_SHADER, WindowVS());
    GLuint fs = CompileShader(GL_FRAGMENT_SHADER, WindowFS());
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    BindAttribLocations(prog);
    glLinkProgram(prog);
    GLint success;
    glGetProgramiv(prog, GL_LINK_STATUS, &success);
    if (!success)
    {
        char log[512];
        glGetProgramInfoLog(prog, 512, nullptr, log);
        TVPConsoleLog("Program link error: %s", log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);

    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glGenBuffers(1, &ebo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    // 顶点数据
    float vertices[] = {
        // 位置          // 纹理坐标
        0.0f, 0.0f, 0.0f, 0.0f, 1.0f, // 左下
        1.0f, 0.0f, 0.0f, 1.0f, 1.0f, // 右下
        1.0f, 1.0f, 0.0f, 1.0f, 0.0f, // 右上
        0.0f, 1.0f, 0.0f, 0.0f, 0.0f, // 左上
    };
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    // EBO
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    uint16_t indices[] = {
        0, 1, 2, // 第一个三角形
        2, 3, 0  // 第二个三角形
    };
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);

    // 位置属性
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    // 纹理坐标属性
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float),
                          (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);

    // uniform location 只查询一次（原实现每帧每节点查询）
    locTexture = glGetUniformLocation(prog, "texture1");
    locWindowSize = glGetUniformLocation(prog, "windowSize");
    locPosition = glGetUniformLocation(prog, "texture_Position");
    locSize = glGetUniformLocation(prog, "texture_Size");

    program = prog;
    return true;
}

void GLRenderBackend::BeginFrame(int w, int h)
{
    ensureGLCurrent();
    viewportW = w;
    viewportH = h;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glClear(GL_COLOR_BUFFER_BIT);
    if (!EnsureResources())
        return;
    glUseProgram(program);
    glViewport(0, 0, w, h);
    glBindVertexArray(vao);
}

void GLRenderBackend::EndFrame()
{
    ensureGLCurrent();
    // 呈现交给平台钩子（SDL_GL_SwapWindow / eglSwapBuffers）
    TVPSwapBuffersBackend();
}

void GLRenderBackend::DrawWindowTexture(void* handle, float posX, float posY, float width, float height)
{
    ensureGLCurrent();
    Texture* tex = FindTexture(handle);
    if (!tex)
        return;
    int w = viewportW, h = viewportH;
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex->id);
    glUniform1i(locTexture, 0);
    glUniform2f(locWindowSize, w, h);
    // 与原始实现一致：以归一化坐标传给 shader
    glUniform2f(locPosition, posX / w, posY / h);
    glUniform2f(locSize, width / w, height / h);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
}

//---------------------------------------------------------------------------
// 贴图（窗口贴图与一般贴图共用同一实现）
//---------------------------------------------------------------------------
void* GLRenderBackend::CreateWindowTexture(int width, int height)
{
    ensureGLCurrent();
    if (width <= 0 || height <= 0)
        return nullptr;
    // 窗口贴图单独创建：不用 mipmap。
    // 它每帧被整幅 UpdateWindowTexture 覆盖一次，而以 1:1 / letterbox 缩放上屏，
    // 采样永远到不了 mip 层 —— 原来的实现每帧都要 glGenerateMipmap 一次
    // 1280x720（约 1.3MB × 若干级重采样），纯属浪费。
    Texture* texture = new Texture();
    texture->width = width;
    texture->height = height;
    glGenTextures(1, &texture->id);
    glBindTexture(GL_TEXTURE_2D, texture->id);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    textures_.push_back(texture);
    return texture;
}

bool GLRenderBackend::TexturesUseMipmap() const
{
    // GLES2 的 NPOT 纹理不允许 mipmap（会变成不完整纹理采样为黑），统一退回线性过滤
    return !IsES2Profile();
}

// 上传 RGBA 子矩形。GLES2 没有 GL_UNPACK_ROW_LENGTH：pitch 不紧密时按行拷到
// 暂存缓冲；桌面 GL / GLES3 直接用像素存储参数。
void GLRenderBackend::UploadSubImage(int x, int y, int w, int h,
                                     const uint8_t* pixels, int pitch)
{
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (IsES2Profile())
    {
        const size_t rowBytes = (size_t)w * 4;
        if ((size_t)pitch != rowBytes)
        {
            uploadScratch_.resize(rowBytes * (size_t)h);
            for (int r = 0; r < h; ++r)
                std::memcpy(uploadScratch_.data() + (size_t)r * rowBytes,
                            pixels + (size_t)r * pitch, rowBytes);
            pixels = uploadScratch_.data();
        }
        glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    }
    else
    {
        glPixelStorei(GL_UNPACK_ROW_LENGTH, pitch / 4);
        glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    }
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
}

void GLRenderBackend::UpdateWindowTexture(void* handle, const uint8_t* buff, int width, int height, int pitch)
{
    ensureGLCurrent();
    Texture* texture = FindTexture(handle);
    if (!texture || !buff || width <= 0 || height <= 0)
        return;
    glBindTexture(GL_TEXTURE_2D, texture->id);
    UploadSubImage(0, 0, width, height, buff, pitch);
    // 不生成 mipmap（见 CreateWindowTexture）。
    // 一般贴图（CreateTexture/UpdateTexture）保持原行为，emote 网格缩小采样还要用。
}

void GLRenderBackend::DestroyWindowTexture(void* handle)
{
    ensureGLCurrent();
    DestroyTexture(handle);
}

//---------------------------------------------------------------------------
// 2D 网格渲染（一般贴图 + 离屏网格绘制）
//---------------------------------------------------------------------------
bool GLRenderBackend::EnsureMeshProgram()
{
    if (program_ != 0 && glIsProgram(program_) == GL_TRUE)
        return true;

    unsigned int vs = CompileShader(GL_VERTEX_SHADER, MeshVS());
    unsigned int fs = CompileShader(GL_FRAGMENT_SHADER, MeshFS());
    unsigned int prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    BindAttribLocations(prog);
    glLinkProgram(prog);
    int success = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &success);
    if (!success)
    {
        char log[512];
        glGetProgramInfoLog(prog, 512, nullptr, log);
        TVPConsoleLog("GLRenderBackend mesh program link error: %s", log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);

    glGenVertexArrays(1, &vao_);
    glBindVertexArray(vao_);

    // uniform location 只查询一次
    locTexture_ = glGetUniformLocation(prog, "texture1");
    locMask_ = glGetUniformLocation(prog, "maskTexture");
    locEnableMask_ = glGetUniformLocation(prog, "enableMask");
    locEnableColor_ = glGetUniformLocation(prog, "enableColor");
    locOpa_ = glGetUniformLocation(prog, "opa");
    locUniformColor_ = glGetUniformLocation(prog, "uniformColor");
    locColorModulation_ = glGetUniformLocation(prog, "colorModulation");
    locViewportSize_ = glGetUniformLocation(prog, "viewportSize");

    program_ = prog;
    return true;
}

//---------------------------------------------------------------------------
// Layer 合成 shader program（复用网格路径的 VAO/VBO/IBO 与顶点属性）
//---------------------------------------------------------------------------
bool GLRenderBackend::EnsureLayerProgram()
{
    if (programLayer_ != 0 && glIsProgram(programLayer_) == GL_TRUE)
        return true;

    unsigned int vs = CompileShader(GL_VERTEX_SHADER, MeshVS());
    unsigned int fs = CompileShader(GL_FRAGMENT_SHADER, LayerFS());
    unsigned int prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    BindAttribLocations(prog);
    glLinkProgram(prog);
    int success = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &success);
    if (!success)
    {
        char log[512];
        glGetProgramInfoLog(prog, 512, nullptr, log);
        TVPConsoleLog("GLRenderBackend layer program link error: %s", log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);

    locLayerTexture_ = glGetUniformLocation(prog, "texture1");
    locLayerMethod_ = glGetUniformLocation(prog, "method");
    locLayerOpa_ = glGetUniformLocation(prog, "opa");
    locLayerUniformColor_ = glGetUniformLocation(prog, "uniformColor");

    programLayer_ = prog;
    return true;
}

//---------------------------------------------------------------------------
// 目标（FBO）
//---------------------------------------------------------------------------
void* GLRenderBackend::CreateTarget(int width, int height)
{
    ensureGLCurrent();
    if (width <= 0 || height <= 0)
        return nullptr;

    Target* target = new Target();
    target->width = width;
    target->height = height;

    // 颜色纹理
    glGenTextures(1, &target->colorTex);
    glBindTexture(GL_TEXTURE_2D, target->colorTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    // 颜色纹理的采样包装（DrawWindowTexture/DrawMesh 按 Texture* 句柄查找）
    target->texture = new Texture();
    target->texture->id = target->colorTex;
    target->texture->width = width;
    target->texture->height = height;
    textures_.push_back(target->texture);

    // 深度用 renderbuffer（桌面 GL / GLES3 / GLES2 核心都支持，不需要深度纹理扩展）
    GLenum depthFormat = GL_DEPTH_COMPONENT24;
    if (IsES2Profile() && !HasGLExtension("GL_OES_depth24"))
        depthFormat = GL_DEPTH_COMPONENT16;
    glGenRenderbuffers(1, &target->depthRbo);
    glBindRenderbuffer(GL_RENDERBUFFER, target->depthRbo);
    glRenderbufferStorage(GL_RENDERBUFFER, depthFormat, width, height);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    // FBO
    glGenFramebuffers(1, &target->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, target->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target->colorTex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, target->depthRbo);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
    {
        TVPConsoleLog("GLRenderBackend framebuffer incomplete!");
    }

    targets_.push_back(target);
    return target;
}

void GLRenderBackend::DestroyTarget(void* handle)
{
    ensureGLCurrent();
    Target* target = FindTarget(handle);
    if (!target)
        return;
    if (currentTarget_ == target)
        currentTarget_ = nullptr;
    if (maskTarget_ == target)
        maskTarget_ = nullptr;
    for (size_t i = 0; i < targets_.size(); i++)
    {
        if (targets_[i] == target)
        {
            targets_.erase(targets_.begin() + i);
            break;
        }
    }
    glDeleteFramebuffers(1, &target->fbo);
    glDeleteTextures(1, &target->colorTex);
    glDeleteRenderbuffers(1, &target->depthRbo);
    if (target->texture)
    {
        for (size_t i = 0; i < textures_.size(); i++)
        {
            if (textures_[i] == target->texture)
            {
                textures_.erase(textures_.begin() + i);
                break;
            }
        }
        delete target->texture;
    }
    delete target;
}

void GLRenderBackend::SetTarget(void* handle)
{
    ensureGLCurrent();
    if (!EnsureMeshProgram())
        return;
    currentTarget_ = FindTarget(handle);
    if (!currentTarget_)
        return;

    glBindFramebuffer(GL_FRAMEBUFFER, currentTarget_->fbo);
    glViewport(0, 0, currentTarget_->width, currentTarget_->height);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    if (IsDesktopProfile())
        glClearDepth(-1.0);
    else
        glClearDepthf(-1.0f);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_GEQUAL);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
    glUseProgram(program_);
    glBindVertexArray(vao_);
}

void GLRenderBackend::ClearTarget(bool clearColor)
{
    ensureGLCurrent();
    if (!currentTarget_)
        return;
    glBindFramebuffer(GL_FRAMEBUFFER, currentTarget_->fbo);
    if (clearColor)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    else
        glClear(GL_DEPTH_BUFFER_BIT);
}

uint8_t* GLRenderBackend::LockTarget(void* handle, int& pitch)
{
    ensureGLCurrent();
    Target* target = FindTarget(handle);
    if (!target)
        return nullptr;
    // GPU-only targets do not need an additional full-size CPU image.
    target->readback.resize((size_t)target->width * target->height * 4);
    glBindFramebuffer(GL_FRAMEBUFFER, target->fbo);
    glReadPixels(0, 0, target->width, target->height, GL_RGBA, GL_UNSIGNED_BYTE,
                 target->readback.data());
    pitch = target->width * 4;
    return target->readback.data();
}

void GLRenderBackend::UnlockTarget(void* handle)
{
    ensureGLCurrent();
    (void)handle;
}

uint8_t* GLRenderBackend::LockTexture(void* handle, int& pitch)
{
    ensureGLCurrent();
    // 离屏目标的颜色贴图（DrawDevice 合成结果）：直接复用目标回读
    for (Target* target : targets_)
    {
        if (target->texture == handle)
            return LockTarget(target, pitch);
    }

    // 一般贴图（如软渲染设备上传的 scratch 贴图）：挂到临时 FBO 读回
    Texture* texture = FindTexture(handle);
    if (!texture)
        return nullptr;
    if (!readbackFbo_)
        glGenFramebuffers(1, &readbackFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, readbackFbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture->id, 0);
    const bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    if (complete)
    {
        texture->readback.resize((size_t)texture->width * texture->height * 4);
        glReadPixels(0, 0, texture->width, texture->height, GL_RGBA, GL_UNSIGNED_BYTE,
                     texture->readback.data());
    }
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, currentTarget_ ? currentTarget_->fbo : 0);
    if (!complete)
        return nullptr;
    pitch = texture->width * 4;
    return texture->readback.data();
}

void* GLRenderBackend::GetTargetTexture(void* handle)
{
    Target* target = FindTarget(handle);
    if (!target)
        return nullptr;
    // 目标的颜色纹理可直接作为采样源（返回 Texture*，与 DrawMesh/DrawWindowTexture 的句柄匹配）
    return target->texture;
}

void GLRenderBackend::UpdateTargetTexture(void* handle,
                                          const uint8_t* pixels,
                                          int width,
                                          int height,
                                          int pitch)
{
    ensureGLCurrent();
    Target* target = FindTarget(handle);
    if (!target || !pixels)
        return;
    glBindTexture(GL_TEXTURE_2D, target->colorTex);
    UploadSubImage(0, 0, width, height, pixels, pitch);
}

//---------------------------------------------------------------------------
// 一般贴图（与窗口贴图共用同一实现）
//---------------------------------------------------------------------------
void* GLRenderBackend::CreateTexture(int width, int height)
{
    ensureGLCurrent();
    if (width <= 0 || height <= 0)
        return nullptr;
    Texture* texture = new Texture();
    texture->width = width;
    texture->height = height;
    glGenTextures(1, &texture->id);
    glBindTexture(GL_TEXTURE_2D, texture->id);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                    TexturesUseMipmap() ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    textures_.push_back(texture);
    return texture;
}

void GLRenderBackend::UpdateTexture(void* handle, const uint8_t* pixels, int width, int height, int pitch)
{
    ensureGLCurrent();
    Texture* texture = FindTexture(handle);
    if (!texture || !pixels)
        return;
    glBindTexture(GL_TEXTURE_2D, texture->id);
    UploadSubImage(0, 0, width, height, pixels, pitch);
    if (TexturesUseMipmap())
        glGenerateMipmap(GL_TEXTURE_2D); // 与迁移前 emoteplayer 行为一致
}

void GLRenderBackend::UploadTextureRect(void* handle, int x, int y, int width, int height,
                                        const uint8_t* pixels, int pitch)
{
    ensureGLCurrent();
    // 子矩形上传：GL 原生 glTexSubImage2D 带偏移，无需单独暂存。
    // 默认路径（x=y=0 且整幅）与 UpdateTexture 完全一致。
    Texture* texture = FindTexture(handle);
    if (!texture || !pixels || width <= 0 || height <= 0)
        return;
    glBindTexture(GL_TEXTURE_2D, texture->id);
    UploadSubImage(x, y, width, height, pixels, pitch);
    if (TexturesUseMipmap())
        glGenerateMipmap(GL_TEXTURE_2D); // 保持采样行为（MIN_FILTER 用 mipmap）
}

void GLRenderBackend::DestroyTexture(void* handle)
{
    ensureGLCurrent();
    Texture* texture = FindTexture(handle);
    if (!texture)
        return;
    for (size_t i = 0; i < textures_.size(); i++)
    {
        if (textures_[i] == texture)
        {
            textures_.erase(textures_.begin() + i);
            break;
        }
    }
    glDeleteTextures(1, &texture->id);
    delete texture;
}

//---------------------------------------------------------------------------
// 绘制状态
//---------------------------------------------------------------------------
void GLRenderBackend::SetMask(void* handle)
{
    maskTarget_ = FindTarget(handle);
}

void GLRenderBackend::SetBlend(int mode, float opacity, const float* uniformColor,
                               const float* colorModulation)
{
    // 批绘制（DrawQuads 默认实现）从这里取 opacity/染色：DrawMesh 是逐次参数，
    // 而 DrawQuads 只表达"当前状态"，不记录就会退化成全不透明。
    blendOpacity_ = opacity;
    const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    std::memcpy(blendModulation_, colorModulation ? colorModulation : white,
                sizeof(blendModulation_));
    if (iTVPRenderBackend::IsRMBlend(mode))
        applyRMBlend(mode, opacity, uniformColor);
    else
        applyEmoteBlend(mode, uniformColor);
}

void GLRenderBackend::applyEmoteBlend(int mode, const float* uniformColor)
{
    blendMode_ = mode;
    skipDraw_ = (mode == 6);
    enableColor_ = false;
    if (mode == 21 && uniformColor)
    {
        enableColor_ = true;
        std::memcpy(uniformColor_, uniformColor, sizeof(uniformColor_));
    }
    if (skipDraw_)
        return;
    glEnable(GL_BLEND);
    switch (mode)
    {
        case 0:
        case 3:
        default:
            glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_MAX);
            break;
        case 1:
        case 4:
            glBlendFuncSeparate(GL_DST_COLOR, GL_ONE, GL_ZERO, GL_ONE);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
        case 21:
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
    }
}

void GLRenderBackend::DrawMesh(const float* vertices,
                               int vertexCount,
                               const uint16_t* indices,
                               int indexCount,
                               void* handle,
                               float opacity,
                               const float* colorModulation)
{
    ensureGLCurrent();
    if (skipDraw_ || !currentTarget_ || !vertices || !indices || vertexCount <= 0 || indexCount <= 0)
        return;
    Texture* texture = FindTexture(handle);
    if (!texture)
        return;
    if (!EnsureMeshProgram())
        return;

    size_t vertexBytes = (size_t)vertexCount * 4 * sizeof(float);
    size_t indexBytes = (size_t)indexCount * sizeof(uint16_t);

    // VBO/IBO（按需增长复用）
    if (vbo_ == 0)
        glGenBuffers(1, &vbo_);
    if (ibo_ == 0)
        glGenBuffers(1, &ibo_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    if (vertexBytes > vboSize_)
    {
        glBufferData(GL_ARRAY_BUFFER, vertexBytes, vertices, GL_DYNAMIC_DRAW);
        vboSize_ = vertexBytes;
    }
    else
    {
        glBufferSubData(GL_ARRAY_BUFFER, 0, vertexBytes, vertices);
    }
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_);
    if (indexBytes > iboSize_)
    {
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indexBytes, indices, GL_STATIC_DRAW);
        iboSize_ = indexBytes;
    }
    else if (indexCount > 0)
    {
        glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, indexBytes, indices);
    }

    // 顶点属性：aPos(location 0, vec2) + aTexCoord(location 1, vec2)，交错 4 float
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);

    glUseProgram(program_);
    glUniform1f(locOpa_, opacity);

    bool useMask = (maskTarget_ != nullptr);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture->id);
    glUniform1i(locTexture_, 0);
    glUniform1i(locEnableMask_, useMask ? GL_TRUE : GL_FALSE);
    glUniform1i(locEnableColor_, enableColor_ ? GL_TRUE : GL_FALSE);
    glUniform4f(locUniformColor_, uniformColor_[0], uniformColor_[1], uniformColor_[2],
                uniformColor_[3]);
    const float whiteModulation[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float* modulation = colorModulation ? colorModulation : whiteModulation;
    glUniform4f(locColorModulation_, modulation[0], modulation[1], modulation[2], modulation[3]);
    glUniform2f(locViewportSize_, (float)currentTarget_->width, (float)currentTarget_->height);
    if (useMask)
    {
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, maskTarget_->colorTex);
        glUniform1i(locMask_, 1);
    }
    glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_SHORT, 0);
}

//---------------------------------------------------------------------------
// 批绘制：整批一次上传 + 一次 draw
//
// 基类默认实现是逐 quad 转调 DrawMesh，于是每个 quad 都要重来一遍：
//   glBindBuffer×2 → glBufferSubData×2 → 10 个 glUniform → glDrawElements
// 1000 个 quad 就是 1000 套。这里把整批当成一个 mesh：
//   1) 状态（program / 纹理 / 蒙版 / 混合参数）每批只绑一次
//   2) 顶点整段一次上传（批次从偏移 0 开始，不累积，索引无需 baseVertex ——
//      GLES 也没有 glDrawElementsBaseVertex）
//   3) 索引补上 4*q 顶点基址后展开，按 16000 quad 分块（uint16 上限 65535 顶点）
//   4) 每块一次 glDrawElements
//---------------------------------------------------------------------------
void GLRenderBackend::DrawQuads(void* textureHandle, const float* vertices, int quadCount,
                                const uint16_t* indices, int indexCount)
{
    ensureGLCurrent();
    if (skipDraw_ || !currentTarget_ || !vertices || quadCount <= 0)
        return;
    Texture* texture = FindTexture(textureHandle);
    if (!texture || !EnsureMeshProgram())
        return;

    // opacity / 染色属于"当前混合状态"（批接口不带这两个参数），
    // 与基类默认实现取同一来源，行为一致。
    const float opacity = GetBlendOpacity();
    const float* modulation = GetBlendModulation();

    if (vbo_ == 0)
        glGenBuffers(1, &vbo_);
    if (ibo_ == 0)
        glGenBuffers(1, &ibo_);

    glBindVertexArray(vao_);
    glUseProgram(program_);
    glUniform1f(locOpa_, opacity);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture->id);
    glUniform1i(locTexture_, 0);
    const bool useMask = (maskTarget_ != nullptr);
    glUniform1i(locEnableMask_, useMask ? GL_TRUE : GL_FALSE);
    glUniform1i(locEnableColor_, enableColor_ ? GL_TRUE : GL_FALSE);
    glUniform4f(locUniformColor_, uniformColor_[0], uniformColor_[1], uniformColor_[2],
                uniformColor_[3]);
    glUniform4f(locColorModulation_, modulation[0], modulation[1], modulation[2], modulation[3]);
    glUniform2f(locViewportSize_, (float)currentTarget_->width, (float)currentTarget_->height);
    if (useMask)
    {
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, maskTarget_->colorTex);
        glUniform1i(locMask_, 1);
        glActiveTexture(GL_TEXTURE0);
    }

    const uint16_t defaultIdx[6] = {0, 1, 2, 2, 3, 0};
    const uint16_t* srcIdx = (indices && indexCount >= quadCount * 6) ? indices : defaultIdx;

    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    // 属性指针每次批绑定一次即可（VAO 已恢复为 vao_，不会污染别的 VAO）
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
                          (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);

    constexpr int kQuadsPerChunk = 16000; // 64000 顶点，留出 uint16 余量
    for (int start = 0; start < quadCount; start += kQuadsPerChunk)
    {
        const int n = std::min(kQuadsPerChunk, quadCount - start);
        const float* srcV = vertices + (size_t)start * 16;
        const size_t vertexBytes = (size_t)n * 4 * sizeof(float);
        const size_t indexBytes = (size_t)n * 6 * sizeof(uint16_t);

        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        if (vertexBytes > vboSize_)
        {
            glBufferData(GL_ARRAY_BUFFER, vertexBytes, srcV, GL_DYNAMIC_DRAW);
            vboSize_ = vertexBytes;
        }
        else
        {
            glBufferSubData(GL_ARRAY_BUFFER, 0, vertexBytes, srcV);
        }

        // 索引展开：dst[q*6+k] = srcIdx[k] + 4*q
        quadIdxScratch_.resize((size_t)n * 6);
        uint16_t* dst = quadIdxScratch_.data();
        const uint16_t b0 = srcIdx[0], b1 = srcIdx[1], b2 = srcIdx[2];
        const uint16_t b3 = srcIdx[3], b4 = srcIdx[4], b5 = srcIdx[5];
        for (int q = 0; q < n; ++q)
        {
            const uint16_t base = (uint16_t)(q * 4);
            uint16_t* d = dst + (size_t)q * 6;
            d[0] = (uint16_t)(b0 + base);
            d[1] = (uint16_t)(b1 + base);
            d[2] = (uint16_t)(b2 + base);
            d[3] = (uint16_t)(b3 + base);
            d[4] = (uint16_t)(b4 + base);
            d[5] = (uint16_t)(b5 + base);
        }

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_);
        if (indexBytes > iboSize_)
        {
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, indexBytes, dst, GL_STREAM_DRAW);
            iboSize_ = indexBytes;
        }
        else
        {
            glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, indexBytes, dst);
        }

        glDrawElements(GL_TRIANGLES, (GLsizei)(n * 6), GL_UNSIGNED_SHORT, 0);
    }
}

//---------------------------------------------------------------------------
// Layer 合成（图层合成路径，软件 RenderManager 语义）
//---------------------------------------------------------------------------
void GLRenderBackend::applyRMBlend(int method, float opacity, const float* uniformColor)
{
    layerMethod_ = method;
    layerOpa_ = opacity;
    if (uniformColor)
        std::memcpy(layerUniformColor_, uniformColor, sizeof(layerUniformColor_));

    // 各方法对应的固定函数混合状态（与软件 RenderManager bm* 语义一致）：
    glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
    switch (method)
    {
        case iTVPRenderBackend::BM_COPY:
        case iTVPRenderBackend::BM_FILL:
        case iTVPRenderBackend::BM_COPYOPAQUE:
            // 直写（覆盖）
            glDisable(GL_BLEND);
            break;
        case iTVPRenderBackend::BM_ALPHA:
        case iTVPRenderBackend::BM_CONSTALPHA:
            // dest = src*f + dest*(1-f)，f 由 shader 折算后的 alpha 通道给出（全通道）
            glEnable(GL_BLEND);
            glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA,
                                GL_ONE_MINUS_SRC_ALPHA);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
        case iTVPRenderBackend::BM_ADD_RM:
            // 饱和加（含 alpha 通道由 shader 置 0 保证目标 alpha 不变）
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
        case iTVPRenderBackend::BM_SUB:
            // 饱和减（REVERSE_SUBTRACT：dst - src，输出钳制到 [0,1]）
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
            glBlendEquationSeparate(GL_FUNC_REVERSE_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT);
            break;
        case iTVPRenderBackend::BM_MUL_RM:
            // dest.rgb *= src.rgb；alpha 清 0（软件 MulBlend 语义）
            glEnable(GL_BLEND);
            glBlendFuncSeparate(GL_DST_COLOR, GL_ZERO, GL_ZERO, GL_ZERO);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
        case iTVPRenderBackend::BM_MUL_HDA:
            // dest.rgb *= src.rgb；alpha 保留（MulBlend_HDA）
            glEnable(GL_BLEND);
            glBlendFuncSeparate(GL_DST_COLOR, GL_ZERO, GL_ONE, GL_ZERO);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
        case iTVPRenderBackend::BM_COPYCOLOR:
            // dest = (dest & A) | (src & RGB)
            glEnable(GL_BLEND);
            glBlendFuncSeparate(GL_ONE, GL_ZERO, GL_ZERO, GL_ONE);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
        case iTVPRenderBackend::BM_COPYMASK:
            // dest = (dest & RGB) | (src & A)
            glEnable(GL_BLEND);
            glBlendFuncSeparate(GL_ZERO, GL_ONE, GL_ONE, GL_ZERO);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
        case iTVPRenderBackend::BM_PREMUL_ALPHA:
        case iTVPRenderBackend::BM_PREMUL_OPAQUE:
        case iTVPRenderBackend::BM_PREMUL_OVER:
        case iTVPRenderBackend::BM_PREMUL_FILL:
            // 片元已输出预乘颜色/alpha：标准 source-over 预乘混合
            glEnable(GL_BLEND);
            glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
        default:
            glEnable(GL_BLEND);
            glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA,
                                GL_ONE_MINUS_SRC_ALPHA);
            glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
            break;
    }
}

void GLRenderBackend::DrawRect(void* handle,
                               float x,
                               float y,
                               float w,
                               float h,
                               float u0,
                               float v0,
                               float u1,
                               float v1)
{
    ensureGLCurrent();
    if (!currentTarget_ || !handle)
        return;
    Texture* texture = FindTexture(handle);
    if (!texture)
        return;
    if (!EnsureLayerProgram())
        return;

    // 目标像素坐标 → NDC（与 DrawDeviceD3D 的 Layer 合成路径同一约定：
    // 内容 y 向下，内容顶 t=0 → NDC -1；GL 的 FBO 行序使回读与 VK/SW 一致）
    float tw = (float)currentTarget_->width, th = (float)currentTarget_->height;
    float lndc = x / tw * 2.0f - 1.0f;
    float tndc = y / th * 2.0f - 1.0f;
    float rndc = (x + w) / tw * 2.0f - 1.0f;
    float bndc = (y + h) / th * 2.0f - 1.0f;
    float v[16] = {
        lndc, tndc, u0, v0, //
        rndc, tndc, u1, v0, //
        rndc, bndc, u1, v1, //
        lndc, bndc, u0, v1, //
    };
    uint16_t idx[] = {0, 1, 2, 2, 3, 0};

    // VBO/IBO（与 DrawMesh 共用同一缓冲，按需增长）
    size_t vertexBytes = sizeof(v);
    size_t indexBytes = sizeof(idx);
    if (vbo_ == 0)
        glGenBuffers(1, &vbo_);
    if (ibo_ == 0)
        glGenBuffers(1, &ibo_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    if (vertexBytes > vboSize_)
    {
        glBufferData(GL_ARRAY_BUFFER, vertexBytes, v, GL_DYNAMIC_DRAW);
        vboSize_ = vertexBytes;
    }
    else
    {
        glBufferSubData(GL_ARRAY_BUFFER, 0, vertexBytes, v);
    }
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_);
    if (indexBytes > iboSize_)
    {
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indexBytes, idx, GL_STATIC_DRAW);
        iboSize_ = indexBytes;
    }
    else
    {
        glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, indexBytes, idx);
    }

    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);

    glUseProgram(programLayer_);
    glUniform1i(locLayerMethod_, layerMethod_ - iTVPRenderBackend::BM_COPY);
    glUniform1f(locLayerOpa_, layerOpa_);
    glUniform4f(locLayerUniformColor_, layerUniformColor_[0], layerUniformColor_[1],
                layerUniformColor_[2], layerUniformColor_[3]);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture->id);
    glUniform1i(locLayerTexture_, 0);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
}

//---------------------------------------------------------------------------
// 覆盖层（FPS 方块 / 虚拟光标位图）
//
// 独立于 mesh 管线：自己一套 program/VAO/VBO，只画到默认 framebuffer。
// 这样既不污染 currentTarget_/enableColor_ 等成员状态，也不依赖帧内
// 最后一次 SetTarget 绑定的是哪个 FBO —— 原来 glScissor+glClear 直接作用
// 在"当前绑定的 FBO"上，若合成结束时没解绑 layer target，FPS/光标会被
// 画到离屏目标里而不上屏。
//---------------------------------------------------------------------------
bool GLRenderBackend::EnsureOverlayProgram()
{
    ensureGLCurrent();
    if (overlayProgram_ != 0 && glIsProgram(overlayProgram_) == GL_TRUE)
        return true;

    unsigned int vs = CompileShader(GL_VERTEX_SHADER, MeshVS());
    unsigned int fs = CompileShader(GL_FRAGMENT_SHADER, OverlayFS());
    unsigned int prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    BindAttribLocations(prog);
    glLinkProgram(prog);
    int success = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &success);
    if (!success)
    {
        char log[512];
        glGetProgramInfoLog(prog, 512, nullptr, log);
        TVPConsoleLog("GLRenderBackend overlay program link error: %s", log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!success)
        return false;

    locOvTexture_ = glGetUniformLocation(prog, "texture1");
    locOvTint_ = glGetUniformLocation(prog, "tint");

    glGenVertexArrays(1, &overlayVao_);
    glGenBuffers(1, &overlayVbo_);
    glGenBuffers(1, &overlayIbo_);

    glBindVertexArray(overlayVao_);
    glBindBuffer(GL_ARRAY_BUFFER, overlayVbo_);
    glBufferData(GL_ARRAY_BUFFER, 16 * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
                          (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);
    const uint16_t idx[6] = {0, 1, 2, 2, 3, 0};
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, overlayIbo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);
    glBindVertexArray(0);

    // 1x1 白纹理：纯色矩形靠 tint 着色，省一套管线
    const uint8_t white[4] = {255, 255, 255, 255};
    glGenTextures(1, &overlayWhiteTex_);
    glBindTexture(GL_TEXTURE_2D, overlayWhiteTex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    overlayProgram_ = prog;
    return true;
}

void GLRenderBackend::DrawOverlayQuad(unsigned int texId, float x, float y, float w, float h,
                                      float r, float g, float b, float a)
{
    ensureGLCurrent();
    if (texId == 0 || w <= 0.5f || h <= 0.5f || !EnsureOverlayProgram())
        return;

    const int vw = viewportW > 0 ? viewportW : 1280;
    const int vh = viewportH > 0 ? viewportH : 720;

    // 窗口像素坐标（y 从屏幕顶部量）→ NDC。
    // UV：位图第 0 行是图像顶部，GL 纹理 v=0 对应该行，所以顶部顶点用 v=0。
    const float l = x / (float)vw * 2.0f - 1.0f;
    const float rr = (x + w) / (float)vw * 2.0f - 1.0f;
    const float t = 1.0f - y / (float)vh * 2.0f;
    const float bb = 1.0f - (y + h) / (float)vh * 2.0f;
    const float v[16] = {
        l,  t,  0.0f, 0.0f,
        rr, t,  1.0f, 0.0f,
        rr, bb, 1.0f, 1.0f,
        l,  bb, 0.0f, 1.0f,
    };

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, vw, vh);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glUseProgram(overlayProgram_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texId);
    glUniform1i(locOvTexture_, 0);
    glUniform4f(locOvTint_, r, g, b, a);

    glBindVertexArray(overlayVao_);
    glBindBuffer(GL_ARRAY_BUFFER, overlayVbo_);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(v), v);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
    glBindVertexArray(0);
    glDisable(GL_BLEND);
}

void GLRenderBackend::OverlayRect(float x, float y, float w, float h,
                                  float r, float g, float b, float a)
{
    if (!EnsureOverlayProgram())
        return;
    DrawOverlayQuad(overlayWhiteTex_, x, y, w, h, r, g, b, a);
}

void* GLRenderBackend::OverlayImageCreate(const uint8_t* rgba, int w, int h)
{
    ensureGLCurrent();
    if (!rgba || w <= 0 || h <= 0)
        return nullptr;
    Texture* texture = new Texture();
    texture->width = w;
    texture->height = h;
    glGenTextures(1, &texture->id);
    glBindTexture(GL_TEXTURE_2D, texture->id);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    // 光标按 1:1 画，不要 mipmap（GL_LINEAR_MIPMAP_LINEAR 在 1:1 下也会发糊）
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    textures_.push_back(texture);
    return texture;
}

void GLRenderBackend::OverlayImageDraw(void* handle, float x, float y, float w, float h)
{
    Texture* texture = FindTexture(handle);
    if (!texture)
        return;
    DrawOverlayQuad(texture->id, x, y, w, h, 1.0f, 1.0f, 1.0f, 1.0f);
}

// 兼容保留：历史接口（当前无外部调用者），供扩展检查使用
bool checkGLExtension(const std::string& extname)
{
    return sTVPGLExtensions.find(extname) != sTVPGLExtensions.end();
}
} // namespace krkrsdl3

//---------------------------------------------------------------------------
// 静态注册：合并后端（窗口合成 + 2D 网格）一次性注册三种运行时配置
//---------------------------------------------------------------------------
namespace
{
struct GLRenderBackendAutoRegister
{
    GLRenderBackendAutoRegister()
    {
        static const struct
        {
            const char* name;
            const char* description;
        } kVariants[] = {
            {"opengl", "OpenGL Core (desktop: 3.3 / 3.1 / 3.0)"},
            {"gles3", "OpenGL ES 3.0"},
            {"gles2", "OpenGL ES 2.0"},
        };
        for (const auto& v : kVariants)
        {
            krkrsdl3::TVPRenderBackendDesc desc{};
            desc.name = v.name;
            desc.description = v.description;
            desc.probe = nullptr; // 编译进来即可用（上下文由平台入口创建）
            desc.create = nullptr;
            krkrsdl3::TVPRegisterRenderBackend(desc);
        }
    }
} gGLRenderBackendAutoRegister;
} // namespace
