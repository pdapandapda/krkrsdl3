#include "krkr_gl.h"

#include <SDL3/SDL_log.h>
#include <SDL3/SDL_video.h>

#ifndef __SWITCH__
#include <dlfcn.h>
#endif

// 函数指针变量的定义（头文件里是 extern 声明）
#define KRKR_GL_DEF(ret, name, args) PFN_##name##_t g_##name = nullptr;
KRKR_GL_FUNCTION_LIST(KRKR_GL_DEF)
#undef KRKR_GL_DEF

namespace
{
void* (*g_eglGetProcAddress)(const char*) = nullptr;
void* (*g_glxGetProcAddress)(const unsigned char*) = nullptr;
int g_profile = krkrsdl3::KRKR_GL_DESKTOP;
bool g_loaded = false;
bool g_hasVao = false;

void EnsureLoaderHandles()
{
#if defined(__SWITCH__)
    return; // Horizon has no dlopen(); SDL_GL_GetProcAddress covers EGL/GLES.
#else
    if (!g_eglGetProcAddress)
    {
        void* h = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (h)
            g_eglGetProcAddress = (void* (*)(const char*))dlsym(h, "eglGetProcAddress");
    }
    if (!g_glxGetProcAddress)
    {
        void* h = dlopen("libGL.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h)
            h = dlopen("libGL.so", RTLD_LAZY | RTLD_LOCAL);
        if (h)
        {
            g_glxGetProcAddress =
                (void* (*)(const unsigned char*))dlsym(h, "glXGetProcAddressARB");
            if (!g_glxGetProcAddress)
                g_glxGetProcAddress =
                    (void* (*)(const unsigned char*))dlsym(h, "glXGetProcAddress");
        }
    }
#endif
}

void* ResolveGL(const char* name)
{
    // SDL_GL_GetProcAddress 会按当前 SDL 视频驱动（GLX / EGL）去取，优先用它
    void* p = (void*)SDL_GL_GetProcAddress(name);
    if (p)
        return p;
#if defined(__SWITCH__)
    return nullptr;
#else
    EnsureLoaderHandles();
    if (g_eglGetProcAddress)
    {
        p = g_eglGetProcAddress(name);
        if (p)
            return p;
    }
    if (g_glxGetProcAddress)
    {
        p = g_glxGetProcAddress((const unsigned char*)name);
        if (p)
            return p;
    }
    return dlsym(RTLD_DEFAULT, name);
#endif
}

#define KRKR_LOAD(name) \
    g_##name = (PFN_##name##_t)ResolveGL(#name); \
    if (!g_##name) missing++;

#define KRKR_REQUIRED(name) \
    if (!g_##name) { SDL_Log("[GL] missing required GL entry point: %s", #name); ok = false; }

} // namespace

namespace krkrsdl3
{
bool krkr_gl_load(int profile)
{
    g_profile = profile;
    g_loaded = false;
    g_hasVao = false;
    int missing = 0;

    KRKR_LOAD(glActiveTexture);
    KRKR_LOAD(glAttachShader);
    KRKR_LOAD(glBindAttribLocation);
    KRKR_LOAD(glBindBuffer);
    KRKR_LOAD(glBindFramebuffer);
    KRKR_LOAD(glBindRenderbuffer);
    KRKR_LOAD(glBindTexture);
    KRKR_LOAD(glBindVertexArray);
    KRKR_LOAD(glBlendEquation);
    KRKR_LOAD(glBlendEquationSeparate);
    KRKR_LOAD(glBlendFunc);
    KRKR_LOAD(glBlendFuncSeparate);
    KRKR_LOAD(glBufferData);
    KRKR_LOAD(glBufferSubData);
    KRKR_LOAD(glCheckFramebufferStatus);
    KRKR_LOAD(glClear);
    KRKR_LOAD(glClearColor);
    KRKR_LOAD(glClearDepth);
    KRKR_LOAD(glClearDepthf);
    KRKR_LOAD(glCompileShader);
    KRKR_LOAD(glCreateProgram);
    KRKR_LOAD(glCreateShader);
    KRKR_LOAD(glDeleteBuffers);
    KRKR_LOAD(glDeleteFramebuffers);
    KRKR_LOAD(glDeleteProgram);
    KRKR_LOAD(glDeleteRenderbuffers);
    KRKR_LOAD(glDeleteShader);
    KRKR_LOAD(glDeleteTextures);
    KRKR_LOAD(glDeleteVertexArrays);
    KRKR_LOAD(glDepthFunc);
    KRKR_LOAD(glDisable);
    KRKR_LOAD(glDrawElements);
    KRKR_LOAD(glEnable);
    KRKR_LOAD(glEnableVertexAttribArray);
    KRKR_LOAD(glFramebufferRenderbuffer);
    KRKR_LOAD(glFramebufferTexture2D);
    KRKR_LOAD(glGenBuffers);
    KRKR_LOAD(glGenFramebuffers);
    KRKR_LOAD(glGenRenderbuffers);
    KRKR_LOAD(glGenTextures);
    KRKR_LOAD(glGenVertexArrays);
    KRKR_LOAD(glGenerateMipmap);
    KRKR_LOAD(glGetFloatv);
    KRKR_LOAD(glGetIntegerv);
    KRKR_LOAD(glGetProgramInfoLog);
    KRKR_LOAD(glGetProgramiv);
    KRKR_LOAD(glGetShaderInfoLog);
    KRKR_LOAD(glGetShaderiv);
    KRKR_LOAD(glGetString);
    KRKR_LOAD(glGetStringi);
    KRKR_LOAD(glGetUniformLocation);
    KRKR_LOAD(glIsEnabled);
    KRKR_LOAD(glIsProgram);
    KRKR_LOAD(glLinkProgram);
    KRKR_LOAD(glPixelStorei);
    KRKR_LOAD(glReadPixels);
    KRKR_LOAD(glRenderbufferStorage);
    KRKR_LOAD(glScissor);
    KRKR_LOAD(glShaderSource);
    KRKR_LOAD(glTexImage2D);
    KRKR_LOAD(glTexParameteri);
    KRKR_LOAD(glTexSubImage2D);
    KRKR_LOAD(glUniform1f);
    KRKR_LOAD(glUniform1i);
    KRKR_LOAD(glUniform2f);
    KRKR_LOAD(glUniform4f);
    KRKR_LOAD(glUseProgram);
    KRKR_LOAD(glVertexAttribPointer);
    KRKR_LOAD(glViewport);

    // ES2：核心没有 VAO，优先用 OES_vertex_array_object 的同名 *OES 入口
    if (profile == KRKR_GL_ES2)
    {
        if (!g_glGenVertexArrays || !g_glBindVertexArray || !g_glDeleteVertexArrays)
        {
            g_glGenVertexArrays =
                (PFN_glGenVertexArrays_t)ResolveGL("glGenVertexArraysOES");
            g_glBindVertexArray =
                (PFN_glBindVertexArray_t)ResolveGL("glBindVertexArrayOES");
            g_glDeleteVertexArrays =
                (PFN_glDeleteVertexArrays_t)ResolveGL("glDeleteVertexArraysOES");
        }
    }
    g_hasVao = g_glGenVertexArrays && g_glBindVertexArray && g_glDeleteVertexArrays;

    bool ok = true;
    KRKR_REQUIRED(glGetString);
    KRKR_REQUIRED(glGetIntegerv);
    KRKR_REQUIRED(glEnable);
    KRKR_REQUIRED(glDisable);
    KRKR_REQUIRED(glClear);
    KRKR_REQUIRED(glClearColor);
    KRKR_REQUIRED(glViewport);
    KRKR_REQUIRED(glScissor);
    KRKR_REQUIRED(glGenTextures);
    KRKR_REQUIRED(glDeleteTextures);
    KRKR_REQUIRED(glBindTexture);
    KRKR_REQUIRED(glTexImage2D);
    KRKR_REQUIRED(glTexSubImage2D);
    KRKR_REQUIRED(glTexParameteri);
    KRKR_REQUIRED(glPixelStorei);
    KRKR_REQUIRED(glActiveTexture);
    KRKR_REQUIRED(glCreateShader);
    KRKR_REQUIRED(glShaderSource);
    KRKR_REQUIRED(glCompileShader);
    KRKR_REQUIRED(glGetShaderiv);
    KRKR_REQUIRED(glGetShaderInfoLog);
    KRKR_REQUIRED(glDeleteShader);
    KRKR_REQUIRED(glCreateProgram);
    KRKR_REQUIRED(glAttachShader);
    KRKR_REQUIRED(glBindAttribLocation);
    KRKR_REQUIRED(glLinkProgram);
    KRKR_REQUIRED(glGetProgramiv);
    KRKR_REQUIRED(glGetProgramInfoLog);
    KRKR_REQUIRED(glDeleteProgram);
    KRKR_REQUIRED(glUseProgram);
    KRKR_REQUIRED(glGetUniformLocation);
    KRKR_REQUIRED(glUniform1i);
    KRKR_REQUIRED(glUniform1f);
    KRKR_REQUIRED(glUniform2f);
    KRKR_REQUIRED(glUniform4f);
    KRKR_REQUIRED(glGenBuffers);
    KRKR_REQUIRED(glDeleteBuffers);
    KRKR_REQUIRED(glBindBuffer);
    KRKR_REQUIRED(glBufferData);
    KRKR_REQUIRED(glBufferSubData);
    KRKR_REQUIRED(glEnableVertexAttribArray);
    KRKR_REQUIRED(glVertexAttribPointer);
    KRKR_REQUIRED(glDrawElements);
    KRKR_REQUIRED(glGenFramebuffers);
    KRKR_REQUIRED(glDeleteFramebuffers);
    KRKR_REQUIRED(glBindFramebuffer);
    KRKR_REQUIRED(glFramebufferTexture2D);
    KRKR_REQUIRED(glFramebufferRenderbuffer);
    KRKR_REQUIRED(glCheckFramebufferStatus);
    KRKR_REQUIRED(glGenRenderbuffers);
    KRKR_REQUIRED(glDeleteRenderbuffers);
    KRKR_REQUIRED(glBindRenderbuffer);
    KRKR_REQUIRED(glRenderbufferStorage);
    KRKR_REQUIRED(glBlendFunc);
    KRKR_REQUIRED(glBlendFuncSeparate);
    KRKR_REQUIRED(glBlendEquationSeparate);
    KRKR_REQUIRED(glDepthFunc);
    KRKR_REQUIRED(glReadPixels);
    KRKR_REQUIRED(glIsProgram);
    if (!g_glClearDepth && !g_glClearDepthf)
    {
        SDL_Log("[GL] missing glClearDepth/glClearDepthf");
        ok = false;
    }
    if (!g_hasVao)
    {
        SDL_Log("[GL] no vertex array object support (core or OES)");
        ok = false;
    }
    if (!ok)
    {
        g_loaded = false;
        return false;
    }
    g_loaded = true;
    SDL_Log("[GL] loaded %s entry points (VAO=%s)",
            profile == KRKR_GL_DESKTOP ? "OpenGL(desktop)" :
            profile == KRKR_GL_ES3 ? "OpenGL ES 3" : "OpenGL ES 2",
            (profile == KRKR_GL_ES2 && !ResolveGL("glGenVertexArrays")) ? "OES" : "core");
    return true;
}

int krkr_gl_profile()
{
    return g_profile;
}

const char* krkr_gl_profile_name()
{
    switch (g_profile)
    {
        case KRKR_GL_ES3: return "gles3";
        case KRKR_GL_ES2: return "gles2";
        default: return "opengl";
    }
}
} // namespace krkrsdl3
