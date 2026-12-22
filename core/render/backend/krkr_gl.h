#pragma once

//---------------------------------------------------------------------------
// 最小 GL / GLES 运行时分发层（替代 glad，供 OpenGL / GLES3 / GLES2 后端共用）
//
// 背景：合并仓库要求在同一个二进制里同时支持桌面 OpenGL、OpenGL ES 3、OpenGL ES 2
// 三种上下文（由 -render=opengl|gles3|gles2 选择，运行期确定）。upstream 原实现是
// 编译期二选一（桌面 glad/glad.h 或移动端 <GLES3/gl3.h>），无法运行时切换。
//
// 这里包含 <GLES3/gl3.h> 只取 GL 类型与常量（ES3 是 ES2 超集，同时覆盖桌面名），
// 所有 GL 函数都改为函数指针，上下文创建后调用 krkr_gl_load(profile) 用
// SDL_GL_GetProcAddress / eglGetProcAddress / glXGetProcAddress / dlsym 解析。
//---------------------------------------------------------------------------

#include <GLES3/gl3.h>

// GLES 头没有 GLdouble（仅桌面 GL 的 glClearDepth 用），这里补上
#ifndef GL_DOUBLE
#define GL_DOUBLE 0x140A
typedef double GLdouble;
#endif

// 函数签名表（ret, name, args）。新增 GL 调用时往这里加一行并加一条 #define 重定向。
#define KRKR_GL_FUNCTION_LIST(X) \
    X(void, glActiveTexture, (GLenum)) \
    X(void, glAttachShader, (GLuint, GLuint)) \
    X(void, glBindAttribLocation, (GLuint, GLuint, const GLchar*)) \
    X(void, glBindBuffer, (GLenum, GLuint)) \
    X(void, glBindFramebuffer, (GLenum, GLuint)) \
    X(void, glBindRenderbuffer, (GLenum, GLuint)) \
    X(void, glBindTexture, (GLenum, GLuint)) \
    X(void, glBindVertexArray, (GLuint)) \
    X(void, glBlendEquation, (GLenum)) \
    X(void, glBlendEquationSeparate, (GLenum, GLenum)) \
    X(void, glBlendFunc, (GLenum, GLenum)) \
    X(void, glBlendFuncSeparate, (GLenum, GLenum, GLenum, GLenum)) \
    X(void, glBufferData, (GLenum, GLsizeiptr, const void*, GLenum)) \
    X(void, glBufferSubData, (GLenum, GLintptr, GLsizeiptr, const void*)) \
    X(GLenum, glCheckFramebufferStatus, (GLenum)) \
    X(void, glClear, (GLbitfield)) \
    X(void, glClearColor, (GLfloat, GLfloat, GLfloat, GLfloat)) \
    X(void, glClearDepth, (GLdouble)) \
    X(void, glClearDepthf, (GLfloat)) \
    X(void, glCompileShader, (GLuint)) \
    X(GLuint, glCreateProgram, (void)) \
    X(GLuint, glCreateShader, (GLenum)) \
    X(void, glDeleteBuffers, (GLsizei, const GLuint*)) \
    X(void, glDeleteFramebuffers, (GLsizei, const GLuint*)) \
    X(void, glDeleteProgram, (GLuint)) \
    X(void, glDeleteRenderbuffers, (GLsizei, const GLuint*)) \
    X(void, glDeleteShader, (GLuint)) \
    X(void, glDeleteTextures, (GLsizei, const GLuint*)) \
    X(void, glDeleteVertexArrays, (GLsizei, const GLuint*)) \
    X(void, glDepthFunc, (GLenum)) \
    X(void, glDisable, (GLenum)) \
    X(void, glDrawElements, (GLenum, GLsizei, GLenum, const void*)) \
    X(void, glEnable, (GLenum)) \
    X(void, glEnableVertexAttribArray, (GLuint)) \
    X(void, glFramebufferRenderbuffer, (GLenum, GLenum, GLenum, GLuint)) \
    X(void, glFramebufferTexture2D, (GLenum, GLenum, GLenum, GLuint, GLint)) \
    X(void, glGenBuffers, (GLsizei, GLuint*)) \
    X(void, glGenFramebuffers, (GLsizei, GLuint*)) \
    X(void, glGenRenderbuffers, (GLsizei, GLuint*)) \
    X(void, glGenTextures, (GLsizei, GLuint*)) \
    X(void, glGenVertexArrays, (GLsizei, GLuint*)) \
    X(void, glGenerateMipmap, (GLenum)) \
    X(void, glGetFloatv, (GLenum, GLfloat*)) \
    X(void, glGetIntegerv, (GLenum, GLint*)) \
    X(void, glGetProgramInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
    X(void, glGetProgramiv, (GLuint, GLenum, GLint*)) \
    X(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*)) \
    X(void, glGetShaderiv, (GLuint, GLenum, GLint*)) \
    X(const GLubyte*, glGetString, (GLenum)) \
    X(const GLubyte*, glGetStringi, (GLenum, GLuint)) \
    X(GLint, glGetUniformLocation, (GLuint, const GLchar*)) \
    X(GLboolean, glIsEnabled, (GLenum)) \
    X(GLboolean, glIsProgram, (GLuint)) \
    X(void, glLinkProgram, (GLuint)) \
    X(void, glPixelStorei, (GLenum, GLint)) \
    X(void, glReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*)) \
    X(void, glRenderbufferStorage, (GLenum, GLenum, GLsizei, GLsizei)) \
    X(void, glScissor, (GLint, GLint, GLsizei, GLsizei)) \
    X(void, glShaderSource, (GLuint, GLsizei, const GLchar* const*, const GLint*)) \
    X(void, glTexImage2D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*)) \
    X(void, glTexParameteri, (GLenum, GLenum, GLint)) \
    X(void, glTexSubImage2D, (GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void*)) \
    X(void, glUniform1f, (GLint, GLfloat)) \
    X(void, glUniform1i, (GLint, GLint)) \
    X(void, glUniform2f, (GLint, GLfloat, GLfloat)) \
    X(void, glUniform4f, (GLint, GLfloat, GLfloat, GLfloat, GLfloat)) \
    X(void, glUseProgram, (GLuint)) \
    X(void, glVertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void*)) \
    X(void, glViewport, (GLint, GLint, GLsizei, GLsizei))

#define KRKR_GL_DECL(ret, name, args) \
    typedef ret (*PFN_##name##_t) args; \
    extern PFN_##name##_t g_##name;
KRKR_GL_FUNCTION_LIST(KRKR_GL_DECL)
#undef KRKR_GL_DECL

// 把源码里的 glXxx(...) 重定向到加载好的函数指针
#define glActiveTexture g_glActiveTexture
#define glAttachShader g_glAttachShader
#define glBindAttribLocation g_glBindAttribLocation
#define glBindBuffer g_glBindBuffer
#define glBindFramebuffer g_glBindFramebuffer
#define glBindRenderbuffer g_glBindRenderbuffer
#define glBindTexture g_glBindTexture
#define glBindVertexArray g_glBindVertexArray
#define glBlendEquation g_glBlendEquation
#define glBlendEquationSeparate g_glBlendEquationSeparate
#define glBlendFunc g_glBlendFunc
#define glBlendFuncSeparate g_glBlendFuncSeparate
#define glBufferData g_glBufferData
#define glBufferSubData g_glBufferSubData
#define glCheckFramebufferStatus g_glCheckFramebufferStatus
#define glClear g_glClear
#define glClearColor g_glClearColor
#define glClearDepth g_glClearDepth
#define glClearDepthf g_glClearDepthf
#define glCompileShader g_glCompileShader
#define glCreateProgram g_glCreateProgram
#define glCreateShader g_glCreateShader
#define glDeleteBuffers g_glDeleteBuffers
#define glDeleteFramebuffers g_glDeleteFramebuffers
#define glDeleteProgram g_glDeleteProgram
#define glDeleteRenderbuffers g_glDeleteRenderbuffers
#define glDeleteShader g_glDeleteShader
#define glDeleteTextures g_glDeleteTextures
#define glDeleteVertexArrays g_glDeleteVertexArrays
#define glDepthFunc g_glDepthFunc
#define glDisable g_glDisable
#define glDrawElements g_glDrawElements
#define glEnable g_glEnable
#define glEnableVertexAttribArray g_glEnableVertexAttribArray
#define glFramebufferRenderbuffer g_glFramebufferRenderbuffer
#define glFramebufferTexture2D g_glFramebufferTexture2D
#define glGenBuffers g_glGenBuffers
#define glGenFramebuffers g_glGenFramebuffers
#define glGenRenderbuffers g_glGenRenderbuffers
#define glGenTextures g_glGenTextures
#define glGenVertexArrays g_glGenVertexArrays
#define glGenerateMipmap g_glGenerateMipmap
#define glGetFloatv g_glGetFloatv
#define glGetIntegerv g_glGetIntegerv
#define glGetProgramInfoLog g_glGetProgramInfoLog
#define glGetProgramiv g_glGetProgramiv
#define glGetShaderInfoLog g_glGetShaderInfoLog
#define glGetShaderiv g_glGetShaderiv
#define glGetString g_glGetString
#define glGetStringi g_glGetStringi
#define glGetUniformLocation g_glGetUniformLocation
#define glIsEnabled g_glIsEnabled
#define glIsProgram g_glIsProgram
#define glLinkProgram g_glLinkProgram
#define glPixelStorei g_glPixelStorei
#define glReadPixels g_glReadPixels
#define glRenderbufferStorage g_glRenderbufferStorage
#define glScissor g_glScissor
#define glShaderSource g_glShaderSource
#define glTexImage2D g_glTexImage2D
#define glTexParameteri g_glTexParameteri
#define glTexSubImage2D g_glTexSubImage2D
#define glUniform1f g_glUniform1f
#define glUniform1i g_glUniform1i
#define glUniform2f g_glUniform2f
#define glUniform4f g_glUniform4f
#define glUseProgram g_glUseProgram
#define glVertexAttribPointer g_glVertexAttribPointer
#define glViewport g_glViewport

namespace krkrsdl3
{
enum KrkrGLProfile
{
    KRKR_GL_DESKTOP = 0, // 桌面 OpenGL Core（GLSL 330 core / 140）
    KRKR_GL_ES3 = 1,     // OpenGL ES 3.0
    KRKR_GL_ES2 = 2,     // OpenGL ES 2.0（VAO 走 OES_vertex_array_object）
};

// 当前线程已绑定目标上下文后调用：解析全部 GL 入口。
// 失败（关键函数缺失，例如 ES2 既无 VAO 也无 OES VAO）返回 false。
bool krkr_gl_load(int profile);
int krkr_gl_profile();
const char* krkr_gl_profile_name();
} // namespace krkrsdl3
