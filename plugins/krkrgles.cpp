// 最小 krkrgles.dll 兼容模块：游戏脚本的 GLESAdaptor 渲染路径依赖它。
// KAGWindow.glesAdaptor 通过 Plugins.link("krkrgles.dll") 查找全局 GLESAdaptor，
// 再调用 setScreenSize / capture(callback) / copyLayer / makeCurrent / endScene。
// 这里仅保留 Live2D 显示所需的适配器协议，实际 GL 渲染由 krkrlive2d/bridge 完成。
#include <vector>
#include <string>
#include "tjs.h"
#include "ncbind/ncbind.hpp"
#include "TVPStorage.h"
#include "TVPScript.h"

#define NCB_MODULE_NAME TJS_N("krkrgles.dll")

namespace {

inline tjs_int ToIntL2D(const tTJSVariant &v, tjs_int fallback) {
    switch (v.Type()) {
    case tvtInteger: return static_cast<tjs_int>(v.AsInteger());
    case tvtReal: return static_cast<tjs_int>(v.AsReal());
    default: return fallback;
    }
}

iTJSDispatch2 *FindLayerArg(tjs_int n, tTJSVariant **p) {
    if (!p) return nullptr;
    for (tjs_int i = 0; i < n && i < 4; ++i) {
        if (p[i] && p[i]->Type() == tvtObject) {
            iTJSDispatch2 *obj = p[i]->AsObjectNoAddRef();
            if (!obj) continue;
            tTJSVariant test;
            if (TJS_SUCCEEDED(obj->PropGet(0, TJS_N("imageWidth"), nullptr, &test, obj)))
                return obj;
        }
    }
    return nullptr;
}

} // namespace

class GLESAdaptor {
public:
    GLESAdaptor() = default;

    static tjs_error setScreenSizeCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, GLESAdaptor *s) {
        if (s && p) {
            if (n > 0 && p[0]) s->screenWidth_ = ToIntL2D(*p[0], s->screenWidth_);
            if (n > 1 && p[1]) s->screenHeight_ = ToIntL2D(*p[1], s->screenHeight_);
        }
        if (r) *r = true;
        return TJS_S_OK;
    }

    static tjs_error getScreenWidthCb(tTJSVariant *r, tjs_int, tTJSVariant **, GLESAdaptor *s) {
        if (r) *r = s ? s->screenWidth_ : 1920;
        return TJS_S_OK;
    }
    static tjs_error getScreenHeightCb(tTJSVariant *r, tjs_int, tTJSVariant **, GLESAdaptor *s) {
        if (r) *r = s ? s->screenHeight_ : 1080;
        return TJS_S_OK;
    }
    static tjs_error setScreenWidthCb(tTJSVariant *, tjs_int n, tTJSVariant **p, GLESAdaptor *s) {
        if (s && n > 0 && p && p[0]) s->screenWidth_ = ToIntL2D(*p[0], s->screenWidth_);
        return TJS_S_OK;
    }
    static tjs_error setScreenHeightCb(tTJSVariant *, tjs_int n, tTJSVariant **p, GLESAdaptor *s) {
        if (s && n > 0 && p && p[0]) s->screenHeight_ = ToIntL2D(*p[0], s->screenHeight_);
        return TJS_S_OK;
    }

    static tjs_error returnTrueCb(tTJSVariant *r, tjs_int, tTJSVariant **, GLESAdaptor *) {
        if (r) *r = true;
        return TJS_S_OK;
    }

    static tjs_error captureCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, GLESAdaptor *s) {
        // 游戏调用 window.glesCapture(callback, layer) -> adaptor.capture(motionWorkLayer, callback, layer, 0)
        // 参数: p[0] 目标 Layer，p[1] 回调闭包，p[2]/p[3] 透传参数。
        if (n > 1 && p && p[1] && p[1]->Type() == tvtObject) {
            tTJSVariantClosure cb = p[1]->AsObjectClosureNoAddRef();
            if (cb.Object) {
                tTJSVariant target;
                if (n > 0 && p[0]) target = *p[0];
                tjs_int w = (s && s->screenWidth_ > 0) ? s->screenWidth_ : 1920;
                tjs_int h = (s && s->screenHeight_ > 0) ? s->screenHeight_ : 1080;
                tTJSVariant wv(w), hv(h), uv, fv;
                if (n > 2 && p[2]) uv = *p[2];
                if (n > 3 && p[3]) fv = *p[3];
                tTJSVariant *args[] = { &target, &wv, &hv, &uv, &fv };
                cb.FuncCall(0, nullptr, nullptr, nullptr, 5, args, nullptr);
            }
        }
        if (r) {
            if (n > 0 && p && p[0]) *r = *p[0];
            else *r = true;
        }
        return TJS_S_OK;
    }

    static tjs_error copyLayerCb(tTJSVariant *r, tjs_int n, tTJSVariant **p, GLESAdaptor *) {
        // 目标 Layer 已由设备 beginScene/renderCb 路径直接写入；此处仅确认参数中为 Layer。
        (void)FindLayerArg(n, p);
        if (r) *r = true;
        return TJS_S_OK;
    }

    static tjs_error glesEntryCb(tTJSVariant *r, tjs_int, tTJSVariant **, GLESAdaptor *) {
        if (r) *r = true;
        return TJS_S_OK;
    }

private:
    tjs_int screenWidth_ = 1920;
    tjs_int screenHeight_ = 1080;
};

NCB_REGISTER_CLASS(GLESAdaptor) {
    Constructor();
    NCB_PROPERTY_RAW_CALLBACK(screenWidth, &GLESAdaptor::getScreenWidthCb, &GLESAdaptor::setScreenWidthCb, 0);
    NCB_PROPERTY_RAW_CALLBACK(screenHeight, &GLESAdaptor::getScreenHeightCb, &GLESAdaptor::setScreenHeightCb, 0);
    NCB_METHOD_RAW_CALLBACK(setScreenSize, &GLESAdaptor::setScreenSizeCb, 0);
    NCB_METHOD_RAW_CALLBACK(makeCurrent, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(beginScene, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(endScene, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(finalize, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(capture, &GLESAdaptor::captureCb, 0);
    NCB_METHOD_RAW_CALLBACK(glesCapture, &GLESAdaptor::captureCb, 0);
    NCB_METHOD_RAW_CALLBACK(captureScreen, &GLESAdaptor::captureCb, 0);
    NCB_METHOD_RAW_CALLBACK(glesCaptureScreen, &GLESAdaptor::captureCb, 0);
    NCB_METHOD_RAW_CALLBACK(copyLayer, &GLESAdaptor::copyLayerCb, 0);
    NCB_METHOD_RAW_CALLBACK(glesCopyLayer, &GLESAdaptor::copyLayerCb, 0);
    NCB_METHOD_RAW_CALLBACK(drawLayer, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(glesDrawLayer, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(drawAffine, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(drawAffineGLES, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(render, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(setMatrix, &GLESAdaptor::returnTrueCb, 0);
    NCB_METHOD_RAW_CALLBACK(glesEntry, &GLESAdaptor::glesEntryCb, 0);
    NCB_METHOD_RAW_CALLBACK(glesRemove, &GLESAdaptor::returnTrueCb, 0);
}

extern "C" void TVPRegisterKrkrGLESPluginAnchor() {}
