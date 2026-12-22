#pragma once

#include "tjsCommHead.h"
#include "tjsNative.h"

#include <map>
#include <vector>
#include "emotefile.h"
#include "emoterunner.h"

#include "tjsNativeLayer.h"
#include "TVPCompositor.h" // krkrsdl3::iTVPRenderBackend

namespace emoteplayer
{
enum MaskMode
{
    MaskModeNone,
    MaskModeAlpha
};

enum PlayFlag
{
    PlayFlagNone,
    PlayFlagForce
};

// Both plugin facades share one overload contract; argument count selects the signature.
template <typename Query>
tjs_error dispatchEmoteHitTest(tTJSVariant* result, tjs_int count, tTJSVariant** args, Query query)
{
    if (count != 2 && count != 3)
        return TJS_E_BADPARAMCOUNT;
    const int offset = count == 3 ? 1 : 0;
    const std::string label = offset ? tTJSString(*args[0]).AsStdString() : std::string();
    if (result)
        *result = query(offset ? label.c_str() : nullptr,
                        (tjs_real)*args[offset], (tjs_real)*args[offset + 1]);
    return TJS_S_OK;
}

class Motion
{
public:
    static bool getD3DAvailable() { return true; }
    static bool getEnableD3D() { return _enableD3D; }
    static void setEnableD3D(bool enableD3D) { _enableD3D = enableD3D; }

private:
    inline static bool _enableD3D;
};

class EmotePlayer;
class ResourceManager
{
public:
    ResourceManager(iTJSDispatch2* kagWindow, tjs_int cacheSize);
    ~ResourceManager();

    void AddRef()
    {
        ++RefCount;
    }
    void Release()
    {
        if (RefCount > 0 && --RefCount == 0)
            delete this;
    }
    tTJSVariant load(tTJSString path);
    void unload(tTJSString path);
    void unloadAll();
    void clearCache();
    emotefile* GetPlayerByName(const tTJSString& name);

    static void setEmotePSBDecryptSeed(tjs_int decryptkey);
    static void setEmotePSBDecryptFunc(tTJSVariant funclosure);

    static iTJSDispatch2* _kagWindow; // 本身就是唯一的，所以直接static
    std::map<ttstr, emotefile*> cacheData;

private:
    tjs_int RefCount = 1;
    inline static tjs_int _decryptkey = 0;
    inline static tTJSVariantClosure _decryptClo = NULL;
};

#define property_marco(name, type, storage) \
    type get_##name() \
    { \
        return storage; \
    } \
    void set_##name(type v) \
    { \
        storage = v; \
    }
// SeparateLayerAdaptor
class SeparateLayerAdaptor : public tTJSDispatch
{
public:
    SeparateLayerAdaptor(iTJSDispatch2* targetLayer);
    ~SeparateLayerAdaptor();

    void assign(iTJSDispatch2* anotherAdaptor);
    void clear();

    tjs_int get_absolute();
    void set_absolute(tjs_int v);
    bool get_isPrimary();
    void set_isPrimary(bool v);
    tTJSVariant get_parent();
    void set_parent(tTJSVariant v);
    tTJSNI_Layer* GetLayer() { return _this; };

    // canvas（渲染目标句柄，由 core/render 的 2D 渲染器管理）
    void checkDrawArea(tjs_int width, tjs_int height);
    void* target = nullptr;
    void* maskTarget = nullptr;
    tjs_int _width = 0, _height = 0;

private:
    tTJSNI_Layer* _this = nullptr;
    tjs_int _type = 0;
};

// D3DAdaptor
class D3DAdaptor
{
public:
    D3DAdaptor(
        iTJSDispatch2* winRef, tjs_int width, tjs_int height, tjs_int orgX, tjs_int orgY);
    ~D3DAdaptor();
    void setClearColor(tjs_uint32 color);
    void captureCanvas(iTJSDispatch2* targetLayer);
    void unloadUnusedTextures();

    // 直接用于绘制的GPU目标
    tjs_int _width = 0, _height = 0;
    tjs_int _orgX = 0, _orgY = 0;
    uint32_t _clearColor = 0;
    void* _target = nullptr;
    void* _maskTarget = nullptr;
};

// EmotePlayer 和Player是一个玩意
class EmotePlayer
{
public:
    enum EmotePlayerFlag
    {
        TimelinePlayFlagParallel = 1,
        TimelinePlayFlagDifference = 2
    };

    EmotePlayer(ResourceManager* resourceManager) : _resourceManager(resourceManager){};
    ~EmotePlayer();

    void AddRef()
    {
        ++RefCount;
    }
    void Release()
    {
        if (RefCount > 0 && --RefCount == 0)
            delete this;
    }

    property_marco(playing, bool, _playing);
    property_marco(allplaying, bool, _allplaying);
    bool get_animating();
    void set_animating(bool value) { _playing = value; }
    property_marco(useD3D, bool, _useD3D);
    int32_t get_loopTime();
    void set_loopTime(int32_t v) { throw "reject to set loopTime"; };
    tTJSString get_motionKey() { return _motionKey; }
    void set_motionKey(tTJSString motionKey)
    {
        _motionKey = motionKey;
        emtEngine._mainfile = _resourceManager->GetPlayerByName(motionKey);
    }
    tTJSString get_motion() { return _motion; }
    void set_motion(tTJSString v)
    {
        _motion = v;
        play(_motion, 0);
    };
    property_marco(chara, tTJSString, _chara);
    void set_variableKeys() { throw "reject to set variableKeys"; };
    tTJSVariant get_variableKeys();
    property_marco(tickCount, tjs_real, clockPassed);
    property_marco(speed, tjs_real, speedRatio);
    tTJSVariant get_outline() { return tTJSVariant(); }
    void set_outline(tTJSVariant v){/* TODO */};
    property_marco(tags, tTJSVariant, _tags);

    tTJSVariant serialize();
    void unserialize(tTJSVariant data);
    void play(tTJSString name, int flag);
    void initPhysics(tTJSVariant metadata);
    void clear(iTJSDispatch2* layer, tjs_uint32 neutralColor);
    void progress(tjs_real mstime);
    void draw(iTJSDispatch2* layer);
    void assign(iTJSDispatch2* anotherAdaptor);

    void setCoord(tjs_real x, tjs_real y, tjs_real time = 0, tjs_real easing = 0);
    void setScale(tjs_real scale, tjs_real time = 0, tjs_real easing = 0);
    void setRotate(tjs_real rotate, tjs_real time = 0, tjs_real easing = 0);
    void setColor(tjs_uint32 color);
    void setVariable(tTJSString name, tjs_real value, tjs_real time = 0, tjs_real easing = 0);
    tjs_real getVariable(tTJSString name);
    void setOuterForce(tTJSString name, tjs_real ofx, tjs_real ofy, tjs_real time = 0, tjs_real easing = 0);
    tjs_real get_bustScale() { return emtEngine.physics.bustScale; }
    void set_bustScale(tjs_real value) { emtEngine.physics.bustScale = value; }
    tjs_real get_hairScale() { return emtEngine.physics.hairScale; }
    void set_hairScale(tjs_real value) { emtEngine.physics.hairScale = value; }
    tjs_real get_partsScale() { return emtEngine.physics.partsScale; }
    void set_partsScale(tjs_real value) { emtEngine.physics.partsScale = value; }
    void setDrawAffineTranslateMatrix(
        tjs_real a, tjs_real b, tjs_real c, tjs_real d, tjs_int tx, tjs_int ty);
    void setCameraOffset(tjs_int w, tjs_int h);

    void startWind(tjs_real start, tjs_real goal, tjs_real speed, tjs_real powMin, tjs_real powMax);
    void stopWind();
    // contains keeps the legacy affine input coordinates; hitTest uses target pixels.
    // hitTest([label,] x, y) always uses the drawn target's top-left pixel coordinates.
    static tjs_error cb_contains(tTJSVariant* result, tjs_int numparams, tTJSVariant** param,
                                 EmotePlayer* objthis);
    static tjs_error cb_hitTest(tTJSVariant* result, tjs_int numparams, tTJSVariant** param,
                                EmotePlayer* objthis);
    const EmoteHitFrame& getHitFrame() const { return _hitFrame; }

    void skip();
    void skipToSync();
    void pass();
    void stop();

    // GPU 直通绘制：把动画网格直接绘制到给定后端离屏目标（不经引擎 Layer、无 CPU 回读）。
    // 供 DrawDeviceD3D 的 D3DEmotePlayer 使用；renderer/target/maskTarget 来自渲染后端抽象。
    // The outer transform is shared by drawing and legacy local-coordinate queries.
    void drawToTarget(krkrsdl3::iTVPRenderBackend* renderer,
                      void* target,
                      void* maskTarget,
                      bool selfClear,
                      tjs_int width = 0,
                      tjs_int height = 0,
                      tjs_int originX = 0,
                      tjs_int originY = 0,
                      tjs_int viewW = 0,
                      tjs_int viewH = 0,
                      const glm::mat4& transform = glm::mat4(1.0f));
    void playTimeline(tTJSString name, tjs_int flags = 0);
    void stopTimeline(tTJSString name = "");
    bool getTimelinePlaying(tTJSString name = "");
    bool getLoopTimeline(tTJSString name);
    tjs_real getTimelineTotalFrameCount(tTJSString name);
    tTJSVariant getMainTimelineLabelList();
    tTJSVariant getDiffTimelineLabelList();
    void setTimelineBlendRatio(tTJSString name,
                               tjs_real ratio,
                               tjs_real time = 0,
                               tjs_real easing = 0,
                               bool stopWhenBlendDone = false);
    void fadeInTimeline(tTJSString name, tjs_real time = 0, tjs_real easing = 0);
    void fadeOutTimeline(tTJSString name, tjs_real time = 0, tjs_real easing = 0);
    tTJSVariant getPlayingTimelineInfoList();
    tTJSVariant getVariableFrameList(tTJSString name);
    tTJSVariant getCommandList();
    tTJSVariant getLayerGetter(tTJSString name);
    tTJSVariant getLayerMotion(tTJSString name);
    void setFlip(bool isFlip);
    void setSlant(tjs_real x, tjs_real y);
    void setZoom(tjs_real x, tjs_real y);
    
protected:
    bool isMotion = false;

private:
    tjs_int RefCount = 1;
    // runtime
    ResourceManager* _resourceManager;
    emoteengine emtEngine;
    tjs_real clockPassed = -1.0;
    tjs_real speedRatio = 1000.0 / 60.0;
    EmoteTween coordX, coordY, rotation, scale{1, 1}, scaleY{1, 1};
    EmoteTween forces[3][2];
    bool isSelfClear = false; // true:draw使用完全copy(以实现自主clear) false:通过clear函数间接完成
                              // 其分别对应了两种emote的运行模式
    // canvas（渲染目标句柄，由 core/render 的 2D 渲染器管理）
    void* _target = nullptr;
    void* _maskTarget = nullptr;
    bool withD3DAdaptor = false;
    bool withoutAdaptor = false;

    // 外部 GPU 内容源：把 target 纹理直接交给图层 GPU 合成器（免回读）；
    // CPU 合成回退时通过 gpuMaterialize 回调把 target 像素同步写回图层
    tTVPLayerGPUSource gpuSource;
    void* gpuTargetHandle = nullptr;
    krkrsdl3::iTVPRenderBackend* gpuTargetRenderer = nullptr;
    tjs_int gpuTargetW = 0;
    tjs_int gpuTargetH = 0;
    static void gpuMaterializeCb(void* opaque, tTJSNI_BaseLayer* layer);
    void materializeToLayer(tTJSNI_BaseLayer* layer);
    // transform
    void updateTransMat();
    void prepareFrame();
    void ResetDrawArea(tjs_int width, tjs_int height);
    tjs_int _width = 0, _height = 0;
    float currCoordx = 0, currCoordy = 0, currCoordz = 0; // 坐标
    float currCamX = 0, currCamY = 0;
    float currAngle = 0.0; // 变换参数 旋转angle 缩放zx/zy
    float currZx = 1.0, currZy = 1.0;
    emoteRender _renderMethod;
    emotelimit _limitArea;
    glm::mat4 _affineTrans = glm::mat4(1.0f);
    glm::mat4 _targetTrans = glm::mat4(1.0f);
    EmoteHitFrame _hitFrame;

    ttstr _motionKey;
    ttstr _motion;
    ttstr _chara;
    MaskMode _maskMode = MaskModeNone;
    bool _isStop = false;
    bool _playing = false;
    bool _allplaying = false;
    bool _useD3D = false;
    int _pipoVal = 0;
    tTJSVariant _tags;
};

class Player : public EmotePlayer
{
public:
    Player(ResourceManager* resourceManager) : EmotePlayer(resourceManager) { isMotion = true; }

    using EmotePlayer::assign;
    using EmotePlayer::draw;
    using EmotePlayer::fadeInTimeline;
    using EmotePlayer::fadeOutTimeline;
    using EmotePlayer::getDiffTimelineLabelList;
    using EmotePlayer::getLoopTimeline;
    using EmotePlayer::getMainTimelineLabelList;
    using EmotePlayer::getPlayingTimelineInfoList;
    using EmotePlayer::getTimelinePlaying;
    using EmotePlayer::getTimelineTotalFrameCount;
    using EmotePlayer::getVariable;
    using EmotePlayer::initPhysics;
    using EmotePlayer::pass;
    using EmotePlayer::play;
    using EmotePlayer::playTimeline;
    using EmotePlayer::progress;
    using EmotePlayer::serialize;
    using EmotePlayer::setCameraOffset;
    using EmotePlayer::setColor;
    using EmotePlayer::setCoord;
    static tjs_error cb_contains(tTJSVariant* result, tjs_int numparams, tTJSVariant** param,
                                 Player* objthis)
    {
        return EmotePlayer::cb_contains(result, numparams, param, objthis);
    }
    static tjs_error cb_hitTest(tTJSVariant* result, tjs_int numparams, tTJSVariant** param,
                                Player* objthis)
    {
        return EmotePlayer::cb_hitTest(result, numparams, param, objthis);
    }
    using EmotePlayer::setDrawAffineTranslateMatrix;
    using EmotePlayer::setOuterForce;
    using EmotePlayer::setRotate;
    using EmotePlayer::setScale;
    using EmotePlayer::setTimelineBlendRatio;
    using EmotePlayer::setVariable;
    using EmotePlayer::skip;
    using EmotePlayer::startWind;
    using EmotePlayer::stopTimeline;
    using EmotePlayer::stopWind;
    using EmotePlayer::unserialize;
    using EmotePlayer::getCommandList;
    using EmotePlayer::getLayerGetter;
    using EmotePlayer::getLayerMotion;
    using EmotePlayer::setFlip;
    using EmotePlayer::setSlant;
    using EmotePlayer::setZoom;
};
}; // namespace emoteplayer
