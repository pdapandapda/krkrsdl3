#include "tjsCommHead.h"

#include "TVPMovieIO.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace krkrsdl3
{

tTVPMovieIO::tTVPMovieIO(TJS::tTJSBinaryStream* stream, std::string name)
  : source_(stream),
    name_(std::move(name))
{
    length_ = source_ ? static_cast<int64_t>(source_->GetSize()) : 0;

    // 小影片整段缓存（上限 64MB）：避免逐块 I/O 与循环回卷时的读卡延迟。
    constexpr int64_t kMaxCacheBytes = 64ll * 1024 * 1024;
    if (source_ && length_ > 0 && length_ <= kMaxCacheBytes)
    {
        cache_.resize((size_t)length_);
        int64_t got = 0;
        bool ok = true;
        while (got < length_)
        {
            const tjs_uint chunk =
                source_->Read(cache_.data() + got, (tjs_uint)std::min<int64_t>(length_ - got, 1 << 20));
            if (chunk == 0)
            {
                ok = false;
                break;
            }
            got += (int64_t)chunk;
        }
        if (ok && got == length_)
        {
            cached_ = true;
            cachePos_ = 0;
        }
        else
        {
            cache_.clear();
            cache_.shrink_to_fit();
            source_->Seek(0, 0);
        }
    }
}

tTVPMovieIO::~tTVPMovieIO()
{
    delete source_;
    source_ = nullptr;
}

int tTVPMovieIO::Read(uint8_t* buffer, int size)
{
    if (aborted_ || source_ == nullptr || size <= 0)
        return aborted_ ? -1 : 0;

    if (cached_)
    {
        if (cachePos_ >= length_)
            return 0;
        int64_t remain = length_ - cachePos_;
        int64_t n = std::min<int64_t>(size, remain);
        std::memcpy(buffer, cache_.data() + cachePos_, (size_t)n);
        cachePos_ += n;
        return (int)n;
    }

    const tjs_uint read = source_->Read(buffer, static_cast<tjs_uint>(size));
    return static_cast<int>(read);
}

int64_t tTVPMovieIO::Seek(int64_t offset, int whence)
{
    if (source_ == nullptr)
        return 0;
    if (cached_)
    {
        int64_t base = 0;
        if (whence == 1)
            base = cachePos_;
        else if (whence == 2)
            base = length_;
        int64_t pos = base + offset;
        if (pos < 0)
            pos = 0;
        if (pos > length_)
            pos = length_;
        cachePos_ = pos;
        return cachePos_;
    }
    return source_->Seek(offset, static_cast<tjs_uint>(whence));
}

} // namespace krkrsdl3
