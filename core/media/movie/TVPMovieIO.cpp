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
}

tTVPMovieIO::~tTVPMovieIO()
{
    aborted_.store(true);
    std::lock_guard<std::mutex> lk(mtx_);
    delete source_;
    source_ = nullptr;
}

int tTVPMovieIO::Read(uint8_t* buffer, int size)
{
    if (size <= 0)
        return aborted_.load() ? -1 : 0;
    std::lock_guard<std::mutex> lk(mtx_);
    if (aborted_.load())
        return -1;
    if (!source_)
        return 0;
    const tjs_uint read = source_->Read(buffer, static_cast<tjs_uint>(size));
    return static_cast<int>(read);
}

int64_t tTVPMovieIO::Seek(int64_t offset, int whence)
{
    std::lock_guard<std::mutex> lk(mtx_);
    if (!source_)
        return 0;
    return source_->Seek(offset, static_cast<tjs_uint>(whence));
}

void tTVPMovieIO::Abort()
{
    aborted_.store(true);
}

} // namespace krkrsdl3
