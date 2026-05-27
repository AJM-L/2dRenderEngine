#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

class VideoWriter
{
public:
    VideoWriter(const std::string& outputPath,
                int width,
                int height,
                int fps,
                std::string* pError);
    ~VideoWriter();

    VideoWriter(const VideoWriter&) = delete;
    VideoWriter& operator=(const VideoWriter&) = delete;

    bool isOpen() const;
    bool appendFrame(const uint8_t* pBGRA,
                     size_t bytesPerRow,
                     int frameIndex,
                     std::string* pError);
    bool finish(std::string* pError);

private:
    struct Impl;
    Impl* _pImpl;
};
