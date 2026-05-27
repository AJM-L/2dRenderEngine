#include "src/render-pipeline/video-writer.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstring>

struct VideoWriter::Impl
{
    AVAssetWriter* writer = nil;
    AVAssetWriterInput* input = nil;
    AVAssetWriterInputPixelBufferAdaptor* adaptor = nil;
    int width = 0;
    int height = 0;
    int fps = 0;
    bool finished = false;
    bool open = false;
};

static void setError(std::string* pError, NSString* message)
{
    if (pError)
        *pError = message ? [message UTF8String] : "";
}

static void setNSError(std::string* pError, NSError* error, NSString* fallback)
{
    if (error)
        setError(pError, [error localizedDescription]);
    else
        setError(pError, fallback);
}

VideoWriter::VideoWriter(const std::string& outputPath,
                         int width,
                         int height,
                         int fps,
                         std::string* pError)
: _pImpl(new Impl())
{
    @autoreleasepool
    {
        _pImpl->width = width;
        _pImpl->height = height;
        _pImpl->fps = fps;

        NSString* path = [NSString stringWithUTF8String:outputPath.c_str()];
        NSURL* url = [NSURL fileURLWithPath:path];

        NSError* removeError = nil;
        if ([[NSFileManager defaultManager] fileExistsAtPath:path])
            [[NSFileManager defaultManager] removeItemAtURL:url error:&removeError];
        if (removeError)
        {
            setNSError(pError, removeError, @"Failed to replace existing output file");
            return;
        }

        NSError* error = nil;
        _pImpl->writer = [[AVAssetWriter alloc] initWithURL:url
                                                   fileType:AVFileTypeQuickTimeMovie
                                                      error:&error];
        if (!_pImpl->writer)
        {
            setNSError(pError, error, @"Failed to create AVAssetWriter");
            return;
        }

        NSDictionary* compression = @{
            AVVideoAverageBitRateKey: @(std::max(width * height * fps / 2, 2000000))
        };
        NSDictionary* videoSettings = @{
            AVVideoCodecKey: AVVideoCodecTypeH264,
            AVVideoWidthKey: @(width),
            AVVideoHeightKey: @(height),
            AVVideoCompressionPropertiesKey: compression
        };

        _pImpl->input = [[AVAssetWriterInput alloc] initWithMediaType:AVMediaTypeVideo
                                                       outputSettings:videoSettings];
        _pImpl->input.expectsMediaDataInRealTime = NO;

        NSDictionary* sourceAttributes = @{
            (NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (NSString*)kCVPixelBufferWidthKey: @(width),
            (NSString*)kCVPixelBufferHeightKey: @(height),
            (NSString*)kCVPixelBufferMetalCompatibilityKey: @YES
        };

        _pImpl->adaptor = [[AVAssetWriterInputPixelBufferAdaptor alloc]
            initWithAssetWriterInput:_pImpl->input
          sourcePixelBufferAttributes:sourceAttributes];

        if (![_pImpl->writer canAddInput:_pImpl->input])
        {
            setError(pError, @"AVAssetWriter cannot add video input");
            return;
        }

        [_pImpl->writer addInput:_pImpl->input];

        if (![_pImpl->writer startWriting])
        {
            setNSError(pError, _pImpl->writer.error, @"Failed to start writing");
            return;
        }

        [_pImpl->writer startSessionAtSourceTime:kCMTimeZero];
        _pImpl->open = true;
    }
}

VideoWriter::~VideoWriter()
{
    if (_pImpl)
    {
        if (_pImpl->open && !_pImpl->finished)
        {
            [_pImpl->input markAsFinished];
            [_pImpl->writer cancelWriting];
        }

        [_pImpl->adaptor release];
        [_pImpl->input release];
        [_pImpl->writer release];
        delete _pImpl;
    }
}

bool VideoWriter::isOpen() const
{
    return _pImpl && _pImpl->open;
}

bool VideoWriter::appendFrame(const uint8_t* pBGRA,
                              size_t bytesPerRow,
                              int frameIndex,
                              std::string* pError)
{
    if (!isOpen())
    {
        setError(pError, @"Video writer is not open");
        return false;
    }

    @autoreleasepool
    {
        while (!_pImpl->input.readyForMoreMediaData)
            [NSThread sleepForTimeInterval:0.001];

        CVPixelBufferRef pixelBuffer = nullptr;
        CVReturn result = CVPixelBufferPoolCreatePixelBuffer(
            kCFAllocatorDefault,
            _pImpl->adaptor.pixelBufferPool,
            &pixelBuffer);
        if (result != kCVReturnSuccess || !pixelBuffer)
        {
            setError(pError, @"Failed to allocate CVPixelBuffer");
            return false;
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, 0);
        uint8_t* pDst = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pixelBuffer));
        size_t dstBytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer);
        size_t copyBytesPerRow = std::min(bytesPerRow, dstBytesPerRow);

        for (int y = 0; y < _pImpl->height; ++y)
        {
            std::memcpy(pDst + y * dstBytesPerRow,
                        pBGRA + y * bytesPerRow,
                        copyBytesPerRow);
        }

        CVPixelBufferUnlockBaseAddress(pixelBuffer, 0);

        CMTime presentationTime = CMTimeMake(frameIndex, _pImpl->fps);
        BOOL appended = [_pImpl->adaptor appendPixelBuffer:pixelBuffer
                                      withPresentationTime:presentationTime];
        CVPixelBufferRelease(pixelBuffer);

        if (!appended)
        {
            setNSError(pError, _pImpl->writer.error, @"Failed to append pixel buffer");
            return false;
        }
    }

    return true;
}

bool VideoWriter::finish(std::string* pError)
{
    if (!_pImpl || !_pImpl->open)
    {
        setError(pError, @"Video writer is not open");
        return false;
    }

    if (_pImpl->finished)
        return true;

    [_pImpl->input markAsFinished];

    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
    [_pImpl->writer finishWritingWithCompletionHandler:^{
        dispatch_semaphore_signal(semaphore);
    }];
    dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
    dispatch_release(semaphore);

    _pImpl->finished = true;
    _pImpl->open = false;

    if (_pImpl->writer.status != AVAssetWriterStatusCompleted)
    {
        setNSError(pError, _pImpl->writer.error, @"Failed to complete video");
        return false;
    }

    return true;
}
