// deko3d UI path, package 6 (docs/DEKO3D_PROGRESSO.md): what the window gets
// on top of the PICA scanout.
// - TopScreen UI (sm3dl_legacy_ui_adapters.cpp): RGBA8 textures with their
//   sampler, and triangle lists in the layout of its two Fast3D programs
//   (solid = shade, textured = TEXEL0 * shade), drawn with embedded DKSH
//   (tools/sm3dl/deko3d_ui).
// - ImGui (Fast3dGui, the config/fps_counter text): the same textured
//   program over the font atlas.
// GL rects and clip space are converted in gfx_deko3d_ui_plan.h.
#include "fast/backends/gfx_deko3d.h"

#if defined(__SWITCH__)

#include "gfx_deko3d_api.h"
#include "gfx_deko3d_ui_dksh.h"
#include "sm3dl/renderer/azahar_texture_pack.h"

#include <imgui.h>
#include <switch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Fast {

using namespace Deko3d;

namespace {

constexpr uint64_t kUiSolidVertexKey = 0xDE0C3D5C0B000001ULL;
constexpr uint64_t kUiSolidFragmentKey = 0xDE0C3D5C0B000002ULL;
constexpr uint64_t kUiTexturedVertexKey = 0xDE0C3D5C0B000003ULL;
constexpr uint64_t kUiTexturedFragmentKey = 0xDE0C3D5C0B000004ULL;
constexpr uint32_t kUiParamsBytes = 20U * sizeof(float); // mat4 + vec4

// The backend ImGui draws on (one window, one backend).
GfxRenderingAPIDeko3d* sImGuiBackend = nullptr;

// Thread-safe custom ImGui RGBA8 texture staging (keys live in 0x40000001..).
struct CustomImGuiTexEntry {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    std::vector<uint8_t> PendingRgba8;
    bool Dirty = false;
    bool Deleted = false;
};

struct CustomImGuiTexStore {
    std::mutex Mutex;
    std::atomic<uint64_t> DirtyGeneration{1U};
    uint32_t NextKey = 0x40000001U;
    std::unordered_map<uint32_t, CustomImGuiTexEntry> Entries;
    CustomUiTextureReadyTracker Ready;
};

CustomImGuiTexStore& CustomImGuiTextures() noexcept {
    static CustomImGuiTexStore* s = new CustomImGuiTexStore();
    return *s;
}

void MarkCustomImGuiTextureReadyIfLive(CustomImGuiTexStore& store, uint32_t key) {
    if (key == 0U) {
        return;
    }
    std::lock_guard<std::mutex> lock(store.Mutex);
    const auto it = store.Entries.find(key);
    if (it != store.Entries.end() && !it->second.Deleted) {
        store.Ready.MarkReady(key);
    }
}

// Off-Core-2 alpha-weighted mipgen worker for multi-MiB async custom ImGui
// textures. Runs at Horizon service priority (0x3B) on cores 1|2 (ideal 1),
// strictly below Game/Render/GX/PrePrep/Plan, so Mip1..Mip2 generation overlaps
// Core-2 Mip0 strip copies with zero render-thread stall.
class CustomUiMipGenService {
  public:
    uint64_t Submit(std::shared_ptr<const std::vector<uint8_t>> mip0,
                    const UiCustomMipLevelLayout& layout) {
        if (mip0 == nullptr || layout.MipLevels <= 1U || mip0->size() < layout.Bytes[0]) {
            return 0U;
        }
        std::lock_guard<std::mutex> lock(mMutex);
        if (!EnsureStartedLocked()) {
            return 0U;
        }
        const uint64_t token = mNextToken++;
        if (mNextToken == 0U) {
            mNextToken = 1U;
        }
        mQueue.push_back({token, std::move(mip0), layout});
        std::stable_sort(mQueue.begin(), mQueue.end(),
                         [](const Job& a, const Job& b) noexcept {
                             return a.Layout.TotalStagingBytes < b.Layout.TotalStagingBytes;
                         });
        mCv.notify_one();
        return token;
    }

    void Cancel(uint64_t token) {
        if (token == 0U) {
            return;
        }
        std::lock_guard<std::mutex> lock(mMutex);
        for (auto it = mQueue.begin(); it != mQueue.end(); ++it) {
            if (it->Token == token) {
                mQueue.erase(it);
                return;
            }
        }
        if (mCompleted.erase(token) != 0U) {
            if (mCompleted.empty()) {
                mHasCompleted.store(false, std::memory_order_release);
            }
            return;
        }
        if (mActiveToken == token) {
            mCancelled.insert(token);
        }
    }

    bool TryTakeResult(uint64_t token, std::array<std::vector<uint8_t>, 2>& outMips) {
        if (token == 0U || !mHasCompleted.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mMutex);
        const auto it = mCompleted.find(token);
        if (it == mCompleted.end()) {
            return false;
        }
        outMips = std::move(it->second);
        mCompleted.erase(it);
        if (mCompleted.empty()) {
            mHasCompleted.store(false, std::memory_order_release);
        }
        return true;
    }

    void Stop() {
        std::thread toJoin;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mStop = true;
            mQueue.clear();
            mCompleted.clear();
            mCancelled.clear();
            mHasCompleted.store(false, std::memory_order_release);
            if (mThread.joinable()) {
                toJoin = std::move(mThread);
            }
        }
        mCv.notify_all();
        if (toJoin.joinable()) {
            toJoin.join();
        }
        std::lock_guard<std::mutex> lock(mMutex);
        mActiveToken = 0U;
        mStop = false;
        mStartFailed = false;
    }

  private:
    struct Job {
        uint64_t Token = 0U;
        std::shared_ptr<const std::vector<uint8_t>> Mip0;
        UiCustomMipLevelLayout Layout{};
    };

    bool EnsureStartedLocked() {
        if (mThread.joinable()) {
            return true;
        }
        if (mStartFailed) {
            return false;
        }
        mStop = false;
        try {
            mThread = std::thread([this]() { WorkerLoop(); });
            return true;
        } catch (...) {
            mStartFailed = true;
            return false;
        }
    }

    void WorkerLoop() {
        (void)svcSetThreadCoreMask(threadGetCurHandle(), 1, 0x6U);
        (void)svcSetThreadPriority(threadGetCurHandle(), 0x3B);
        for (;;) {
            Job job{};
            {
                std::unique_lock<std::mutex> lock(mMutex);
                mCv.wait(lock, [this]() { return mStop || !mQueue.empty(); });
                if (mStop) {
                    mActiveToken = 0U;
                    return;
                }
                job = std::move(mQueue.front());
                mQueue.pop_front();
                if (mCancelled.erase(job.Token) != 0U) {
                    continue;
                }
                mActiveToken = job.Token;
            }
            std::array<std::vector<uint8_t>, 2> mips{};
            for (uint8_t lvl = 1U; lvl < job.Layout.MipLevels; ++lvl) {
                mips[lvl - 1U].resize(job.Layout.Bytes[lvl]);
                const uint8_t* src = (lvl == 1U) ? job.Mip0->data() : mips[lvl - 2U].data();
                ::Sm3dl::Renderer::DownscaleRgba8HalfAlphaWeighted(
                    src, job.Layout.Width[lvl - 1U], job.Layout.Height[lvl - 1U], mips[lvl - 1U].data());
            }
            job.Mip0.reset();
            {
                std::lock_guard<std::mutex> lock(mMutex);
                mActiveToken = 0U;
                if (!mStop && mCancelled.erase(job.Token) == 0U) {
                    mCompleted.emplace(job.Token, std::move(mips));
                    mHasCompleted.store(true, std::memory_order_release);
                }
            }
        }
    }

    std::mutex mMutex;
    std::condition_variable mCv;
    std::deque<Job> mQueue;
    std::unordered_map<uint64_t, std::array<std::vector<uint8_t>, 2>> mCompleted;
    std::unordered_set<uint64_t> mCancelled;
    std::atomic<bool> mHasCompleted{false};
    uint64_t mNextToken = 1U;
    uint64_t mActiveToken = 0U;
    bool mStop = false;
    bool mStartFailed = false;
    std::thread mThread;
};

CustomUiMipGenService& CustomUiMipGen() noexcept {
    static CustomUiMipGenService* s = new CustomUiMipGenService();
    return *s;
}

} // namespace

uint32_t Deko3dRegisterImGuiRgba8Texture(uint32_t existingKey,
                                         const uint8_t* rgba8,
                                         uint32_t width,
                                         uint32_t height) {
    if (rgba8 == nullptr || width == 0U || height == 0U || width > 2048U || height > 2048U) {
        return 0U;
    }
    auto& store = CustomImGuiTextures();
    std::lock_guard<std::mutex> lock(store.Mutex);
    uint32_t key = existingKey;
    if (key == 0U || store.Entries.find(key) == store.Entries.end()) {
        key = store.NextKey++;
        if (key == 0U) key = store.NextKey++;
    }
    auto& entry = store.Entries[key];
    entry.Width = width;
    entry.Height = height;
    const size_t bytes = static_cast<size_t>(width) * height * 4U;
    entry.PendingRgba8.assign(rgba8, rgba8 + bytes);
    entry.Dirty = true;
    entry.Deleted = false;
    store.DirtyGeneration.fetch_add(1U, std::memory_order_release);
    return key;
}

uint32_t Deko3dRegisterImGuiRgba8TextureMove(uint32_t existingKey,
                                             std::vector<uint8_t>&& rgba8,
                                             uint32_t width,
                                             uint32_t height) {
    const size_t bytes = static_cast<size_t>(width) * height * 4U;
    if (width == 0U || height == 0U || width > 2048U || height > 2048U || rgba8.size() < bytes) {
        return 0U;
    }
    auto& store = CustomImGuiTextures();
    std::lock_guard<std::mutex> lock(store.Mutex);
    uint32_t key = existingKey;
    if (key == 0U || store.Entries.find(key) == store.Entries.end()) {
        key = store.NextKey++;
        if (key == 0U) key = store.NextKey++;
    }
    auto& entry = store.Entries[key];
    entry.Width = width;
    entry.Height = height;
    entry.PendingRgba8 = std::move(rgba8);
    entry.Dirty = true;
    entry.Deleted = false;
    store.DirtyGeneration.fetch_add(1U, std::memory_order_release);
    return key;
}

void Deko3dUnregisterImGuiTexture(uint32_t key) {
    if (key == 0U) return;
    auto& store = CustomImGuiTextures();
    std::lock_guard<std::mutex> lock(store.Mutex);
    store.Ready.MarkNotReady(key);
    if (const auto it = store.Entries.find(key); it != store.Entries.end()) {
        it->second.PendingRgba8.clear();
        it->second.Dirty = false;
        it->second.Deleted = true;
        store.DirtyGeneration.fetch_add(1U, std::memory_order_release);
    }
}

bool Deko3dIsImGuiTextureReady(uint32_t key) noexcept {
    return key != 0U && CustomImGuiTextures().Ready.IsReady(key);
}

void Deko3dRenderImGuiDrawData(const ImDrawData* data) {
    if (sImGuiBackend != nullptr) {
        sImGuiBackend->RenderImGui(data);
    }
}

void GfxRenderingAPIDeko3d::AbandonPendingCustomUiUpload(PendingCustomUiUpload& entry,
                                                          bool retireForGpu) noexcept {
    if (entry.MipGenToken != 0U) {
        CustomUiMipGen().Cancel(entry.MipGenToken);
        entry.MipGenToken = 0U;
        entry.MipGenQueued = false;
    }
    if (entry.BlockToken != 0U) {
        mDevice.AbandonBlockAsync(entry.BlockToken);
        entry.BlockToken = 0U;
    }
    if (entry.Allocation.Valid()) {
        if (retireForGpu && entry.Plan.StripsSubmitted != 0U) {
            RetireUi(entry.Allocation, entry.ImageSlot);
        } else {
            mResources.FreeImageBlock(entry.Allocation);
            mResources.FreeImageSlot(entry.ImageSlot);
        }
        entry.Allocation = {};
        entry.ImageSlot = PicaResources::kMaxImages;
    } else if (entry.ImageSlot < PicaResources::kMaxImages) {
        mResources.FreeImageSlot(entry.ImageSlot);
        entry.ImageSlot = PicaResources::kMaxImages;
    }
    entry.WaitingForBlock = false;
    entry.WaitingForSlab = false;
    entry.Mip0.reset();
    for (auto& mip : entry.GeneratedMips) {
        mip.clear();
        mip.shrink_to_fit();
    }
}

bool GfxRenderingAPIDeko3d::TryUploadCustomUiTextureImmediate(UiTexture& texture, const uint8_t* rgba8, uint32_t width,
                                                              uint32_t height, uint8_t mipLevels,
                                                              uint32_t totalStagingBytes) {
    if (!mDeviceReady || rgba8 == nullptr || width == 0U || height == 0U || totalStagingBytes == 0U ||
        totalStagingBytes > kUiCustomImmediateMaxBytes) {
        return false;
    }
    const UiCustomMipLevelLayout mipLayout = PlanUiCustomMipLevels(width, height, mipLevels);
    if (mipLayout.MipLevels == 0U || mipLayout.TotalStagingBytes != totalStagingBytes) {
        return false;
    }
    const bool reuseTarget = texture.Allocation.Valid() && texture.Width == width && texture.Height == height &&
                             texture.MipLevels == mipLayout.MipLevels && texture.ImageSlot < PicaResources::kMaxImages;
    PicaResources::ImageSlabBlock newAlloc{};
    DkImage newImage{};
    uint32_t newSlot = PicaResources::kMaxImages;
    if (!reuseTarget) {
        DkImageLayoutMaker maker;
        dkImageLayoutMakerDefaults(&maker, mDevice.Handle());
        maker.format = DkImageFormat_RGBA8_Unorm;
        maker.dimensions[0] = width;
        maker.dimensions[1] = height;
        maker.mipLevels = mipLayout.MipLevels;
        if (PicaDekoTileHeightShift(height) != PicaDekoDefaultTileHeightShift(height)) {
            maker.flags |= DkImageFlags_CustomTileSize;
            maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(height));
        }
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &maker);
        const uint64_t imageSize64 = dkImageLayoutGetSize(&layout);
        const uint32_t imageAlign = static_cast<uint32_t>(dkImageLayoutGetAlignment(&layout));
        if (imageSize64 == 0U || imageSize64 > PicaResources::kImageSlabMaxAlloc) {
            return false;
        }
        newAlloc = mResources.TryAllocateImageBlockNonBlocking(static_cast<uint32_t>(imageSize64), imageAlign);
        if (!newAlloc.Valid()) {
            return false;
        }
        newSlot = mResources.AllocateImageSlot();
        if (newSlot >= PicaResources::kMaxImages) {
            mResources.FreeImageBlock(newAlloc);
            return false;
        }
        dkImageInitialize(&newImage, &layout, newAlloc.Memory, newAlloc.Offset());
    }
    const StreamSpan stream = mDevice.Stream(totalStagingBytes, 256U);
    if (stream.Cpu == nullptr) {
        if (!reuseTarget) {
            mResources.FreeImageBlock(newAlloc);
            mResources.FreeImageSlot(newSlot);
        }
        return false;
    }
    std::array<std::vector<uint8_t>, 2> generatedMips;
    for (uint8_t lvl = 1U; lvl < mipLayout.MipLevels; ++lvl) {
        generatedMips[lvl - 1U].resize(mipLayout.Bytes[lvl]);
        const uint8_t* prevPixels = (lvl == 1U) ? rgba8 : generatedMips[lvl - 2U].data();
        ::Sm3dl::Renderer::DownscaleRgba8HalfAlphaWeighted(
            prevPixels, mipLayout.Width[lvl - 1U], mipLayout.Height[lvl - 1U], generatedMips[lvl - 1U].data());
    }
    auto* dstBase = static_cast<uint8_t*>(stream.Cpu);
    std::memcpy(dstBase, rgba8, mipLayout.Bytes[0]);
    for (uint8_t lvl = 1U; lvl < mipLayout.MipLevels; ++lvl) {
        std::memcpy(dstBase + mipLayout.AlignedOffsets[lvl], generatedMips[lvl - 1U].data(), mipLayout.Bytes[lvl]);
    }
    if (!reuseTarget) {
        RetireUi(texture.Allocation, texture.ImageSlot);
        texture.Allocation = newAlloc;
        texture.Image = newImage;
        texture.ImageSlot = newSlot;
        texture.Width = width;
        texture.Height = height;
        texture.MipLevels = mipLayout.MipLevels;
        ++mCounters.UiTexturesCreated;
    }
    for (uint8_t lvl = 0U; lvl < mipLayout.MipLevels; ++lvl) {
        DkImageView view;
        dkImageViewDefaults(&view, &texture.Image);
        view.mipLevelOffset = lvl;
        view.mipLevelCount = 1U;
        const DkCopyBuf copy = {stream.Gpu + mipLayout.AlignedOffsets[lvl], 0U, 0U};
        const DkImageRect rect = {0U, 0U, 0U, mipLayout.Width[lvl], mipLayout.Height[lvl], 1U};
        dkCmdBufCopyBufferToImage(mDevice.Cmd(), &copy, &view, &rect, 0U);
    }
    mResources.NoteImageUploaded();
    mResources.WriteImageDescriptor(texture.ImageSlot, texture.Image);
    return true;
}

void GfxRenderingAPIDeko3d::IngestCustomImGuiTextures(bool allowImmediate) {
    auto& store = CustomImGuiTextures();
    const uint64_t currentGen = store.DirtyGeneration.load(std::memory_order_acquire);
    if (currentGen == mCustomImGuiSyncedGen) {
        return;
    }
    struct PendingUpload {
        uint32_t Key = 0U;
        uint32_t Width = 0U;
        uint32_t Height = 0U;
        std::vector<uint8_t> Rgba8;
    };
    std::vector<uint32_t> deletedKeys;
    std::vector<PendingUpload> uploads;
    uint64_t snapshotGen = currentGen;
    {
        std::lock_guard<std::mutex> lock(store.Mutex);
        snapshotGen = store.DirtyGeneration.load(std::memory_order_acquire);
        for (auto it = store.Entries.begin(); it != store.Entries.end();) {
            auto& entry = it->second;
            if (entry.Deleted) {
                deletedKeys.push_back(it->first);
                it = store.Entries.erase(it);
                continue;
            }
            if (entry.Dirty && !entry.PendingRgba8.empty()) {
                uploads.push_back({it->first, entry.Width, entry.Height, std::move(entry.PendingRgba8)});
                entry.PendingRgba8.clear();
                entry.Dirty = false;
            }
            ++it;
        }
    }
    mCustomImGuiSyncedGen = snapshotGen;

    const auto erasePendingForKey = [&](uint32_t key) {
        for (size_t i = 0U; i < mPendingCustomUiUploads.size();) {
            if (mPendingCustomUiUploads[i].Key == key) {
                AbandonPendingCustomUiUpload(mPendingCustomUiUploads[i], /*retireForGpu=*/true);
                mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    };

    // Perform all GPU allocation, staging copy, and descriptor updates outside
    // store.Mutex so Core 0 never blocks inside RegisterTitleOverlayTextureMove
    // while large UI atlases upload asynchronously on Core 2.
    for (const uint32_t key : deletedKeys) {
        erasePendingForKey(key);
        mCustomImGuiHandles.erase(key);
        store.Ready.MarkNotReady(key);
        if (const auto idIt = mCustomImGuiTexIds.find(key); idIt != mCustomImGuiTexIds.end()) {
            DeleteTexture(idIt->second);
            mCustomImGuiTexIds.erase(idIt);
        }
    }

    // Prioritize smaller UI plates/backdrops ahead of multi-MiB atlases so tiny
    // textures claim the immediate upload budget first and medium textures win
    // shortest-job-first async streaming order.
    std::stable_sort(uploads.begin(), uploads.end(),
                     [](const PendingUpload& a, const PendingUpload& b) noexcept {
                         const uint64_t pxA = static_cast<uint64_t>(a.Width) * a.Height;
                         const uint64_t pxB = static_cast<uint64_t>(b.Width) * b.Height;
                         if (pxA != pxB) {
                             return pxA < pxB;
                         }
                         return a.Key < b.Key;
                     });

    const uint64_t frame = mDevice.Frame();
    if (mCustomUiImmediateBudgetFrame != frame) {
        mCustomUiImmediateBudgetFrame = frame;
        mCustomUiImmediateBytesThisFrame = 0U;
    }

    for (auto& pending : uploads) {
        erasePendingForKey(pending.Key);
        const uint8_t mipLevels = UiCustomTextureMipLevels(pending.Width, pending.Height);
        const UiCustomMipLevelLayout mipLayout = PlanUiCustomMipLevels(pending.Width, pending.Height, mipLevels);
        if (mipLayout.MipLevels == 0U || pending.Rgba8.size() < mipLayout.Bytes[0]) {
            ++mCounters.UiTextureFailures;
            continue;
        }
        if (allowImmediate && mDevice.FrameOpen() &&
            ShouldUploadCustomUiTextureImmediately(mipLayout.TotalStagingBytes, mCustomUiImmediateBytesThisFrame,
                                                   true)) {
            uint32_t& uiTexId = mCustomImGuiTexIds[pending.Key];
            if (uiTexId == 0U) {
                uiTexId = NewTexture();
            }
            UiTexture& tex = mUiTextures[uiTexId];
            tex.Sampler = UiCustomTextureSamplerKey(mipLayout.MipLevels);
            if (TryUploadCustomUiTextureImmediate(tex, pending.Rgba8.data(), pending.Width, pending.Height,
                                                  mipLayout.MipLevels, mipLayout.TotalStagingBytes)) {
                mCustomImGuiHandles[pending.Key] =
                    dkMakeTextureHandle(tex.ImageSlot, mResources.SamplerSlot(tex.Sampler));
                MarkCustomImGuiTextureReadyIfLive(store, pending.Key);
                mCustomUiImmediateBytesThisFrame += mipLayout.TotalStagingBytes;
                continue;
            }
        }

        // Route multi-MiB or over-budget custom UI textures through non-blocking
        // async block allocation + off-Core-2 background mipgen + overlapped
        // Mip0..Mip(N-1) strip-ring copies in EnsureFrame (before AcquireWindow),
        // keeping any existing live handle visible until the final strip finishes.
        PendingCustomUiUpload entry{};
        entry.Key = pending.Key;
        entry.Width = pending.Width;
        entry.Height = pending.Height;
        entry.MipLevels = mipLayout.MipLevels;
        if (!entry.Plan.Init(pending.Width, pending.Height, mipLayout.MipLevels)) {
            ++mCounters.UiTextureFailures;
            continue;
        }
        entry.Mip0 = std::make_shared<const std::vector<uint8_t>>(std::move(pending.Rgba8));

        DkImageLayoutMaker maker;
        dkImageLayoutMakerDefaults(&maker, mDevice.Handle());
        maker.format = DkImageFormat_RGBA8_Unorm;
        maker.dimensions[0] = entry.Width;
        maker.dimensions[1] = entry.Height;
        maker.mipLevels = entry.MipLevels;
        if (PicaDekoTileHeightShift(entry.Height) != PicaDekoDefaultTileHeightShift(entry.Height)) {
            maker.flags |= DkImageFlags_CustomTileSize;
            maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(entry.Height));
        }
        dkImageLayoutInitialize(&entry.Layout, &maker);
        const uint64_t imageSize64 = dkImageLayoutGetSize(&entry.Layout);
        const uint32_t imageAlign = static_cast<uint32_t>(dkImageLayoutGetAlignment(&entry.Layout));
        if (imageSize64 == 0U || imageSize64 > 0xFFFFFFFFULL - DK_MEMBLOCK_ALIGNMENT) {
            ++mCounters.UiTextureFailures;
            continue;
        }
        entry.ImageBytes = static_cast<uint32_t>(imageSize64);
        entry.ImageAlignment = std::max<uint32_t>(imageAlign, 256U);

        if (entry.ImageBytes <= PicaResources::kImageSlabMaxAlloc) {
            entry.Allocation = mResources.TryAllocateImageBlockNonBlocking(entry.ImageBytes, entry.ImageAlignment);
            if (entry.Allocation.Valid()) {
                entry.ImageSlot = mResources.AllocateImageSlot();
                if (entry.ImageSlot >= PicaResources::kMaxImages) {
                    mResources.FreeImageBlock(entry.Allocation);
                    entry.Allocation = {};
                    ++mCounters.UiTextureFailures;
                    continue;
                }
                dkImageInitialize(&entry.Image, &entry.Layout, entry.Allocation.Memory, entry.Allocation.Offset());
            } else if (mResources.CanWaitOnImageSlabPrewarm(entry.ImageBytes)) {
                entry.WaitingForSlab = true;
                mResources.RequestSlabPrewarmIfNeeded();
            } else {
                entry.BlockToken = mDevice.RequestBlockAsync(
                    AlignUp(entry.ImageBytes, DK_MEMBLOCK_ALIGNMENT),
                    DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "ui texture");
                if (entry.BlockToken == 0U) {
                    ++mCounters.UiTextureFailures;
                    continue;
                }
                entry.WaitingForBlock = true;
            }
        } else {
            entry.BlockToken = mDevice.RequestBlockAsync(
                AlignUp(entry.ImageBytes, DK_MEMBLOCK_ALIGNMENT),
                DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "ui texture");
            if (entry.BlockToken == 0U) {
                ++mCounters.UiTextureFailures;
                continue;
            }
            entry.WaitingForBlock = true;
        }
        if (!entry.Plan.IsMipGenDone()) {
            entry.MipGenToken = CustomUiMipGen().Submit(entry.Mip0, entry.Plan.Layout);
            entry.MipGenQueued = (entry.MipGenToken != 0U);
        }
        mPendingCustomUiUploads.push_back(std::move(entry));
    }
}

void GfxRenderingAPIDeko3d::StepCustomImGuiTextureUploads() {
    if (!mDeviceReady || !mDevice.FrameOpen()) {
        return;
    }
    const uint64_t frame = mDevice.Frame();
    if (mCustomUiStripStepFrame == frame) {
        return;
    }
    mCustomUiStripStepFrame = frame;
    IngestCustomImGuiTextures(/*allowImmediate=*/true);
    if (mPendingCustomUiUploads.empty()) {
        return;
    }

    // 1. Poll non-blocking async image block and prewarmed slab completions.
    mResources.PollSlabPrewarms();
    for (size_t i = 0U; i < mPendingCustomUiUploads.size();) {
        PendingCustomUiUpload& entry = mPendingCustomUiUploads[i];
        if (entry.WaitingForBlock) {
            const auto polled = mDevice.PollBlockAsync(entry.BlockToken);
            if (polled.State == PicaBlockRequestState::Ready) {
                entry.BlockToken = 0U;
                entry.WaitingForBlock = false;
                if (polled.Block == nullptr) {
                    AbandonPendingCustomUiUpload(entry, /*retireForGpu=*/false);
                    mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(i));
                    ++mCounters.UiTextureFailures;
                    continue;
                }
                entry.ImageSlot = mResources.AllocateImageSlot();
                if (entry.ImageSlot >= PicaResources::kMaxImages) {
                    mResources.ReleaseMemBlock(polled.Block);
                    AbandonPendingCustomUiUpload(entry, /*retireForGpu=*/false);
                    mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(i));
                    ++mCounters.UiTextureFailures;
                    continue;
                }
                entry.Allocation = {polled.Block, {}, 0U};
                dkImageInitialize(&entry.Image, &entry.Layout, polled.Block, 0U);
            } else if (polled.State == PicaBlockRequestState::Failed ||
                       polled.State == PicaBlockRequestState::Invalid) {
                entry.BlockToken = 0U;
                entry.WaitingForBlock = false;
                AbandonPendingCustomUiUpload(entry, /*retireForGpu=*/false);
                mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(i));
                ++mCounters.UiTextureFailures;
                continue;
            }
        } else if (entry.WaitingForSlab) {
            if (!mResources.CanWaitOnImageSlabPrewarm(entry.ImageBytes)) {
                entry.WaitingForSlab = false;
                entry.BlockToken = mDevice.RequestBlockAsync(
                    AlignUp(entry.ImageBytes, DK_MEMBLOCK_ALIGNMENT),
                    DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "ui texture");
                if (entry.BlockToken == 0U) {
                    AbandonPendingCustomUiUpload(entry, /*retireForGpu=*/false);
                    mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(i));
                    ++mCounters.UiTextureFailures;
                    continue;
                }
                entry.WaitingForBlock = true;
            } else {
                entry.Allocation = mResources.TryAllocateImageBlockNonBlocking(entry.ImageBytes, entry.ImageAlignment);
                if (entry.Allocation.Valid()) {
                    entry.WaitingForSlab = false;
                    entry.ImageSlot = mResources.AllocateImageSlot();
                    if (entry.ImageSlot >= PicaResources::kMaxImages) {
                        AbandonPendingCustomUiUpload(entry, /*retireForGpu=*/false);
                        mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(i));
                        ++mCounters.UiTextureFailures;
                        continue;
                    }
                    dkImageInitialize(&entry.Image, &entry.Layout, entry.Allocation.Memory, entry.Allocation.Offset());
                }
            }
        }
        ++i;
    }

    // 2. Poll non-blocking off-Core-2 mipgen completions.
    for (PendingCustomUiUpload& entry : mPendingCustomUiUploads) {
        if (entry.MipGenQueued && entry.MipGenToken != 0U) {
            if (CustomUiMipGen().TryTakeResult(entry.MipGenToken, entry.GeneratedMips)) {
                entry.MipGenToken = 0U;
                entry.MipGenQueued = false;
                entry.Plan.MarkMipGenDone();
                if (entry.Plan.CanReleaseMip0() && entry.Mip0 != nullptr) {
                    entry.Mip0.reset();
                }
            }
        }
    }

    // 3. Advance uploads via shortest-job-first scheduling: finalize ready
    // textures first, stream Mip0 strips immediately (overlapping off-Core-2
    // Mip1..Mip2 generation), and fall back to bounded Core-2 row-banded mipgen
    // only if the background worker could not start.
    auto& store = CustomImGuiTextures();
    const uint64_t startNs = armTicksToNs(armGetSystemTick());
    uint32_t copyBytesThisFrame = 0U;
    bool didAnyWorkThisFrame = false;
    bool stagingRingBlocked = false;
    const auto timeBudgetExhausted = [&]() noexcept -> bool {
        return didAnyWorkThisFrame &&
               (armTicksToNs(armGetSystemTick()) - startNs >= kUiCustomStripFrameBudgetNs);
    };

    std::vector<UiCustomUploadCandidate> candidates;
    for (;;) {
        candidates.clear();
        candidates.reserve(mPendingCustomUiUploads.size());
        for (const PendingCustomUiUpload& entry : mPendingCustomUiUploads) {
            candidates.push_back({
                entry.Plan.Layout.TotalStagingBytes,
                entry.Allocation.Valid(),
                entry.Plan.IsMipGenDone(),
                !entry.MipGenQueued,
                entry.Plan.CanCopyCurrentLevel(),
                entry.Plan.IsCopyDone(),
                entry.Plan.StripsSubmitted > 0U || entry.Plan.MipGenY > 0U || entry.Plan.MipGenLevel > 1U,
            });
        }
        const bool allowCopy =
            !stagingRingBlocked && copyBytesThisFrame < kUiCustomStripFrameBudgetBytes && !timeBudgetExhausted();
        const bool allowCpuMipGen = !timeBudgetExhausted();
        const size_t idx = SelectNextCustomUiUploadIndex(candidates, allowCopy, allowCpuMipGen);
        if (idx == kNoCustomUiUpload) {
            break;
        }
        PendingCustomUiUpload& entry = mPendingCustomUiUploads[idx];

        const auto finalizeIfReady = [&]() -> bool {
            if (!entry.Allocation.Valid() || !entry.Plan.IsMipGenDone() || !entry.Plan.IsCopyDone()) {
                return false;
            }
            mResources.NoteImageUploaded();
            mResources.WriteImageDescriptor(entry.ImageSlot, entry.Image);
            uint32_t& uiTexId = mCustomImGuiTexIds[entry.Key];
            if (uiTexId == 0U) {
                uiTexId = NewTexture();
            }
            UiTexture& tex = mUiTextures[uiTexId];
            if (tex.Allocation.Valid()) {
                RetireUi(tex.Allocation, tex.ImageSlot);
            }
            tex.Allocation = entry.Allocation;
            tex.Image = entry.Image;
            tex.ImageSlot = entry.ImageSlot;
            tex.Width = entry.Width;
            tex.Height = entry.Height;
            tex.MipLevels = entry.MipLevels;
            tex.Sampler = UiCustomTextureSamplerKey(entry.MipLevels);
            mCustomImGuiHandles[entry.Key] =
                dkMakeTextureHandle(tex.ImageSlot, mResources.SamplerSlot(tex.Sampler));
            MarkCustomImGuiTextureReadyIfLive(store, entry.Key);
            ++mCounters.UiTexturesCreated;
            // Ownership transferred to tex; clear before erasing.
            entry.Allocation = {};
            entry.ImageSlot = PicaResources::kMaxImages;
            entry.Mip0.reset();
            mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(idx));
            return true;
        };

        if (finalizeIfReady()) {
            continue;
        }

        bool madeProgress = false;
        bool entryErased = false;
        if (allowCopy && entry.Allocation.Valid() && entry.Plan.CanCopyCurrentLevel()) {
            while (entry.Plan.CanCopyCurrentLevel() && copyBytesThisFrame < kUiCustomStripFrameBudgetBytes &&
                   !timeBudgetExhausted()) {
                const uint32_t remBudget = kUiCustomStripFrameBudgetBytes - copyBytesThisFrame;
                const uint32_t maxStrip =
                    std::min(remBudget, mResources.StripStagingFailed() ? kUiCustomStripFallbackMaxBytes
                                                                        : kUiCustomStripTargetBytes);
                uint8_t lvl = 0U;
                uint32_t y = 0U;
                uint32_t rows = 0U;
                uint32_t stripBytes = 0U;
                if (!entry.Plan.PeekNextCopyStrip(maxStrip, lvl, y, rows, stripBytes)) {
                    break;
                }
                if (stripBytes > remBudget && copyBytesThisFrame != 0U) {
                    stagingRingBlocked = true;
                    break;
                }
                uint8_t* stagingCpu = nullptr;
                DkGpuAddr stagingGpu = DK_GPU_ADDR_INVALID;
                DkMemBlock stagingBlock = nullptr;
                uint32_t stagingBlockOffset = 0U;
                if (!mResources.TryAcquireStripStagingSlice(stripBytes, stagingCpu, stagingGpu, stagingBlock,
                                                            stagingBlockOffset)) {
                    if (mResources.StripStagingFailed() && stripBytes <= kUiCustomStripFallbackMaxBytes) {
                        const StreamSpan fallback = mDevice.Stream(stripBytes, 256U);
                        if (fallback.Cpu != nullptr) {
                            stagingCpu = static_cast<uint8_t*>(fallback.Cpu);
                            stagingGpu = fallback.Gpu;
                        }
                    }
                }
                if (stagingCpu == nullptr || stagingGpu == DK_GPU_ADDR_INVALID) {
                    stagingRingBlocked = true;
                    break;
                }
                const uint8_t* srcBase =
                    (lvl == 0U)
                        ? (entry.Mip0 != nullptr && entry.Mip0->size() >= entry.Plan.Layout.Bytes[0]
                               ? entry.Mip0->data()
                               : nullptr)
                        : (entry.GeneratedMips[lvl - 1U].size() >= entry.Plan.Layout.Bytes[lvl]
                               ? entry.GeneratedMips[lvl - 1U].data()
                               : nullptr);
                if (srcBase == nullptr) {
                    AbandonPendingCustomUiUpload(entry, /*retireForGpu=*/true);
                    mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(idx));
                    ++mCounters.UiTextureFailures;
                    madeProgress = true;
                    entryErased = true;
                    break;
                }
                const uint32_t lvlW = entry.Plan.Layout.Width[lvl];
                std::memcpy(stagingCpu, srcBase + static_cast<size_t>(y) * lvlW * 4U, stripBytes);
                if (stagingBlock != nullptr) {
                    const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
                    const uint32_t maxFlush = blockSize > stagingBlockOffset ? (blockSize - stagingBlockOffset) : 0U;
                    const uint32_t flushBytes = std::min<uint32_t>(AlignUp(stripBytes, 64U), maxFlush);
                    if (flushBytes != 0U) {
                        dkMemBlockFlushCpuCache(stagingBlock, stagingBlockOffset, flushBytes);
                    }
                }
                DkImageView view;
                dkImageViewDefaults(&view, &entry.Image);
                view.mipLevelOffset = lvl;
                view.mipLevelCount = 1U;
                const DkCopyBuf copy = {stagingGpu, 0U, 0U};
                const DkImageRect rect = {0U, y, 0U, lvlW, rows, 1U};
                dkCmdBufCopyBufferToImage(mDevice.Cmd(), &copy, &view, &rect, 0U);
                entry.Plan.AdvanceCopyStrip(rows);
                copyBytesThisFrame += stripBytes;
                didAnyWorkThisFrame = true;
                madeProgress = true;
                if (entry.Plan.CanReleaseMip0() && entry.Mip0 != nullptr) {
                    entry.Mip0.reset();
                }
            }
            if (!entryErased && finalizeIfReady()) {
                continue;
            }
        } else if (allowCpuMipGen && !entry.Plan.IsMipGenDone() && !entry.MipGenQueued) {
            while (!entry.Plan.IsMipGenDone() && !timeBudgetExhausted()) {
                uint8_t dstLvl = 1U;
                uint32_t dstY = 0U;
                uint32_t dstRows = 0U;
                uint32_t srcY = 0U;
                uint32_t srcRows = 0U;
                if (!entry.Plan.PeekNextMipGenBand(kUiCustomMipGenRowBandPixels, dstLvl, dstY, dstRows, srcY,
                                                   srcRows)) {
                    break;
                }
                auto& dstVec = entry.GeneratedMips[dstLvl - 1U];
                if (dstVec.size() < entry.Plan.Layout.Bytes[dstLvl]) {
                    dstVec.resize(entry.Plan.Layout.Bytes[dstLvl]);
                }
                const uint8_t* srcBase = (dstLvl == 1U) ? (entry.Mip0 != nullptr ? entry.Mip0->data() : nullptr)
                                                        : entry.GeneratedMips[dstLvl - 2U].data();
                if (srcBase == nullptr) {
                    AbandonPendingCustomUiUpload(entry, /*retireForGpu=*/true);
                    mPendingCustomUiUploads.erase(mPendingCustomUiUploads.begin() + static_cast<std::ptrdiff_t>(idx));
                    ++mCounters.UiTextureFailures;
                    madeProgress = true;
                    entryErased = true;
                    break;
                }
                const uint32_t srcW = entry.Plan.Layout.Width[dstLvl - 1U];
                const uint32_t dstW = entry.Plan.Layout.Width[dstLvl];
                ::Sm3dl::Renderer::DownscaleRgba8HalfAlphaWeighted(
                    srcBase + static_cast<size_t>(srcY) * srcW * 4U, srcW, srcRows,
                    dstVec.data() + static_cast<size_t>(dstY) * dstW * 4U);
                entry.Plan.AdvanceMipGenBand(dstRows);
                didAnyWorkThisFrame = true;
                madeProgress = true;
                if (entry.Plan.CanReleaseMip0() && entry.Mip0 != nullptr) {
                    entry.Mip0.reset();
                }
            }
            if (!entryErased && finalizeIfReady()) {
                continue;
            }
        }
        if (!madeProgress) {
            break;
        }
    }
}

void GfxRenderingAPIDeko3d::SyncCustomImGuiTextures() {
    // Runs inside RenderImGui (after AcquireWindow and before SubmitTail):
    // ingest newly registered/deleted keys, immediately upload only tiny
    // <= 256 KiB textures within the per-frame immediate budget (using zero
    // MakeBlock / AcquireLargeStaging), and defer all multi-MiB atlases to
    // StepCustomImGuiTextureUploads() in EnsureFrame (before AcquireWindow).
    IngestCustomImGuiTextures(/*allowImmediate=*/true);
}

void GfxRenderingAPIDeko3d::InitUi() {
    mUiSolidVertex = mShaders.Embedded(kUiSolidVertexKey, std::span<const uint8_t>(kUiSolidVertexDksh));
    mUiSolidFragment = mShaders.Embedded(kUiSolidFragmentKey, std::span<const uint8_t>(kUiSolidFragmentDksh));
    mUiTexturedVertex = mShaders.Embedded(kUiTexturedVertexKey, std::span<const uint8_t>(kUiTexturedVertexDksh));
    mUiTexturedFragment =
        mShaders.Embedded(kUiTexturedFragmentKey, std::span<const uint8_t>(kUiTexturedFragmentDksh));
    const bool ready = mUiSolidVertex != nullptr && mUiSolidFragment != nullptr && mUiTexturedVertex != nullptr &&
                       mUiTexturedFragment != nullptr;
    sImGuiBackend = this;
    Log("ui: shaders %s", ready ? "ready" : "MISSING");
}

void GfxRenderingAPIDeko3d::ShutdownUi() {
    if (sImGuiBackend == this) {
        sImGuiBackend = nullptr;
    }
    CustomUiMipGen().Stop();
    // After WaitIdle: nothing in flight.
    for (PendingCustomUiUpload& entry : mPendingCustomUiUploads) {
        AbandonPendingCustomUiUpload(entry, /*retireForGpu=*/false);
    }
    mPendingCustomUiUploads.clear();
    mCustomUiImmediateBudgetFrame = ~uint64_t{0};
    mCustomUiImmediateBytesThisFrame = 0U;
    mCustomUiStripStepFrame = ~uint64_t{0};
    for (auto& [id, texture] : mUiTextures) {
        if (texture.Allocation.Valid()) {
            mResources.FreeImageBlock(texture.Allocation);
            mResources.FreeImageSlot(texture.ImageSlot);
        }
    }
    mUiTextures.clear();
    for (const UiRetired& retired : mUiRetired) {
        mResources.FreeImageBlock(retired.Allocation);
        mResources.FreeImageSlot(retired.ImageSlot);
    }
    mUiRetired.clear();
    mImGuiVertices.clear();
    mImGuiVertices.shrink_to_fit();
    mImGuiFontTexture = 0;
    mCustomImGuiSyncedGen = 0U;
    mCustomImGuiTexIds.clear();
    mCustomImGuiHandles.clear();
    {
        auto& store = CustomImGuiTextures();
        std::lock_guard<std::mutex> lock(store.Mutex);
        store.Ready.ClearAll();
        for (auto& [key, entry] : store.Entries) {
            if (!entry.PendingRgba8.empty()) entry.Dirty = true;
        }
        store.DirtyGeneration.fetch_add(1U, std::memory_order_release);
    }
}

void GfxRenderingAPIDeko3d::RetireUi(const PicaResources::ImageSlabBlock& allocation, uint32_t imageSlot) {
    if (allocation.Valid()) {
        mUiRetired.push_back({allocation, imageSlot, mDevice.Frame()});
    }
}

void GfxRenderingAPIDeko3d::CollectUiRetired() {
    const uint64_t frame = mDevice.Frame();
    auto keep = mUiRetired.begin();
    for (auto it = mUiRetired.begin(); it != mUiRetired.end(); ++it) {
        if (it->Frame + kFramesInFlight <= frame) {
            mResources.FreeImageBlock(it->Allocation);
            mResources.FreeImageSlot(it->ImageSlot);
        } else {
            *keep++ = *it;
        }
    }
    mUiRetired.erase(keep, mUiRetired.end());
}

// ---- textures ---------------------------------------------------------------

uint32_t GfxRenderingAPIDeko3d::NewTexture() {
    const uint32_t id = mNextTextureId++;
    mUiTextures.emplace(id, UiTexture{});
    return id;
}

void GfxRenderingAPIDeko3d::SelectTexture(int tile, uint32_t textureId) {
    mUiActiveTile = tile & 1;
    mUiSelected[static_cast<size_t>(mUiActiveTile)] = textureId;
}

GfxRenderingAPIDeko3d::UiTexture* GfxRenderingAPIDeko3d::SelectedUiTexture() {
    const auto found = mUiTextures.find(mUiSelected[static_cast<size_t>(mUiActiveTile)]);
    return found != mUiTextures.end() ? &found->second : nullptr;
}

bool GfxRenderingAPIDeko3d::UploadUiTexture(UiTexture& texture, const uint8_t* rgba8, uint32_t width,
                                            uint32_t height, uint8_t requestedMipLevels) {
    if (!mDeviceReady || rgba8 == nullptr || width == 0U || height == 0U) {
        ++mCounters.UiTextureFailures;
        return false;
    }
    const uint8_t mipLevels = std::clamp<uint8_t>(requestedMipLevels, 1U, 3U);
    EnsureFrame();
    if (!texture.Allocation.Valid() || texture.Width != width || texture.Height != height ||
        texture.MipLevels != mipLevels) {
        // A new size or mip count: the old image may still be read by frames in flight.
        RetireUi(texture.Allocation, texture.ImageSlot);
        texture.Allocation = {};
        texture.ImageSlot = PicaResources::kMaxImages;
        DkImageLayoutMaker maker;
        dkImageLayoutMakerDefaults(&maker, mDevice.Handle());
        maker.format = DkImageFormat_RGBA8_Unorm;
        maker.dimensions[0] = width;
        maker.dimensions[1] = height;
        maker.mipLevels = mipLevels;
        // Heights 6 to 8: the block deko3d sizes the image with (PicaDekoTileHeightShift).
        if (PicaDekoTileHeightShift(height) != PicaDekoDefaultTileHeightShift(height)) {
            maker.flags |= DkImageFlags_CustomTileSize;
            maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(height));
        }
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &maker);
        // Sub-allocate from PicaResources' pre-warmed image slabs to eliminate
        // mid-frame Horizon dkMemBlockCreate syscalls for UI/overlay atlases.
        texture.Allocation = mResources.AllocateImageBlock(
            static_cast<uint32_t>(dkImageLayoutGetSize(&layout)),
            static_cast<uint32_t>(dkImageLayoutGetAlignment(&layout)), "ui texture");
        if (!texture.Allocation.Valid()) {
            ++mCounters.UiTextureFailures;
            return false;
        }
        dkImageInitialize(&texture.Image, &layout, texture.Allocation.Memory, texture.Allocation.Offset());
        texture.ImageSlot = mResources.AllocateImageSlot();
        if (texture.ImageSlot >= PicaResources::kMaxImages) {
            mResources.FreeImageBlock(texture.Allocation);
            texture.Allocation = {};
            ++mCounters.UiTextureFailures;
            return false;
        }
        texture.Width = width;
        texture.Height = height;
        texture.MipLevels = mipLevels;
        ++mCounters.UiTexturesCreated;
    }
    // Plan 256-byte-aligned staging spans for Mip0..Mip(mipLevels-1) and
    // generate optional alpha-weighted downscaled mips in CPU-cached memory so
    // uncached write-combining staging blocks are strictly write-only.
    std::array<uint32_t, 3> levelW{width, 0U, 0U};
    std::array<uint32_t, 3> levelH{height, 0U, 0U};
    std::array<uint32_t, 3> levelBytes{width * height * 4U, 0U, 0U};
    std::array<uint32_t, 3> levelOffsets{0U, 0U, 0U};
    uint32_t totalBytes = levelBytes[0];
    std::array<std::vector<uint8_t>, 2> generatedMips;
    for (uint8_t lvl = 1U; lvl < mipLevels; ++lvl) {
        levelW[lvl] = std::max(1U, levelW[lvl - 1U] >> 1U);
        levelH[lvl] = std::max(1U, levelH[lvl - 1U] >> 1U);
        levelBytes[lvl] = levelW[lvl] * levelH[lvl] * 4U;
        levelOffsets[lvl] = AlignUp(totalBytes, 256U);
        totalBytes = levelOffsets[lvl] + levelBytes[lvl];
        generatedMips[lvl - 1U].resize(levelBytes[lvl]);
        const uint8_t* prevPixels = (lvl == 1U) ? rgba8 : generatedMips[lvl - 2U].data();
        ::Sm3dl::Renderer::DownscaleRgba8HalfAlphaWeighted(
            prevPixels, levelW[lvl - 1U], levelH[lvl - 1U], generatedMips[lvl - 1U].data());
    }
    // Small UI textures (<= 512 KiB, icons/chrome/font atlas) stream directly
    // through the per-frame ring buffer with zero dkMemBlockCreate syscalls.
    // Large textures (> 512 KiB, e.g. 2048x1024 icon atlas) reuse PicaResources'
    // CPU-cached large staging pool for full Cortex-A57 memcpy bandwidth.
    constexpr uint32_t kMaxStreamUiUploadBytes = 512U << 10;
    DkGpuAddr srcGpu = DK_GPU_ADDR_INVALID;
    void* dstStagingCpu = nullptr;
    DkMemBlock stagingBlock = nullptr;
    uint32_t stagingFlushOffset = 0U;
    DkMemBlock dedicatedStaging = nullptr;
    if (totalBytes <= kMaxStreamUiUploadBytes) {
        const StreamSpan stream = mDevice.Stream(totalBytes, 256U);
        if (stream.Cpu != nullptr) {
            dstStagingCpu = stream.Cpu;
            srcGpu = stream.Gpu;
        }
    }
    if (srcGpu == DK_GPU_ADDR_INVALID) {
        if (mResources.AcquireLargeStaging(totalBytes, "ui texture staging", dstStagingCpu, srcGpu, stagingBlock,
                                           &stagingFlushOffset)) {
            // CPU-cached pooled staging block; flushed below after memcpy.
        } else {
            dedicatedStaging = mDevice.MakeBlock(totalBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                                 "ui texture staging");
            if (dedicatedStaging == nullptr) {
                ++mCounters.UiTextureFailures;
                return false;
            }
            dstStagingCpu = dkMemBlockGetCpuAddr(dedicatedStaging);
            srcGpu = dkMemBlockGetGpuAddr(dedicatedStaging);
        }
    }
    auto* dstBase = static_cast<uint8_t*>(dstStagingCpu);
    std::memcpy(dstBase, rgba8, levelBytes[0]);
    for (uint8_t lvl = 1U; lvl < mipLevels; ++lvl) {
        std::memcpy(dstBase + levelOffsets[lvl], generatedMips[lvl - 1U].data(), levelBytes[lvl]);
    }
    if (stagingBlock != nullptr) {
        const uint32_t blockSize = dkMemBlockGetSize(stagingBlock);
        const uint32_t maxFlush = blockSize > stagingFlushOffset ? (blockSize - stagingFlushOffset) : 0U;
        const uint32_t flushBytes = std::min<uint32_t>(AlignUp(totalBytes, 64U), maxFlush);
        if (flushBytes != 0U) {
            dkMemBlockFlushCpuCache(stagingBlock, stagingFlushOffset, flushBytes);
        }
    }
    for (uint8_t lvl = 0U; lvl < mipLevels; ++lvl) {
        DkImageView view;
        dkImageViewDefaults(&view, &texture.Image);
        view.mipLevelOffset = lvl;
        view.mipLevelCount = 1U;
        const DkCopyBuf copy = {srcGpu + levelOffsets[lvl], 0U, 0U};
        const DkImageRect rect = {0U, 0U, 0U, levelW[lvl], levelH[lvl], 1U};
        dkCmdBufCopyBufferToImage(mDevice.Cmd(), &copy, &view, &rect, 0U);
    }
    // Ask for a full image+L2+descriptor barrier before the next draw samples it.
    mResources.NoteImageUploaded();
    mResources.WriteImageDescriptor(texture.ImageSlot, texture.Image);
    if (dedicatedStaging != nullptr) {
        RetireUi({dedicatedStaging, {}}, PicaResources::kMaxImages);
    }
    return true;
}

void GfxRenderingAPIDeko3d::UploadTexture(const uint8_t* rgba32Buf, uint32_t width, uint32_t height) {
    UiTexture* texture = SelectedUiTexture();
    if (texture == nullptr) {
        ++mCounters.UiTextureFailures;
        return;
    }
    UploadUiTexture(*texture, rgba32Buf, width, height);
}

void GfxRenderingAPIDeko3d::SetSamplerParameters(int sampler, bool linear_filter, uint32_t cms, uint32_t cmt) {
    const auto found = mUiTextures.find(mUiSelected[static_cast<size_t>(sampler & 1)]);
    if (found != mUiTextures.end()) {
        found->second.Sampler = UiLegacySamplerKey(linear_filter, cms, cmt);
    }
}

bool GfxRenderingAPIDeko3d::SetNativeSamplerParameters(int sampler, const GfxNativeSamplerState& state) {
    if (sampler < 0 || sampler > 1) {
        return false;
    }
    const auto found = mUiTextures.find(mUiSelected[static_cast<size_t>(sampler)]);
    if (found != mUiTextures.end()) {
        found->second.Sampler = UiSamplerKey(state);
    }
    return true;
}

void GfxRenderingAPIDeko3d::DeleteTexture(uint32_t texId) {
    const auto found = mUiTextures.find(texId);
    if (found == mUiTextures.end()) {
        return;
    }
    RetireUi(found->second.Allocation, found->second.ImageSlot);
    mUiTextures.erase(found);
}

// ---- state ------------------------------------------------------------------

void GfxRenderingAPIDeko3d::SetViewport(int x, int y, int width, int height) {
    mUiViewport = {x, y, width, height};
    mUiViewportSet = true;
}

void GfxRenderingAPIDeko3d::SetScissor(int x, int y, int width, int height) {
    mUiScissor = {x, y, width, height};
    mUiScissorSet = true;
}

void GfxRenderingAPIDeko3d::SetUseAlpha(bool useAlpha) {
    mUiUseAlpha = useAlpha;
}

bool GfxRenderingAPIDeko3d::SetSm3dlNativeTransform(const float* row_major_matrix) {
    if (row_major_matrix == nullptr) {
        return false;
    }
    std::memcpy(mUiTransform.data(), row_major_matrix, sizeof(float) * mUiTransform.size());
    return true;
}

// ---- drawing ------------------------------------------------------------------

void GfxRenderingAPIDeko3d::DrawTriangles(float buf_vbo[], size_t buf_vbo_len, size_t buf_vbo_num_tris) {
    if (!mDeviceReady) {
        return;
    }
    const UiVertexLayout layout = ClassifyUiVertices(buf_vbo_len, buf_vbo_num_tris);
    if (mCurrentFramebuffer != 0 || layout == UiVertexLayout::Unsupported) {
        if (layout == UiVertexLayout::Unsupported && mCounters.UiDrawsSkipped == 0U) {
            Log("ui: unsupported triangle list (%zu floats, %zu triangles, framebuffer %d)", buf_vbo_len,
                buf_vbo_num_tris, mCurrentFramebuffer);
        }
        ++mCounters.UiDrawsSkipped;
        return;
    }
    const UiTexture* texture = nullptr;
    if (layout == UiVertexLayout::Textured) {
        const auto found = mUiTextures.find(mUiSelected[0]);
        if (found == mUiTextures.end() || !found->second.Allocation.Valid()) {
            ++mCounters.UiDrawsSkipped;
            return;
        }
        texture = &found->second;
    }
    const bool invertY = !mFramebuffers.empty() && mFramebuffers[0].InvertY;
    const uint32_t width = mDevice.Width();
    const uint32_t height = mDevice.Height();
    const UiRect whole = {0U, 0U, width, height};
    const UiRect viewport = mUiViewportSet ? GlRectToUpperLeft(mUiViewport[0], mUiViewport[1], mUiViewport[2],
                                                               mUiViewport[3], width, height, invertY)
                                           : whole;
    const UiRect scissor = mUiScissorSet ? GlRectToUpperLeft(mUiScissor[0], mUiScissor[1], mUiScissor[2],
                                                             mUiScissor[3], width, height, invertY)
                                         : whole;
    if (RecordUiDraw(buf_vbo, buf_vbo_len, buf_vbo_num_tris * 3U, layout, texture, viewport, scissor,
                     UiClipYScale(invertY), mUiUseAlpha, mUiTransform.data())) {
        ++mCounters.UiDraws;
    } else {
        ++mCounters.UiDrawsSkipped;
    }
}

bool GfxRenderingAPIDeko3d::RecordUiDraw(const float* vertices, size_t floats, size_t vertexCount,
                                         UiVertexLayout layout, const UiTexture* texture, const UiRect& viewport,
                                         const UiRect& scissor, float clipYScale, bool blend,
                                         const float* transform) {
    const bool textured = layout == UiVertexLayout::Textured;
    const DkShader* vertexShader = textured ? mUiTexturedVertex : mUiSolidVertex;
    const DkShader* fragmentShader = textured ? mUiTexturedFragment : mUiSolidFragment;
    if (vertexShader == nullptr || fragmentShader == nullptr || (textured && texture == nullptr) ||
        viewport.Width == 0U || viewport.Height == 0U || scissor.Width == 0U || scissor.Height == 0U) {
        return false;
    }
    BindWindowTarget();
    if (!mWindowBound) {
        return false;
    }
    const uint32_t vertexBytes = static_cast<uint32_t>(floats * sizeof(float));
    const StreamSpan params = mDevice.Stream(AlignUp(kUiParamsBytes, DK_UNIFORM_BUF_ALIGNMENT),
                                             DK_UNIFORM_BUF_ALIGNMENT);
    const StreamSpan stream = mDevice.Stream(vertexBytes, 16U);
    if (params.Cpu == nullptr || stream.Cpu == nullptr) {
        return false;
    }
    float values[20];
    std::memcpy(values, transform, 16U * sizeof(float));
    values[16] = clipYScale;
    values[17] = 0.0F;
    values[18] = 0.0F;
    values[19] = 0.0F;
    std::memcpy(params.Cpu, values, sizeof(values));
    std::memcpy(stream.Cpu, vertices, vertexBytes);

    DkCmdBuf cmd = mDevice.Cmd();
    FlushPicaInvalidations();
    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    if (blend) {
        // GL Fast3D: glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA).
        dkColorStateSetBlendEnable(&colorState, 0, true);
        DkBlendState blendState;
        dkBlendStateDefaults(&blendState);
        dkBlendStateSetOps(&blendState, DkBlendOp_Add, DkBlendOp_Add);
        dkBlendStateSetFactors(&blendState, DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha,
                               DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha);
        dkCmdBufBindBlendState(cmd, 0, &blendState);
    }
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);

    ApplyDkViewport(cmd, static_cast<float>(viewport.X), static_cast<float>(viewport.Y),
                    static_cast<float>(viewport.Width), static_cast<float>(viewport.Height));
    const DkScissor dkScissor = {scissor.X, scissor.Y, scissor.Width, scissor.Height};
    dkCmdBufSetScissors(cmd, 0, &dkScissor, 1);

    // xyzw, [uv], rgba from one interleaved buffer.
    const uint32_t stride = (textured ? kUiTexturedFloats : kUiSolidFloats) * sizeof(float);
    DkVtxAttribState attributes[3] = {};
    const auto attribute = [](uint32_t offset, DkVtxAttribSize size) {
        DkVtxAttribState state{};
        state.bufferId = 0;
        state.isFixed = 0;
        state.offset = offset;
        state.size = size;
        state.type = DkVtxAttribType_Float;
        state.isBgra = 0;
        return state;
    };
    uint32_t attributeCount = 0U;
    attributes[attributeCount++] = attribute(0U, DkVtxAttribSize_4x32);
    if (textured) {
        attributes[attributeCount++] = attribute(16U, DkVtxAttribSize_2x32);
        attributes[attributeCount++] = attribute(24U, DkVtxAttribSize_4x32);
    } else {
        attributes[attributeCount++] = attribute(16U, DkVtxAttribSize_4x32);
    }
    const DkVtxBufferState buffer = {stride, 0U};
    const DkBufExtents extent = {stream.Gpu, vertexBytes};
    dkCmdBufBindVtxAttribState(cmd, attributes, attributeCount);
    dkCmdBufBindVtxBufferState(cmd, &buffer, 1);
    dkCmdBufBindVtxBuffers(cmd, 0, &extent, 1);

    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[] = {vertexShader, fragmentShader};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, params.Gpu,
                              AlignUp(kUiParamsBytes, DK_UNIFORM_BUF_ALIGNMENT));
    if (textured) {
        dkCmdBufBindTexture(cmd, DkStage_Fragment, 0,
                            dkMakeTextureHandle(texture->ImageSlot, mResources.SamplerSlot(texture->Sampler)));
    }
    dkCmdBufDraw(cmd, DkPrimitive_Triangles, static_cast<uint32_t>(vertexCount), 1, 0, 0);
    mDevice.NoteRenderTargetWrite();
    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    mDevice.Checkpoint("ui", vertexCount, textured ? texture->ImageSlot : 0U);
    return true;
}

// ---- ImGui ----------------------------------------------------------------------

void GfxRenderingAPIDeko3d::RenderImGui(const ImDrawData* data) {
    if (!mDeviceReady || data == nullptr || data->TotalVtxCount <= 0 || data->TotalIdxCount <= 0) {
        return;
    }
    if (mUiTexturedVertex == nullptr || mUiTexturedFragment == nullptr) {
        return;
    }
    if (mImGuiFontTexture == 0U) {
        // The atlas is built by ImGui::NewFrame on the game thread; its pixels
        // stay put afterwards (the GL backend reads them on this thread too).
        unsigned char* pixels = nullptr;
        int atlasWidth = 0;
        int atlasHeight = 0;
        ImGui::GetIO().Fonts->GetTexDataAsRGBA32(&pixels, &atlasWidth, &atlasHeight);
        const uint32_t id = NewTexture();
        UiTexture& atlas = mUiTextures[id];
        atlas.Sampler.MinLinear = true;
        atlas.Sampler.MagLinear = true;
        if (pixels == nullptr || atlasWidth <= 0 || atlasHeight <= 0 ||
            !UploadUiTexture(atlas, pixels, static_cast<uint32_t>(atlasWidth), static_cast<uint32_t>(atlasHeight))) {
            DeleteTexture(id);
            return;
        }
        mImGuiFontTexture = id;
        Log("ui: imgui font atlas %dx%d", atlasWidth, atlasHeight);
    }
    const auto atlas = mUiTextures.find(mImGuiFontTexture);
    if (atlas == mUiTextures.end() || !atlas->second.Allocation.Valid()) {
        return;
    }
    SyncCustomImGuiTextures();

    const auto resolveCmdHandle = [&](uintptr_t texture, DkResHandle defaultHandle) -> DkResHandle {
        if (texture == 0U || texture == mImGuiFontTexture) {
            return defaultHandle;
        }
        if (texture <= UINT32_MAX) {
            if (const auto it = mCustomImGuiHandles.find(static_cast<uint32_t>(texture));
                it != mCustomImGuiHandles.end()) {
                return it->second;
            }
        }
        return ~0U;
    };
    ++mCounters.ImGuiFrames;
    const uint32_t width = mDevice.Width();
    const uint32_t height = mDevice.Height();
    if (width == 0U || height == 0U) {
        return;
    }
    const PicaRect safe = ComputePicaScreenSafeArea(width, height, mFrameDisplayScreenScalePercent);
    const uint32_t safeX = static_cast<uint32_t>(std::max(0, safe.X));
    const uint32_t safeY = static_cast<uint32_t>(std::max(0, safe.Y));
    const uint32_t safeW = static_cast<uint32_t>(std::max(1, safe.Width));
    const uint32_t safeH = static_cast<uint32_t>(std::max(1, safe.Height));
    const float displayWidth = data->DisplaySize.x > 0.0F ? data->DisplaySize.x : static_cast<float>(width);
    const float displayHeight = data->DisplaySize.y > 0.0F ? data->DisplaySize.y : static_cast<float>(height);

    // Pre-scan draw lists to compute combined vertex/index buffer sizes and
    // avoid binding/uploading when all commands are clipped or empty.
    uint64_t totalVtx = 0U;
    uint64_t totalIdx = 0U;
    uint64_t skippedCommands = 0U;
    bool hasDrawableCommand = false;
    for (const ImDrawList* list : data->CmdLists) {
        if (list == nullptr) {
            continue;
        }
        const bool hasGeometry = list->VtxBuffer.Size > 0 && list->IdxBuffer.Size > 0;
        if (hasGeometry) {
            totalVtx += static_cast<uint64_t>(list->VtxBuffer.Size);
            totalIdx += static_cast<uint64_t>(list->IdxBuffer.Size);
        }
        const uint32_t vtxCount = hasGeometry ? static_cast<uint32_t>(list->VtxBuffer.Size) : 0U;
        const uint32_t idxCount = hasGeometry ? static_cast<uint32_t>(list->IdxBuffer.Size) : 0U;
        for (const ImDrawCmd& command : list->CmdBuffer) {
            if (command.UserCallback != nullptr || command.ElemCount == 0U) {
                continue;
            }
            // Font atlas (TexID 0 or mImGuiFontTexture) or registered custom RGBA8 texture.
            const auto texture = (uintptr_t)command.GetTexID();
            if (resolveCmdHandle(texture, 0U) == ~0U) {
                ++skippedCommands;
                continue;
            }
            if (!hasGeometry || command.IdxOffset > idxCount || command.ElemCount > idxCount - command.IdxOffset ||
                command.VtxOffset >= vtxCount) {
                continue;
            }
            const UiRect scissor =
                ImGuiClipToSafeScissor(command.ClipRect.x, command.ClipRect.y,
                                       command.ClipRect.z, command.ClipRect.w,
                                       data->DisplayPos.x, data->DisplayPos.y,
                                       displayWidth, displayHeight,
                                       safeX, safeY, safeW, safeH, width, height);
            if (scissor.Width == 0U || scissor.Height == 0U) {
                continue;
            }
            hasDrawableCommand = true;
        }
    }
    mCounters.ImGuiCommandsSkipped += skippedCommands;
    if (!hasDrawableCommand || totalVtx == 0U || totalIdx == 0U) {
        return;
    }

    static_assert(sizeof(ImDrawVert) == 20U &&
                  offsetof(ImDrawVert, pos) == 0U &&
                  offsetof(ImDrawVert, uv) == 8U &&
                  offsetof(ImDrawVert, col) == 16U);
    static_assert(sizeof(ImDrawIdx) == 2U || sizeof(ImDrawIdx) == 4U);
    constexpr DkIdxFormat kImGuiIdxFormat = sizeof(ImDrawIdx) == 2U ? DkIdxFormat_Uint16 : DkIdxFormat_Uint32;

    const uint64_t vtxBytes64 = totalVtx * sizeof(ImDrawVert);
    const uint64_t idxBytes64 = totalIdx * sizeof(ImDrawIdx);
    if (vtxBytes64 > UINT32_MAX || idxBytes64 > UINT32_MAX) {
        return;
    }
    BindWindowTarget();
    if (!mWindowBound) {
        return;
    }

    const uint32_t paramsAligned = AlignUp(kUiParamsBytes, DK_UNIFORM_BUF_ALIGNMENT);
    const StreamSpan params = mDevice.Stream(paramsAligned, DK_UNIFORM_BUF_ALIGNMENT);
    const StreamSpan vtxStream = mDevice.Stream(static_cast<uint32_t>(vtxBytes64), 16U);
    const StreamSpan idxStream = mDevice.Stream(static_cast<uint32_t>(idxBytes64), 4U);
    if (params.Cpu == nullptr || vtxStream.Cpu == nullptr || idxStream.Cpu == nullptr) {
        return;
    }

    const std::array<float, 16> ortho =
        MakeImGuiOrthoTransform(data->DisplayPos.x, data->DisplayPos.y, displayWidth, displayHeight);
    float values[20];
    std::memcpy(values, ortho.data(), sizeof(ortho));
    values[16] = UiClipYScale(false);
    values[17] = 0.0F;
    values[18] = 0.0F;
    values[19] = 0.0F;
    std::memcpy(params.Cpu, values, sizeof(values));

    // Resolve the sampler slot before FlushPicaInvalidations so any freshly
    // written sampler descriptor is visible to the GPU before drawing.
    const DkResHandle atlasHandle =
        dkMakeTextureHandle(atlas->second.ImageSlot, mResources.SamplerSlot(atlas->second.Sampler));

    // Hoist all invariant Deko3D pipeline state once for the entire ImGui frame
    // and stream native 20-byte ImDrawVert + index buffers directly for indexed
    // draws (avoiding per-index CPU expansion and per-command state rebinds).
    DkCmdBuf cmd = mDevice.Cmd();
    FlushPicaInvalidations();
    DkRasterizerState rasterizer;
    dkRasterizerStateDefaults(&rasterizer);
    rasterizer.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(cmd, &rasterizer);
    DkDepthStencilState depthStencil;
    dkDepthStencilStateDefaults(&depthStencil);
    depthStencil.depthTestEnable = 0;
    depthStencil.depthWriteEnable = 0;
    depthStencil.stencilTestEnable = 0;
    dkCmdBufBindDepthStencilState(cmd, &depthStencil);
    DkColorState colorState;
    dkColorStateDefaults(&colorState);
    dkColorStateSetBlendEnable(&colorState, 0, true);
    DkBlendState blendState;
    dkBlendStateDefaults(&blendState);
    dkBlendStateSetOps(&blendState, DkBlendOp_Add, DkBlendOp_Add);
    dkBlendStateSetFactors(&blendState, DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha,
                           DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha);
    dkCmdBufBindBlendState(cmd, 0, &blendState);
    dkCmdBufBindColorState(cmd, &colorState);
    DkColorWriteState writeState;
    dkColorWriteStateDefaults(&writeState);
    dkCmdBufBindColorWriteState(cmd, &writeState);

    ApplyDkViewport(cmd, static_cast<float>(safeX), static_cast<float>(safeY),
                    static_cast<float>(safeW), static_cast<float>(safeH));

    DkVtxAttribState attributes[3] = {};
    attributes[0].bufferId = 0;
    attributes[0].isFixed = 0;
    attributes[0].offset = static_cast<uint32_t>(offsetof(ImDrawVert, pos));
    attributes[0].size = DkVtxAttribSize_2x32;
    attributes[0].type = DkVtxAttribType_Float;
    attributes[0].isBgra = 0;

    attributes[1].bufferId = 0;
    attributes[1].isFixed = 0;
    attributes[1].offset = static_cast<uint32_t>(offsetof(ImDrawVert, uv));
    attributes[1].size = DkVtxAttribSize_2x32;
    attributes[1].type = DkVtxAttribType_Float;
    attributes[1].isBgra = 0;

    attributes[2].bufferId = 0;
    attributes[2].isFixed = 0;
    attributes[2].offset = static_cast<uint32_t>(offsetof(ImDrawVert, col));
    attributes[2].size = DkVtxAttribSize_4x8;
    attributes[2].type = DkVtxAttribType_Unorm;
    attributes[2].isBgra = 0;

    const DkVtxBufferState buffer = {sizeof(ImDrawVert), 0U};
    const DkBufExtents extent = {vtxStream.Gpu, static_cast<uint32_t>(vtxBytes64)};
    dkCmdBufBindVtxAttribState(cmd, attributes, 3);
    dkCmdBufBindVtxBufferState(cmd, &buffer, 1);
    dkCmdBufBindVtxBuffers(cmd, 0, &extent, 1);
    dkCmdBufBindIdxBuffer(cmd, kImGuiIdxFormat, idxStream.Gpu);

    UnbindPicaGeometryShaderIfActive(cmd);
    const DkShader* shaders[] = {mUiTexturedVertex, mUiTexturedFragment};
    dkCmdBufBindShaders(cmd, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
    dkCmdBufBindUniformBuffer(cmd, DkStage_Vertex, 0, params.Gpu, paramsAligned);

    auto* vtxDst = static_cast<ImDrawVert*>(vtxStream.Cpu);
    auto* idxDst = static_cast<ImDrawIdx*>(idxStream.Cpu);
    uint32_t listVtxBase = 0U;
    uint32_t listIdxBase = 0U;
    bool textureBound = false;
    DkResHandle boundTexture = 0U;
    bool scissorBound = false;
    UiRect lastScissor{};

    for (const ImDrawList* list : data->CmdLists) {
        if (list == nullptr || list->VtxBuffer.Size <= 0 || list->IdxBuffer.Size <= 0) {
            continue;
        }
        const uint32_t vtxCount = static_cast<uint32_t>(list->VtxBuffer.Size);
        const uint32_t idxCount = static_cast<uint32_t>(list->IdxBuffer.Size);
        std::memcpy(vtxDst + listVtxBase, list->VtxBuffer.Data, static_cast<size_t>(vtxCount) * sizeof(ImDrawVert));
        std::memcpy(idxDst + listIdxBase, list->IdxBuffer.Data, static_cast<size_t>(idxCount) * sizeof(ImDrawIdx));

        for (const ImDrawCmd& command : list->CmdBuffer) {
            if (command.UserCallback != nullptr || command.ElemCount == 0U) {
                continue;
            }
            const auto texture = (uintptr_t)command.GetTexID();
            const DkResHandle cmdHandle = resolveCmdHandle(texture, atlasHandle);
            if (cmdHandle == ~0U) {
                continue;
            }
            if (command.IdxOffset > idxCount || command.ElemCount > idxCount - command.IdxOffset ||
                command.VtxOffset >= vtxCount) {
                continue;
            }
            const UiRect scissor =
                ImGuiClipToSafeScissor(command.ClipRect.x, command.ClipRect.y,
                                       command.ClipRect.z, command.ClipRect.w,
                                       data->DisplayPos.x, data->DisplayPos.y,
                                       displayWidth, displayHeight,
                                       safeX, safeY, safeW, safeH, width, height);
            if (scissor.Width == 0U || scissor.Height == 0U) {
                continue;
            }
            if (!textureBound || boundTexture != cmdHandle) {
                dkCmdBufBindTexture(cmd, DkStage_Fragment, 0, cmdHandle);
                boundTexture = cmdHandle;
                textureBound = true;
            }
            if (!scissorBound || !(lastScissor == scissor)) {
                const DkScissor dkScissor = {scissor.X, scissor.Y, scissor.Width, scissor.Height};
                dkCmdBufSetScissors(cmd, 0, &dkScissor, 1);
                lastScissor = scissor;
                scissorBound = true;
            }
            const uint32_t firstIndex = listIdxBase + command.IdxOffset;
            const int32_t vertexOffset = static_cast<int32_t>(listVtxBase + command.VtxOffset);
            dkCmdBufDrawIndexed(cmd, DkPrimitive_Triangles, command.ElemCount, 1U, firstIndex, vertexOffset, 0U);
            mDevice.NoteRenderTargetWrite();
            ++mCounters.ImGuiCommands;
        }
        listVtxBase += vtxCount;
        listIdxBase += idxCount;
    }

    const bool swizzleSet = mDrawState.ViewportSwizzleSet;
    mDrawState.Reset();
    mDrawState.ViewportSwizzleSet = swizzleSet;
    mDevice.Checkpoint("imgui", totalIdx, atlas->second.ImageSlot);
}

void GfxRenderingAPIDeko3d::LogUiCounters(const char* when) {
    Log("ui (%s): draws=%llu skipped=%llu textures=%llu live=%zu failures=%llu; imgui frames=%llu commands=%llu "
        "skipped=%llu",
        when, static_cast<unsigned long long>(mCounters.UiDraws),
        static_cast<unsigned long long>(mCounters.UiDrawsSkipped),
        static_cast<unsigned long long>(mCounters.UiTexturesCreated), mUiTextures.size(),
        static_cast<unsigned long long>(mCounters.UiTextureFailures),
        static_cast<unsigned long long>(mCounters.ImGuiFrames),
        static_cast<unsigned long long>(mCounters.ImGuiCommands),
        static_cast<unsigned long long>(mCounters.ImGuiCommandsSkipped));
}

} // namespace Fast

#endif
