// Tests of the right-eye draw list switch (ctr_right_eye_skip.h) on a
// made-up memory: the game build's signature, finding the framework object
// at its usual place and by a scan, the flags written and put back, and
// every case in which nothing may be written.
#include "ctr_right_eye_skip.h"
#include "ctr_widescreen_filter.h"
#include "pica_vertex_program_test_assembler.h"
#include "sm3dl_native_a32_memory.h"

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

using Sm3dlNativeGame::CtrRightEyeSkip;

namespace {
int gFailures = 0;
void Require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}

struct FakeMemory {
    std::unordered_map<uint32_t, uint32_t> Words;
    unsigned Writes = 0;
    bool Read32(uint32_t address, uint32_t* value) const {
        const auto found = Words.find(address);
        if (found == Words.end()) return false;
        *value = found->second;
        return true;
    }
    bool Write32(uint32_t address, uint32_t value) {
        if (Words.find(address) == Words.end()) return false;
        Words[address] = value;
        ++Writes;
        return true;
    }
};

constexpr uint32_t kDirector = 0x15922C70U;

FakeMemory Game(uint32_t framework) {
    FakeMemory memory;
    for (const auto& [address, word] : CtrRightEyeSkip::kSignature) memory.Words[address] = word;
    memory.Words[framework] = CtrRightEyeSkip::kFrameworkVtable;
    memory.Words[framework + CtrRightEyeSkip::kDirectorOffset] = kDirector;
    for (uint32_t list : {CtrRightEyeSkip::kLeftListOffset, CtrRightEyeSkip::kLowerListOffset,
                          CtrRightEyeSkip::kRightListOffset}) {
        memory.Words[kDirector + list + CtrRightEyeSkip::kListFlagsOffset] = 0U;
    }
    return memory;
}

uint32_t RightFlags(const FakeMemory& memory) {
    return memory.Words.at(kDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset);
}

void TestInterleavedRightEyeFilterSkip() {
    using namespace Sm3dlNativeGame;
    namespace Asm = PicaVertexProgramTestAssembler;

    constexpr uint32_t kGuestBase = 0x14000000U;
    constexpr uint32_t kPhysicalBase = 0x18000000U;
    constexpr uint32_t kMemorySize = 0x00800000U;
    constexpr uint32_t kEye1Off = 0x00000000U;
    constexpr uint32_t kEye2Off = 0x00100000U;
    constexpr uint32_t kLowerOff = 0x00200000U;
    constexpr uint32_t kDepthOff = 0x00280000U;
    constexpr uint32_t kTempCopyOff = 0x00300000U;
    constexpr uint32_t kBloomMipOff = 0x00380000U;
    constexpr uint32_t kStaticTexOff = 0x00400000U;
    constexpr uint32_t kLcdOut1Off = 0x00480000U;
    constexpr uint32_t kLcdOut2Off = 0x00500000U;
    constexpr uint32_t kLcdOutLowerOff = 0x00580000U;
    constexpr uint32_t kVboOff = 0x00600000U;

    const auto encF24 = [](float v) -> uint32_t {
        const uint32_t bits = std::bit_cast<uint32_t>(v);
        if ((bits & 0x7FFFFFFFU) == 0U) return 0U;
        return ((bits >> 8U) & 0x800000U) | (((bits & 0x7FFFFFFFU) - 0x20000000U) >> 7U);
    };

    NativeA32Memory mem;
    std::string err;
    Require(mem.MapRegion({"vram", kGuestBase, kMemorySize, true, false, {}}, &err),
            "interleaved right-eye test: failed to map synthetic memory");
    const float triVerts[12] = {
        -1.0F, -1.0F, 0.0F, 1.0F,
         1.0F, -1.0F, 0.0F, 1.0F,
         0.0F,  1.0F, 0.0F, 1.0F,
    };
    Require(mem.WriteBytes(kGuestBase + kVboOff,
                           std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(triVerts), sizeof(triVerts))),
            "interleaved right-eye test: failed to write vertex buffer");

    Sm3dlPicaPhysicalMemoryView view(
        mem, std::vector<Sm3dlPicaPhysicalMemoryRegion>{{kPhysicalBase, kGuestBase, kMemorySize}});

    Sm3dlPicaShaderState sh;
    sh.Swizzles[0] = Asm::Descriptor("x");
    sh.Swizzles[1] = Asm::Descriptor("y");
    sh.Swizzles[2] = Asm::Descriptor("z");
    sh.Swizzles[3] = Asm::Descriptor("w");
    sh.SwizzleWordCount = 4U;
    sh.Program[0] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(86U), Asm::V(0), 0);
    sh.Program[1] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(87U), Asm::V(0), 1);
    sh.Program[2] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(88U), Asm::V(0), 2);
    sh.Program[3] = Asm::F1(Asm::DP4, Asm::O(0), Asm::C(89U), Asm::V(0), 3);
    sh.Program[4] = Asm::F2(Asm::END, 0, 0);
    sh.ProgramWordCount = 5U;

    const auto makeDraw = [&](uint32_t colorOff, bool isLower, bool depthOn, bool blendOn,
                              uint32_t tex0Off) {
        Sm3dlPicaDrawPacket pkt;
        pkt.VertexShader = sh;
        pkt.VertexShader.FloatUniforms[86] = {1.0F, 0.0F, 0.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[87] = {0.0F, 1.0F, 0.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[88] = {0.0F, 0.0F, 1.0F, 0.0F};
        pkt.VertexShader.FloatUniforms[89] =
            depthOn ? std::array<float, 4>{0.0F, 0.0F, -1.0F, 0.0F}
                    : std::array<float, 4>{0.0F, 0.0F, 0.0F, 1.0F};
        pkt.Registers[0x11CU] = (kPhysicalBase + kDepthOff) / 8U;
        pkt.Registers[0x11DU] = (kPhysicalBase + colorOff) / 8U;
        pkt.Registers[0x11EU] = 240U | ((isLower ? 319U : 399U) << 12U) | (1U << 24U);
        pkt.Registers[0x041U] = encF24(120.0F);
        pkt.Registers[0x043U] = encF24(isLower ? 160.0F : 200.0F);
        pkt.Registers[0x2BDU] = 1U;
        pkt.Registers[0x050U] = 0x03020100U;
        pkt.Registers[0x107U] = depthOn ? 0x1F01U : 0x0F00U;
        pkt.Registers[0x100U] = blendOn ? 0x0100U : 0x0000U;
        if (tex0Off != UINT32_MAX) {
            pkt.Registers[0x080U] = 0x01U;
            pkt.Registers[0x082U] = (256U << 16U) | 512U;
            pkt.Registers[0x085U] = (kPhysicalBase + tex0Off) / 8U;
        }
        pkt.Registers[0x200U] = (kPhysicalBase / 16U) << 1U;
        pkt.Registers[0x201U] = 0x0000000FU;
        pkt.Registers[0x203U] = kVboOff;
        pkt.Registers[0x205U] = (16U << 16U) | (1U << 28U);
        pkt.Registers[0x228U] = 3U;
        return pkt;
    };

    const auto makeUpperXfer = [&](uint32_t inOff, uint32_t outOff) {
        Sm3dlPicaDisplayTransfer xfer{};
        xfer.InputAddress = kGuestBase + inOff;
        xfer.OutputAddress = kGuestBase + outOff;
        xfer.InputSize = 240U | (400U << 16U);
        xfer.OutputSize = 240U | (400U << 16U);
        xfer.Flags = 0U;
        return xfer;
    };
    const auto makeLowerXfer = [&]() {
        Sm3dlPicaDisplayTransfer xfer{};
        xfer.InputAddress = kGuestBase + kLowerOff;
        xfer.OutputAddress = kGuestBase + kLcdOutLowerOff;
        xfer.InputSize = 240U | (320U << 16U);
        xfer.OutputSize = 240U | (320U << 16U);
        xfer.Flags = 0U;
        return xfer;
    };
    const auto makeRawCopy = [&](uint32_t inOff, uint32_t outOff, uint32_t bytes,
                                 uint32_t outSize = 0U) {
        Sm3dlPicaDisplayTransfer xfer{};
        xfer.InputAddress = kGuestBase + inOff;
        xfer.OutputAddress = kGuestBase + outOff;
        xfer.OutputSize = outSize;
        xfer.TextureCopyBytes = bytes;
        return xfer;
    };
    const auto makeBloomDownsample = [&](uint32_t inOff, uint32_t outOff) {
        Sm3dlPicaDisplayTransfer xfer{};
        xfer.InputAddress = kGuestBase + inOff;
        xfer.OutputAddress = kGuestBase + outOff;
        xfer.InputSize = 256U | (512U << 16U);
        xfer.OutputSize = 256U | (512U << 16U);
        // dontSwizzle (0x20) + 2x2 downscale (scaling = 2 << 24), RGBA8 (fmt 0).
        xfer.Flags = 0x02000020U;
        return xfer;
    };
    const auto makeMemFill = [&](uint32_t targetOff, uint32_t bytes) {
        Sm3dlPicaMemoryFillCommand cmd{};
        cmd.Fills[0].StartAddress = kGuestBase + targetOff;
        cmd.Fills[0].EndAddress = kGuestBase + targetOff + bytes;
        cmd.Fills[0].Value = 0U;
        cmd.Fills[0].Control = 1U;
        return cmd;
    };
    const auto submitViaFrontend = [&](CtrWidescreenFilter& wf, const Sm3dlPicaDrawPacket& pkt,
                                       bool* earlyDropped = nullptr) {
        std::array<uint32_t, 0x300> regs{};
        pkt.Registers.CopyTo(regs);
        const bool dropped = wf.ShouldDropDrawEarly(regs);
        if (earlyDropped != nullptr) {
            *earlyDropped = dropped;
        }
        if (dropped) {
            return true;
        }
        std::string innerErr;
        return wf.SubmitDrawPacket(pkt, &innerErr);
    };
    const auto armInterleaved = [&](CtrWidescreenFilter& wf, Sm3dlNativePicaSubmissionQueue& q) {
        q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
        wf.SetFilterSkipsRightEye(true);
        const auto eye13d = makeDraw(kEye1Off, false, true, false, UINT32_MAX);
        const auto eye23d = makeDraw(kEye2Off, false, true, false, UINT32_MAX);
        const auto lowerDraw = makeDraw(kLowerOff, true, false, true, kStaticTexOff);
        for (int f = 0; f < 2; ++f) {
            Require(wf.SubmitDrawPacket(eye13d, &err), "arm: eye1 draw");
            Require(wf.SubmitDrawPacket(eye23d, &err), "arm: eye2 draw");
            Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, nullptr),
                    "arm: eye1 upper transfer");
            Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye2Off, kLcdOut2Off), nullptr, &err, nullptr),
                    "arm: eye2 upper transfer");
            Require(wf.SubmitDrawPacket(lowerDraw, &err), "arm: lower draw");
            Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, nullptr), "arm: lower transfer");
            (void)q.TakePendingBatch();
        }
        Require(wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe() &&
                    !wf.InterleavedRightEyeColorDirty(),
                "interleaved right-eye skip must arm cleanly after 2 stereo frames");
    };

    // Case (a): Clean depthless Eye-1 scratch reuse of Eye2Color -> raw copy ->
    // Eye 1 samples copy stays ARMED; scratch pass + raw copy run; Eye 2's
    // subsequent MemoryFill + depth-tested 3D pass + raw copy + bloom downsample +
    // depthless post sampling tainted Eye-2 copy + blended HUD + LCD transfer
    // are ALL dropped.
    {
        Sm3dlNativePicaSubmissionQueue q(view, true);
        CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
        armInterleaved(wf, q);

        const auto eye13d = makeDraw(kEye1Off, false, true, false, UINT32_MAX);
        const auto eye1ScratchOpaque = makeDraw(kEye2Off, false, false, false, kTempCopyOff);
        const auto eye1ScratchBlended = makeDraw(kEye2Off, false, false, true, kTempCopyOff);
        const auto eye1PostFromCopy = makeDraw(kEye1Off, false, false, true, kTempCopyOff);
        const auto eye1PostDirectScratch = makeDraw(kEye1Off, false, false, true, kEye2Off);
        const auto eye2BlendedPre3d = makeDraw(kEye2Off, false, false, true, kStaticTexOff);
        const auto eye23d = makeDraw(kEye2Off, false, true, false, UINT32_MAX);
        const auto eye2PostFromTainted = makeDraw(kEye2Off, false, false, false, kBloomMipOff);
        const auto eye2BlendedHud = makeDraw(kEye2Off, false, false, true, kStaticTexOff);
        const auto lowerDraw = makeDraw(kLowerOff, true, false, true, kStaticTexOff);

        // Run two consecutive frames: frame 0 with lower transfer, frame 1
        // without an intervening lower transfer so tainted range clearing on
        // clean Eye-1 copies is exercised across consecutive upper frames too.
        for (int frame = 0; frame < 2; ++frame) {
            const uint64_t droppedBefore = wf.Stats().DroppedRightEyeDraws;
            bool earlyDropped = false;
            bool copySuppressed = false;

            // Eye 1 3D pass + raw copy of Eye 1 to TempCopy.
            Require(submitViaFrontend(wf, eye13d, &earlyDropped) && !earlyDropped,
                    "case(a): Eye 1 3D draw must pass");
            copySuppressed = false;
            Require(wf.SubmitDisplayTransfer(
                        makeRawCopy(kEye1Off, kTempCopyOff, 240U * 400U * 4U, 480U | (32U << 16U)),
                        nullptr, &err, &copySuppressed) &&
                        !copySuppressed,
                    "case(a): Eye 1 raw copy to TempCopy must pass and clear any prior taint");

            // Eye 1 reuses Eye2Color for a 2-draw depthless scratch/bloom pass
            // (unblended draw 1 + blended draw 2). On frame 1, also test that an
            // unblended scratch draw recovers cleanly even if Eye2Color was dirty
            // (e.g. after a memory fill).
            if (frame == 1) {
                Require(wf.SubmitMemoryFill(makeMemFill(kEye2Off, 240U * 400U * 4U), nullptr, &err),
                        "case(a): frame 1 scratch pre-fill");
                Require(wf.InterleavedRightEyeColorDirty(),
                        "case(a): MemoryFill of Eye2Color must mark dirty immediately");
            }
            Require(submitViaFrontend(wf, eye1ScratchOpaque, &earlyDropped) && !earlyDropped,
                    "case(a): clean depthless unblended Eye-1 scratch draw into Eye2Color must pass");
            Require(!wf.InterleavedRightEyeColorDirty(),
                    "case(a): clean Eye-1 scratch draw must clear Eye2Color dirty state");
            Require(submitViaFrontend(wf, eye1ScratchBlended, &earlyDropped) && !earlyDropped,
                    "case(a): second blended depthless draw in clean Eye-1 scratch pass must pass");

            // Eye 1 raw-copies clean scratch Eye2Color -> TempCopy (strided).
            copySuppressed = false;
            Require(wf.SubmitDisplayTransfer(
                        makeRawCopy(kEye2Off, kTempCopyOff, 240U * 400U * 4U, 480U | (32U << 16U)),
                        nullptr, &err, &copySuppressed) &&
                        !copySuppressed,
                    "case(a): raw copy from clean Eye-1 scratch Eye2Color must not be suppressed");

            // Eye 1 samples TempCopy AND clean Eye2Color directly: must stay armed!
            Require(submitViaFrontend(wf, eye1PostFromCopy, &earlyDropped) && !earlyDropped,
                    "case(a): Eye 1 sampling clean scratch raw copy must pass");
            Require(submitViaFrontend(wf, eye1PostDirectScratch, &earlyDropped) && !earlyDropped,
                    "case(a): Eye 1 sampling clean Eye2Color scratch directly must pass");
            Require(wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe(),
                    "case(a): Eye 1 scratch reuse must keep interleaved right-eye skip ARMED");

            // Eye 2 begins: MemoryFill marks dirty -> pre-3D blended draw, depth-tested 3D
            // (both via ShouldDropDrawEarly and direct SubmitDrawPacket), raw copy, bloom
            // downsample, post sampling tainted bloom mip, blended HUD, and LCD transfer
            // must ALL be dropped/suppressed!
            Require(wf.SubmitMemoryFill(makeMemFill(kEye2Off, 240U * 400U * 4U), nullptr, &err),
                    "case(a): Eye 2 MemoryFill");
            Require(wf.InterleavedRightEyeColorDirty(),
                    "case(a): Eye 2 MemoryFill must mark Eye2Color dirty");

            Require(submitViaFrontend(wf, eye2BlendedPre3d, &earlyDropped) && earlyDropped,
                    "case(a): Eye 2 blended depthless draw after MemoryFill must drop early");
            Require(submitViaFrontend(wf, eye23d, &earlyDropped) && earlyDropped,
                    "case(a): Eye 2 depth-tested 3D draw must drop early");
            // Also verify direct SubmitDrawPacket (without ShouldDropDrawEarly) drops identically.
            Require(wf.SubmitDrawPacket(eye23d, &err), "case(a): direct Eye 2 3D draw returns true");
            Require(wf.InterleavedRightEyeColorDirty(),
                    "case(a): Eye 2 3D draws must keep Eye2Color dirty");

            copySuppressed = false;
            Require(wf.SubmitDisplayTransfer(
                        makeRawCopy(kEye2Off, kTempCopyOff, 240U * 400U * 4U, 480U | (32U << 16U)),
                        nullptr, &err, &copySuppressed) &&
                        copySuppressed,
                    "case(a): Eye 2 raw copy from dirty Eye2Color must be suppressed and taint TempCopy");

            copySuppressed = false;
            Require(wf.SubmitDisplayTransfer(makeBloomDownsample(kTempCopyOff, kBloomMipOff),
                                             nullptr, &err, &copySuppressed) &&
                        copySuppressed,
                    "case(a): Eye 2 bloom downsample from tainted TempCopy must be suppressed and taint BloomMip");

            Require(submitViaFrontend(wf, eye2PostFromTainted, &earlyDropped) && earlyDropped,
                    "case(a): Eye 2 unblended depthless post sampling tainted BloomMip must drop");
            Require(submitViaFrontend(wf, eye2BlendedHud, &earlyDropped) && earlyDropped,
                    "case(a): Eye 2 blended HUD draw while dirty must drop");

            // LCD transfers: Eye 1 passes, Eye 2 suppressed and resets dirty flag.
            copySuppressed = false;
            Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, &copySuppressed) &&
                        !copySuppressed,
                    "case(a): Eye 1 LCD upper transfer must pass");
            copySuppressed = false;
            Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye2Off, kLcdOut2Off), nullptr, &err, &copySuppressed) &&
                        copySuppressed,
                    "case(a): Eye 2 LCD upper transfer must be suppressed");
            Require(!wf.InterleavedRightEyeColorDirty(),
                    "case(a): Eye 2 suppressed LCD upper transfer must reset dirty flag for next frame");

            const auto batch = q.TakePendingBatch();
            // Live draws expected: eye13d + eye1ScratchOpaque + eye1ScratchBlended +
            // eye1PostFromCopy + eye1PostDirectScratch = 5 draws.
            Require(batch.Draws.size() == 5U,
                    "case(a): exactly the 5 Eye-1/scratch draws must reach submission queue (0 Eye-2 draws)");
            // Live transfers expected: Eye1->TempCopy + Eye2Scratch->TempCopy + Eye1 LCD = 3 transfers.
            Require(batch.DisplayTransfers.size() == 3U,
                    "case(a): exactly the 3 Eye-1/scratch transfers must reach submission queue (0 Eye-2 transfers)");
            Require(wf.Stats().DroppedRightEyeDraws == droppedBefore + 5U,
                    "case(a): all 5 Eye-2 draws must be accounted in DroppedRightEyeDraws");
            Require(wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe(),
                    "case(a): interleaved right-eye skip must remain ARMED across full stereo frame");

            if (frame == 0) {
                Require(wf.SubmitDrawPacket(lowerDraw, &err), "case(a): lower draw");
                Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, nullptr), "case(a): lower xfer");
                (void)q.TakePendingBatch();
            }
        }
    }

    // Case (b1): True unsafe case - Eye 1 directly samples dirty Eye2Color
    // after Eye 2's 3D pass was skipped -> must disarm immediately.
    {
        Sm3dlNativePicaSubmissionQueue q(view, true);
        CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
        armInterleaved(wf, q);

        const auto eye23d = makeDraw(kEye2Off, false, true, false, UINT32_MAX);
        const auto unsafeSampleEye2 = makeDraw(kEye1Off, false, false, true, kEye2Off);
        bool earlyDropped = false;
        Require(submitViaFrontend(wf, eye23d, &earlyDropped) && earlyDropped,
                "case(b1): Eye 2 3D draw drops and marks Eye2Color dirty");
        Require(wf.InterleavedRightEyeColorDirty() && wf.InterleavedRightEyeSkipArmed(),
                "case(b1): Eye2Color dirty and armed before unsafe sample");
        Require(submitViaFrontend(wf, unsafeSampleEye2, &earlyDropped) && !earlyDropped,
                "case(b1): Eye 1 draw sampling dirty Eye2Color runs");
        Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeSkipUnsafe(),
                "case(b1): sampling dirty Eye2Color must disarm interleaved right-eye skip immediately");
    }

    // Case (b2): True unsafe case - Eye 1 samples tainted copy from dirty Eye2Color
    // -> must disarm immediately.
    {
        Sm3dlNativePicaSubmissionQueue q(view, true);
        CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
        armInterleaved(wf, q);

        const auto eye23d = makeDraw(kEye2Off, false, true, false, UINT32_MAX);
        const auto unsafeSampleCopy = makeDraw(kEye1Off, false, false, true, kTempCopyOff);
        bool earlyDropped = false;
        bool copySuppressed = false;
        Require(submitViaFrontend(wf, eye23d, &earlyDropped) && earlyDropped,
                "case(b2): Eye 2 3D draw drops");
        Require(wf.SubmitDisplayTransfer(makeRawCopy(kEye2Off, kTempCopyOff, 240U * 400U * 4U),
                                         nullptr, &err, &copySuppressed) &&
                    copySuppressed,
                "case(b2): dirty Eye 2 raw copy suppressed and taints TempCopy");
        Require(submitViaFrontend(wf, unsafeSampleCopy, &earlyDropped) && !earlyDropped,
                "case(b2): Eye 1 draw sampling tainted TempCopy runs");
        Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeSkipUnsafe(),
                "case(b2): sampling tainted Eye-2 raw copy must disarm interleaved right-eye skip immediately");
    }

    // Case (c): Standard interleaved stereo without scratch reuse remains
    // completely intact: Eye 2 3D, untextured depthless quad, raw copy, bloom
    // downsample, and LCD transfer are all dropped while Eye 1 + Lower pass.
    {
        Sm3dlNativePicaSubmissionQueue q(view, true);
        CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
        armInterleaved(wf, q);

        const auto eye13d = makeDraw(kEye1Off, false, true, false, UINT32_MAX);
        const auto eye23d = makeDraw(kEye2Off, false, true, false, UINT32_MAX);
        const auto eye2Untextured = makeDraw(kEye2Off, false, false, false, UINT32_MAX);
        const auto eye2Post = makeDraw(kEye2Off, false, false, true, kBloomMipOff);
        const auto lowerDraw = makeDraw(kLowerOff, true, false, true, kStaticTexOff);

        bool earlyDropped = false;
        bool suppressed = false;
        Require(submitViaFrontend(wf, eye13d, &earlyDropped) && !earlyDropped, "case(c): Eye 1 3D");
        Require(submitViaFrontend(wf, eye23d, &earlyDropped) && earlyDropped, "case(c): Eye 2 3D dropped");
        Require(submitViaFrontend(wf, eye2Untextured, &earlyDropped) && earlyDropped,
                "case(c): Eye 2 untextured depthless draw dropped");
        Require(wf.SubmitDisplayTransfer(makeRawCopy(kEye2Off, kTempCopyOff, 240U * 400U * 4U),
                                         nullptr, &err, &suppressed) &&
                    suppressed,
                "case(c): Eye 2 raw copy suppressed");
        Require(wf.SubmitDisplayTransfer(makeBloomDownsample(kTempCopyOff, kBloomMipOff),
                                         nullptr, &err, &suppressed) &&
                    suppressed,
                "case(c): Eye 2 bloom downsample suppressed");
        Require(submitViaFrontend(wf, eye2Post, &earlyDropped) && earlyDropped, "case(c): Eye 2 post dropped");
        Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, &suppressed) &&
                    !suppressed,
                "case(c): Eye 1 LCD passes");
        Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye2Off, kLcdOut2Off), nullptr, &err, &suppressed) &&
                    suppressed,
                "case(c): Eye 2 LCD suppressed");
        Require(submitViaFrontend(wf, lowerDraw, &earlyDropped) && !earlyDropped, "case(c): Lower passes");
        Require(wf.SubmitDisplayTransfer(makeLowerXfer(), nullptr, &err, &suppressed) && !suppressed,
                "case(c): Lower LCD passes");

        const auto batch = q.TakePendingBatch();
        Require(batch.Draws.size() == 2U && batch.DisplayTransfers.size() == 2U &&
                    wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeColorDirty(),
                "case(c): standard interleaved stereo keeps only Eye 1 + Lower and stays ARMED");
    }

    // Wave 6A Test A: Mono-2D unpresented second upper 3D eye + clean Eye-1
    // scratch reuse (ONLY 1 upper LCD transfer per frame, C1 -> LCD_L).
    // Frames 1..3 observe safely -> Frame 3's primary Upper transfer arms C2 ->
    // Frames 4..5 keep Eye-1 scratch (C2 -> S1 -> C1) 100% intact while
    // dropping 100% of Eye-2's 3D draws (C2, D2), raw copy (C2 -> T2), bloom
    // downsample (T2 -> T3), and Eye-2 post pass.
    {
        constexpr uint32_t kDepth2Off = 0x002C0000U;
        constexpr uint32_t kEye1ScratchCopyOff = 0x00340000U;
        constexpr uint32_t kEye2CopyOff = 0x00300000U;
        constexpr uint32_t kEye2BloomOff = 0x00380000U;

        const auto makeDrawWithDepth = [&](uint32_t colorOff, uint32_t depthOff, bool isLower,
                                           bool depthOn, bool blendOn, uint32_t tex0Off) {
            auto pkt = makeDraw(colorOff, isLower, depthOn, blendOn, tex0Off);
            pkt.Registers[0x11CU] = (kPhysicalBase + depthOff) / 8U;
            return pkt;
        };

        Sm3dlNativePicaSubmissionQueue q(view, true);
        q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
        CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
        wf.SetFilterSkipsRightEye(true);

        const auto eye13d = makeDrawWithDepth(kEye1Off, kDepthOff, false, true, false, UINT32_MAX);
        const auto eye1ScratchOpaque = makeDrawWithDepth(kEye2Off, kDepthOff, false, false, false, kStaticTexOff);
        const auto eye1ScratchBlended = makeDrawWithDepth(kEye2Off, kDepthOff, false, false, true, kStaticTexOff);
        const auto eye1PostFromScratch = makeDrawWithDepth(kEye1Off, kDepthOff, false, false, true, kEye1ScratchCopyOff);
        const auto lowerOnSharedC1 = makeDrawWithDepth(kEye1Off, kDepthOff, true, false, true, kStaticTexOff);
        const auto eye23d = makeDrawWithDepth(kEye2Off, kDepth2Off, false, true, false, UINT32_MAX);
        const auto eye2PostFromBloom = makeDrawWithDepth(kEye2Off, kDepth2Off, false, false, false, kEye2BloomOff);
        Sm3dlPicaDisplayTransfer lowerSharedXfer = makeLowerXfer();
        lowerSharedXfer.InputAddress = kGuestBase + kEye1Off;

        for (int frame = 1; frame <= 5; ++frame) {
            const uint64_t droppedBefore = wf.Stats().DroppedRightEyeDraws;
            bool earlyDropped = false;
            bool suppressed = false;

            // 1. Eye 1 3D pass into (C1, D1).
            Require(submitViaFrontend(wf, eye13d, &earlyDropped) && !earlyDropped,
                    "wave6a(A): Eye 1 3D draw must pass");

            // 2. Eye 1 depthless bloom scratch into C2 -> raw copy C2 -> S1 -> sampled back into C1.
            Require(submitViaFrontend(wf, eye1ScratchOpaque, &earlyDropped) && !earlyDropped,
                    "wave6a(A): Eye 1 unblended scratch draw into C2 must pass");
            Require(submitViaFrontend(wf, eye1ScratchBlended, &earlyDropped) && !earlyDropped,
                    "wave6a(A): Eye 1 blended scratch draw into C2 must pass");
            suppressed = false;
            Require(wf.SubmitDisplayTransfer(
                        makeRawCopy(kEye2Off, kEye1ScratchCopyOff, 240U * 400U * 4U, 480U | (32U << 16U)),
                        nullptr, &err, &suppressed) &&
                        !suppressed,
                    "wave6a(A): Eye 1 clean scratch raw copy C2->S1 must not be suppressed");
            Require(submitViaFrontend(wf, eye1PostFromScratch, &earlyDropped) && !earlyDropped,
                    "wave6a(A): Eye 1 sampling clean S1 must pass");

            // 3. Lower pass (240x320 sharing C1) + Lower LCD transfer.
            Require(submitViaFrontend(wf, lowerOnSharedC1, &earlyDropped) && !earlyDropped,
                    "wave6a(A): Lower draw must pass");
            suppressed = false;
            Require(wf.SubmitDisplayTransfer(lowerSharedXfer, nullptr, &err, &suppressed) && !suppressed,
                    "wave6a(A): Lower LCD transfer must pass");

            // 4. Unpresented Eye 2 3D pass: 8 depth-tested draws into (C2, D2 != D1)
            //    + raw copy C2->T2 + bloom downsample T2->T3 + Eye 2 post sampling T3.
            for (int d = 0; d < 8; ++d) {
                Require(submitViaFrontend(wf, eye23d, &earlyDropped), "wave6a(A): Eye 2 3D draw");
                if (frame <= 3) {
                    Require(!earlyDropped, "wave6a(A): observation frames 1..3 must not drop Eye 2 yet");
                } else {
                    Require(earlyDropped, "wave6a(A): armed frames 4..5 must drop all Eye 2 3D draws early");
                }
            }
            suppressed = false;
            Require(wf.SubmitDisplayTransfer(
                        makeRawCopy(kEye2Off, kEye2CopyOff, 240U * 400U * 4U, 480U | (32U << 16U)),
                        nullptr, &err, &suppressed),
                    "wave6a(A): Eye 2 raw copy C2->T2");
            Require(frame <= 3 ? !suppressed : suppressed,
                    "wave6a(A): Eye 2 raw copy C2->T2 must suppress once armed");

            suppressed = false;
            Require(wf.SubmitDisplayTransfer(makeBloomDownsample(kEye2CopyOff, kEye2BloomOff),
                                             nullptr, &err, &suppressed),
                    "wave6a(A): Eye 2 bloom downsample T2->T3");
            Require(frame <= 3 ? !suppressed : suppressed,
                    "wave6a(A): Eye 2 bloom downsample T2->T3 must suppress once armed");

            Require(submitViaFrontend(wf, eye2PostFromBloom, &earlyDropped), "wave6a(A): Eye 2 post draw");
            Require(frame <= 3 ? !earlyDropped : earlyDropped,
                    "wave6a(A): Eye 2 post sampling tainted T3 must drop once armed");

            // 5. ONLY ONE upper LCD transfer (C1 -> LCD_L, NO C2 -> LCD_R!).
            suppressed = false;
            Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, &suppressed) &&
                        !suppressed,
                    "wave6a(A): primary upper LCD transfer C1->LCD_L must pass");

            const auto batch = q.TakePendingBatch();
            if (frame < 3) {
                Require(!wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe() &&
                            wf.InterleavedRightEyeColorPhys() == 0U,
                        "wave6a(A): frames 1..2 stay observing without arming or false-disarming");
            } else if (frame == 3) {
                Require(wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeSkipArmedAtomic() &&
                            !wf.InterleavedRightEyeSkipUnsafe() &&
                            wf.InterleavedRightEyeColorPhys() == kPhysicalBase + kEye2Off &&
                            !wf.InterleavedRightEyeColorDirty(),
                        "wave6a(A): frame 3 primary upper transfer must arm C2 cleanly");
            } else {
                // Armed frames 4..5: exactly 5 live draws (Eye 1 3D, 2x Eye 1 scratch,
                // Eye 1 post, Lower) and 3 live transfers (C2->S1, Lower LCD, Eye 1 LCD).
                // All 9 Eye-2 draws (8x 3D + 1x post) and both Eye-2 transfers dropped!
                Require(batch.Draws.size() == 5U,
                        "wave6a(A): armed mono-2D frame must keep only the 5 Eye-1/scratch/Lower draws");
                Require(batch.DisplayTransfers.size() == 3U,
                        "wave6a(A): armed mono-2D frame must keep only C2->S1, Lower LCD, and Eye 1 LCD");
                Require(wf.Stats().DroppedRightEyeDraws == droppedBefore + 9U &&
                            wf.DroppedRightEyeDrawsAtomic() == wf.Stats().DroppedRightEyeDraws,
                        "wave6a(A): all 9 Eye-2 draws must be accounted in DroppedRightEyeDraws and atomic counter");
                Require(wf.InterleavedRightEyeSkipArmed() && !wf.InterleavedRightEyeSkipUnsafe() &&
                            !wf.InterleavedRightEyeColorDirty(),
                        "wave6a(A): armed mono-2D frame must stay ARMED and reset dirty on Eye 1 upper transfer");
            }
        }

        // Sub-case A2: Eye 1 and Eye 2 share the SAME temp copy address (S1 == T2)
        // AND Eye 1 also overwrites T3 via a clean unblended PICA draw before sampling it.
        // Verifies prior-frame Eye-2 taint clears cleanly in both observation and armed modes.
        {
            Sm3dlNativePicaSubmissionQueue q2(view, true);
            q2.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
            CtrWidescreenFilter wf2(q2, view, 4.0F / 3.0F);
            wf2.SetFilterSkipsRightEye(true);

            const auto eye1PostFromSharedT2 = makeDrawWithDepth(kEye1Off, kDepthOff, false, false, true, kEye2CopyOff);
            const auto eye1CleanDrawIntoT3 = makeDrawWithDepth(kEye2BloomOff, kDepthOff, false, false, false, kStaticTexOff);
            const auto eye1PostFromT3 = makeDrawWithDepth(kEye1Off, kDepthOff, false, false, true, kEye2BloomOff);
            for (int frame = 1; frame <= 5; ++frame) {
                bool earlyDropped = false;
                bool suppressed = false;
                Require(submitViaFrontend(wf2, eye13d, &earlyDropped) && !earlyDropped, "wave6a(A2): eye1 3D");
                Require(submitViaFrontend(wf2, eye1ScratchOpaque, &earlyDropped) && !earlyDropped, "wave6a(A2): scratch");
                Require(wf2.SubmitDisplayTransfer(
                            makeRawCopy(kEye2Off, kEye2CopyOff, 240U * 400U * 4U, 480U | (32U << 16U)),
                            nullptr, &err, &suppressed) && !suppressed,
                        "wave6a(A2): Eye 1 clean raw copy into shared T2 must pass");
                Require(submitViaFrontend(wf2, eye1PostFromSharedT2, &earlyDropped) && !earlyDropped,
                        "wave6a(A2): Eye 1 sampling clean shared T2 must pass");
                Require(submitViaFrontend(wf2, eye1CleanDrawIntoT3, &earlyDropped) && !earlyDropped,
                        "wave6a(A2): Eye 1 clean unblended draw into shared T3 must clear prior taint");
                Require(submitViaFrontend(wf2, eye1PostFromT3, &earlyDropped) && !earlyDropped,
                        "wave6a(A2): Eye 1 sampling freshly-overwritten T3 must pass");
                for (int d = 0; d < 8; ++d) {
                    Require(submitViaFrontend(wf2, eye23d, &earlyDropped), "wave6a(A2): eye2 3D");
                    Require(frame <= 3 ? !earlyDropped : earlyDropped, "wave6a(A2): eye2 3D drop state");
                }
                Require(wf2.SubmitDisplayTransfer(
                            makeRawCopy(kEye2Off, kEye2CopyOff, 240U * 400U * 4U, 480U | (32U << 16U)),
                            nullptr, &err, &suppressed),
                        "wave6a(A2): eye2 copy");
                Require(frame <= 3 ? !suppressed : suppressed, "wave6a(A2): eye2 copy suppression");
                Require(wf2.SubmitDisplayTransfer(makeBloomDownsample(kEye2CopyOff, kEye2BloomOff),
                                                  nullptr, &err, &suppressed),
                        "wave6a(A2): eye2 bloom");
                Require(frame <= 3 ? !suppressed : suppressed, "wave6a(A2): eye2 bloom suppression");
                Require(wf2.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, &suppressed) &&
                            !suppressed,
                        "wave6a(A2): upper LCD");
                (void)q2.TakePendingBatch();
            }
            Require(wf2.InterleavedRightEyeSkipArmed() && !wf2.InterleavedRightEyeSkipUnsafe() &&
                        wf2.Stats().DroppedRightEyeDraws == 16U,
                    "wave6a(A2): shared temp buffer reuse across Eye 1 and Eye 2 must arm and stay armed");
        }
    }

    // Wave 6A Test B: Real sampled offscreen 240x400 3D RTT safety negative
    // tests + non-qualifying candidate guards.
    {
        constexpr uint32_t kDepth2Off = 0x002C0000U;
        constexpr uint32_t kDepth3Off = 0x002E0000U;
        constexpr uint32_t kAltRttOff = 0x00180000U;
        constexpr uint32_t kRttCopyOff = 0x00300000U;
        constexpr uint32_t kRttBloomOff = 0x00380000U;

        const auto makeDrawWithDepth = [&](uint32_t colorOff, uint32_t depthOff, bool isLower,
                                           bool depthOn, bool blendOn, uint32_t tex0Off) {
            auto pkt = makeDraw(colorOff, isLower, depthOn, blendOn, tex0Off);
            pkt.Registers[0x11CU] = (kPhysicalBase + depthOff) / 8U;
            return pkt;
        };

        // B1: Eye 1 directly samples C2 after C2's depth-tested pass -> NEVER arms, marks unsafe!
        {
            Sm3dlNativePicaSubmissionQueue q(view, true);
            q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
            CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
            wf.SetFilterSkipsRightEye(true);

            const auto eye13d = makeDrawWithDepth(kEye1Off, kDepthOff, false, true, false, UINT32_MAX);
            const auto rtt3d = makeDrawWithDepth(kEye2Off, kDepth2Off, false, true, false, UINT32_MAX);
            const auto eye1SamplesC2 = makeDrawWithDepth(kEye1Off, kDepthOff, false, false, true, kEye2Off);
            for (int f = 0; f < 4; ++f) {
                Require(wf.SubmitDrawPacket(eye13d, &err), "wave6a(B1): eye1");
                for (int d = 0; d < 8; ++d) {
                    Require(wf.SubmitDrawPacket(rtt3d, &err), "wave6a(B1): rtt3d");
                }
                Require(wf.SubmitDrawPacket(eye1SamplesC2, &err), "wave6a(B1): eye1 samples C2");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, nullptr),
                        "wave6a(B1): upper xfer");
                (void)q.TakePendingBatch();
            }
            Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeColorPhys() == 0U &&
                        wf.InterleavedRightEyeSkipUnsafe() && wf.Stats().DroppedRightEyeDraws == 0U,
                    "wave6a(B1): real sampled 240x400 3D RTT (direct sample) must NEVER arm and must mark unsafe");
        }

        // B2: Eye 1 samples raw copy + downsampled chain from C2 -> NEVER arms, marks unsafe!
        {
            Sm3dlNativePicaSubmissionQueue q(view, true);
            q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
            CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
            wf.SetFilterSkipsRightEye(true);

            const auto eye13d = makeDrawWithDepth(kEye1Off, kDepthOff, false, true, false, UINT32_MAX);
            const auto rtt3d = makeDrawWithDepth(kEye2Off, kDepth2Off, false, true, false, UINT32_MAX);
            const auto eye1SamplesT3 = makeDrawWithDepth(kEye1Off, kDepthOff, false, false, true, kRttBloomOff);
            for (int f = 0; f < 4; ++f) {
                Require(wf.SubmitDrawPacket(eye13d, &err), "wave6a(B2): eye1");
                for (int d = 0; d < 8; ++d) {
                    Require(wf.SubmitDrawPacket(rtt3d, &err), "wave6a(B2): rtt3d");
                }
                Require(wf.SubmitDisplayTransfer(makeRawCopy(kEye2Off, kRttCopyOff, 240U * 400U * 4U),
                                                 nullptr, &err, nullptr),
                        "wave6a(B2): C2->T2");
                Require(wf.SubmitDisplayTransfer(makeBloomDownsample(kRttCopyOff, kRttBloomOff),
                                                 nullptr, &err, nullptr),
                        "wave6a(B2): T2->T3");
                Require(wf.SubmitDrawPacket(eye1SamplesT3, &err), "wave6a(B2): eye1 samples T3");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, nullptr),
                        "wave6a(B2): upper xfer");
                (void)q.TakePendingBatch();
            }
            Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeColorPhys() == 0U &&
                        wf.InterleavedRightEyeSkipUnsafe() && wf.Stats().DroppedRightEyeDraws == 0U,
                    "wave6a(B2): real sampled 240x400 3D RTT (via copy/downsample) must NEVER arm and must mark unsafe");
        }

        // B3: 1-frame delayed RTT sample (Frame 1 renders C2->T2, Frame 2 samples T2 before overwrite) -> NEVER arms!
        {
            Sm3dlNativePicaSubmissionQueue q(view, true);
            q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
            CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
            wf.SetFilterSkipsRightEye(true);

            const auto eye13d = makeDrawWithDepth(kEye1Off, kDepthOff, false, true, false, UINT32_MAX);
            const auto rtt3d = makeDrawWithDepth(kEye2Off, kDepth2Off, false, true, false, UINT32_MAX);
            const auto eye1SamplesT2 = makeDrawWithDepth(kEye1Off, kDepthOff, false, false, true, kRttCopyOff);
            for (int f = 0; f < 4; ++f) {
                if (f > 0) {
                    Require(wf.SubmitDrawPacket(eye1SamplesT2, &err), "wave6a(B3): delayed sample of T2");
                }
                Require(wf.SubmitDrawPacket(eye13d, &err), "wave6a(B3): eye1");
                for (int d = 0; d < 8; ++d) {
                    Require(wf.SubmitDrawPacket(rtt3d, &err), "wave6a(B3): rtt3d");
                }
                Require(wf.SubmitDisplayTransfer(makeRawCopy(kEye2Off, kRttCopyOff, 240U * 400U * 4U),
                                                 nullptr, &err, nullptr),
                        "wave6a(B3): C2->T2");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, nullptr),
                        "wave6a(B3): upper xfer");
                (void)q.TakePendingBatch();
            }
            Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeColorPhys() == 0U &&
                        wf.InterleavedRightEyeSkipUnsafe() && wf.Stats().DroppedRightEyeDraws == 0U,
                    "wave6a(B3): 1-frame-delayed RTT sample must NEVER arm and must mark unsafe");
        }

        // B4: Ambiguous (two distinct unpresented 240x400 3D targets in same frame) or < 8 depth draws -> NEVER arms!
        {
            Sm3dlNativePicaSubmissionQueue q(view, true);
            q.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
            CtrWidescreenFilter wf(q, view, 4.0F / 3.0F);
            wf.SetFilterSkipsRightEye(true);

            const auto eye13d = makeDrawWithDepth(kEye1Off, kDepthOff, false, true, false, UINT32_MAX);
            const auto candA = makeDrawWithDepth(kEye2Off, kDepth2Off, false, true, false, UINT32_MAX);
            const auto candB = makeDrawWithDepth(kAltRttOff, kDepth3Off, false, true, false, UINT32_MAX);
            for (int f = 0; f < 4; ++f) {
                Require(wf.SubmitDrawPacket(eye13d, &err), "wave6a(B4): eye1");
                for (int d = 0; d < 8; ++d) Require(wf.SubmitDrawPacket(candA, &err), "wave6a(B4): candA");
                for (int d = 0; d < 8; ++d) Require(wf.SubmitDrawPacket(candB, &err), "wave6a(B4): candB");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, nullptr),
                        "wave6a(B4): upper xfer");
                (void)q.TakePendingBatch();
            }
            Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeColorPhys() == 0U,
                    "wave6a(B4): ambiguous dual unpresented candidates must NEVER arm");

            // Too few depth draws (< 8): must not arm.
            for (int f = 0; f < 4; ++f) {
                Require(wf.SubmitDrawPacket(eye13d, &err), "wave6a(B4-few): eye1");
                for (int d = 0; d < 7; ++d) Require(wf.SubmitDrawPacket(candA, &err), "wave6a(B4-few): candA");
                Require(wf.SubmitDisplayTransfer(makeUpperXfer(kEye1Off, kLcdOut1Off), nullptr, &err, nullptr),
                        "wave6a(B4-few): upper xfer");
                (void)q.TakePendingBatch();
            }
            Require(!wf.InterleavedRightEyeSkipArmed() && wf.InterleavedRightEyeColorPhys() == 0U,
                    "wave6a(B4-few): fewer than 8 depth-tested draws must NEVER arm");
        }
    }
}
} // namespace

int main() {
    const auto noScan = [](uint32_t) { return 0U; };

    // The usual address: found without a scan, the two bits set once.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        CtrRightEyeSkip skip;
        unsigned scans = 0;
        const auto countingScan = [&](uint32_t) {
            ++scans;
            return 0U;
        };
        skip.Update(memory, 1, true, countingScan);
        Require(RightFlags(memory) == 3U && memory.Writes == 1U && scans == 0U, "the right list is not switched off");
        Require(skip.GetStats().Skipping && skip.GetStats().Director == kDirector, "the state is not reported");
        skip.Update(memory, 2, true, countingScan);
        Require(memory.Writes == 1U, "an unchanged flag is written again");
        // The game clears it (a new scene): set again.
        memory.Words[kDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
        skip.Update(memory, 3, true, countingScan);
        Require(RightFlags(memory) == 3U, "the flag is not set again");
        // Turned off (the title's sway, the comparison cycle): put back.
        skip.Update(memory, 4, false, countingScan);
        Require(RightFlags(memory) == 0U && !skip.GetStats().Skipping, "the flag is not put back");
        // Left and lower lists untouched throughout.
        Require(memory.Words.at(kDirector + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset) == 0U &&
                    memory.Words.at(kDirector + CtrRightEyeSkip::kLowerListOffset + CtrRightEyeSkip::kListFlagsOffset) == 0U,
                "another list was written");
    }

    // Never asked to skip: nothing is looked for or written.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        CtrRightEyeSkip skip;
        skip.Update(memory, 1, false, noScan);
        Require(memory.Writes == 0U && skip.GetStats().Framework == 0U, "work without a request");
    }

    // Another address: found by the scan, which is not repeated every frame.
    {
        constexpr uint32_t kElsewhere = 0x15A00000U;
        FakeMemory memory = Game(kElsewhere);
        CtrRightEyeSkip skip;
        unsigned scans = 0;
        bool present = false;
        const auto scan = [&](uint32_t word) {
            ++scans;
            return present && word == CtrRightEyeSkip::kFrameworkVtable ? kElsewhere : 0U;
        };
        skip.Update(memory, 1, true, scan);
        skip.Update(memory, 2, true, scan);
        Require(scans == 1U && memory.Writes == 0U, "a failed scan is repeated at once");
        present = true;
        skip.Update(memory, 1U + CtrRightEyeSkip::kFramesBetweenScans, true, scan);
        Require(scans == 2U && RightFlags(memory) == 3U, "the object is not found by the later scan");
    }

    // Another build of the game: nothing is written.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        memory.Words[0x001CF4C4U] = 0xEB000000U;
        CtrRightEyeSkip skip;
        skip.Update(memory, 1, true, noScan);
        Require(memory.Writes == 0U && !skip.GetStats().SignatureMatches, "written into another build");
    }

    // A list that must draw has a skip bit, or a list has unknown bits: not
    // the layout this was read from.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        memory.Words[kDirector + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset] = 1U;
        CtrRightEyeSkip skip;
        skip.Update(memory, 1, true, noScan);
        Require(memory.Writes == 0U, "written although the left list is off");
        FakeMemory other = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        other.Words[kDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0x12345678U;
        CtrRightEyeSkip second;
        second.Update(other, 1, true, noScan);
        Require(other.Writes == 0U, "written over a value that is no flags word");
    }

    // A director pointer outside the title's heaps: nothing is written.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        memory.Words[CtrRightEyeSkip::kUsualFrameworkAddress + CtrRightEyeSkip::kDirectorOffset] = 0x00000010U;
        CtrRightEyeSkip skip;
        skip.Update(memory, 1, true, noScan);
        Require(memory.Writes == 0U && skip.GetStats().Framework == 0U, "written through a bad pointer");
    }

    // Savestate loaded with skip bits already set in guest memory while skip is
    // off in this session (Writes == 0): NoteStateRestored clears them back.
    {
        FakeMemory saved = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        saved.Words[kDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 3U;
        CtrRightEyeSkip skip;
        skip.NoteStateRestored();
        skip.Update(saved, 250, false, noScan);
        Require(RightFlags(saved) == 0U && saved.Writes == 1U && !skip.GetStats().Skipping,
                "restored skip bits were left behind when skip is off");
        skip.Update(saved, 251, false, noScan);
        Require(saved.Writes == 1U, "restored undo checked or wrote twice");
    }

    // Frame counter jumping backwards (savestate rewind) resets scan cooldown
    // and stale cached framework address.
    {
        constexpr uint32_t kOldPlace = 0x15A00000U;
        constexpr uint32_t kNewPlace = 0x15B00000U;
        FakeMemory memory = Game(kOldPlace);
        CtrRightEyeSkip skip;
        skip.Update(memory, 5000, true, [&](uint32_t) { return kOldPlace; });
        Require(RightFlags(memory) == 3U && skip.GetStats().Framework == kOldPlace, "initial skip");

        FakeMemory rewound = Game(kNewPlace);
        unsigned scans = 0;
        skip.Update(rewound, 10, true, [&](uint32_t) {
            ++scans;
            return kNewPlace;
        });
        Require(scans == 1U && RightFlags(rewound) == 3U && skip.GetStats().Framework == kNewPlace,
                "backwards frame did not reset scan cooldown and stale framework");
    }

    // False-positive vtable words earlier in memory (null/bad director or bad
    // list flags) are rejected by LooksLikeFramework and never wedge Framework.
    {
        constexpr uint32_t kFalseVtable1 = 0x14001000U;
        constexpr uint32_t kFalseVtable2 = 0x14002000U;
        constexpr uint32_t kBadDirector = 0x14003000U;
        constexpr uint32_t kRealFramework = 0x15A00000U;
        FakeMemory memory = Game(kRealFramework);
        // Candidate 1: matching vtable word, null director.
        memory.Words[kFalseVtable1] = CtrRightEyeSkip::kFrameworkVtable;
        memory.Words[kFalseVtable1 + CtrRightEyeSkip::kDirectorOffset] = 0U;
        // Candidate 2: matching vtable word, aligned heap director, garbage list flags.
        memory.Words[kFalseVtable2] = CtrRightEyeSkip::kFrameworkVtable;
        memory.Words[kFalseVtable2 + CtrRightEyeSkip::kDirectorOffset] = kBadDirector;
        memory.Words[kBadDirector + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0x999U;
        memory.Words[kBadDirector + CtrRightEyeSkip::kLowerListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
        memory.Words[kBadDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;

        Require(!CtrRightEyeSkip::LooksLikeFramework(memory, kFalseVtable1) &&
                    !CtrRightEyeSkip::LooksLikeFramework(memory, kFalseVtable2) &&
                    CtrRightEyeSkip::LooksLikeFramework(memory, kRealFramework),
                "LooksLikeFramework accepted a false positive or rejected a valid framework");

        CtrRightEyeSkip skip;
        // Even if a naive caller returned kFalseVtable1 on scan 1, Framework is
        // cleared so a later scan finds kRealFramework instead of wedging.
        bool returnReal = false;
        skip.Update(memory, 1, true, [&](uint32_t) { return returnReal ? kRealFramework : kFalseVtable1; });
        Require(skip.GetStats().Framework == 0U && RightFlags(memory) == 0U,
                "false-positive scan hit wedged Framework");
        returnReal = true;
        skip.Update(memory, 1U + CtrRightEyeSkip::kFramesBetweenScans, true,
                    [&](uint32_t) { return kRealFramework; });
        Require(skip.GetStats().Framework == kRealFramework && RightFlags(memory) == 3U,
                "real framework not found after false-positive scan hit");
    }

    // North America v0.3.0: its own signature (the same words 8 bytes lower)
    // switches the list off; half of one build and half of the other does not.
    {
        const auto build = [](const CtrRightEyeSkip::Signature& signature) {
            FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
            for (const auto& [address, word] : CtrRightEyeSkip::kSignature) memory.Words.erase(address);
            for (const auto& [address, word] : signature) memory.Words[address] = word;
            return memory;
        };
        const auto& us = CtrRightEyeSkip::kSignatures[1];
        for (size_t i = 0; i < us.size(); ++i) {
            Require(us[i][1] == CtrRightEyeSkip::kSignature[i][1] &&
                        us[i][0] + 8U == CtrRightEyeSkip::kSignature[i][0],
                    "the North America signature is not Europe's 8 bytes lower");
        }
        FakeMemory american = build(us);
        CtrRightEyeSkip skip;
        skip.Update(american, 1, true, noScan);
        Require(skip.GetStats().SignatureMatches && RightFlags(american) == 3U,
                "the North America build is not switched off");

        CtrRightEyeSkip::Signature mixed = CtrRightEyeSkip::kSignature;
        mixed[2] = us[2];
        mixed[3] = us[3];
        FakeMemory neither = build(mixed);
        CtrRightEyeSkip other;
        other.Update(neither, 1, true, noScan);
        Require(!other.GetStats().SignatureMatches && neither.Writes == 0U,
                "written into a build that matches neither signature");

        // Korea / Taiwan: uses its own signature and framework vtable (0x003D595C).
        const auto& krTw = CtrRightEyeSkip::kSignatures[2];
        FakeMemory korean = build(krTw);
        korean.Words[CtrRightEyeSkip::kUsualFrameworkAddress] = CtrRightEyeSkip::kFrameworkVtables[2];
        CtrRightEyeSkip krSkip;
        uint32_t scannedVtable = 0U;
        krSkip.Update(korean, 1, true, [&](uint32_t vt) {
            scannedVtable = vt;
            return 0U;
        });
        Require(krSkip.GetStats().SignatureMatches && scannedVtable == 0U && RightFlags(korean) == 3U,
                "Korea/Taiwan build was not switched off using its matched framework vtable");
    }

    // Generic sead::DualScreenMethodTreeMgr discovery (any CTR sead title without
    // a hardcoded build signature): validates vtable + all four static node name
    // pointers, skips right-eye draws, re-applies if cleared, and restores cleanly.
    {
        constexpr uint32_t kSeadDirector = 0x16201000U;
        constexpr uint32_t kSeadVtable = 0x004D1234U;
        const CtrRightEyeSkip::SeadMethodTreeNames names{
            0x00501000U, // sead::TopRootDraw
            0x00501020U, // sead::BtmRootDraw
            0x00501040U, // sead::RightRootDraw
            0x00501060U, // sead::RightSysDraw
        };
        const auto makeSeadMemory = [&](uint32_t director) {
            FakeMemory memory;
            memory.Words[director] = kSeadVtable;
            memory.Words[director + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                names.TopRootDraw;
            memory.Words[director + CtrRightEyeSkip::kLowerListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                names.BtmRootDraw;
            memory.Words[director + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                names.RightRootDraw;
            memory.Words[director + CtrRightEyeSkip::kRightSysListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                names.RightSysDraw;
            memory.Words[director + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
            memory.Words[director + CtrRightEyeSkip::kLowerListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
            memory.Words[director + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
            return memory;
        };

        FakeMemory memory = makeSeadMemory(kSeadDirector);
        Require(CtrRightEyeSkip::LooksLikeSeadDirector(memory, kSeadDirector, names),
                "LooksLikeSeadDirector rejected a valid sead director");

        // False-positive rejection: bad vtable, wrong RightSysDraw pointer, or nonzero top flags.
        {
            FakeMemory badVt = makeSeadMemory(kSeadDirector);
            badVt.Words[kSeadDirector] = 0x14000000U;
            Require(!CtrRightEyeSkip::LooksLikeSeadDirector(badVt, kSeadDirector, names),
                    "LooksLikeSeadDirector accepted a heap vtable");

            FakeMemory badSys = makeSeadMemory(kSeadDirector);
            badSys.Words[kSeadDirector + CtrRightEyeSkip::kRightSysListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                0x00509999U;
            Require(!CtrRightEyeSkip::LooksLikeSeadDirector(badSys, kSeadDirector, names),
                    "LooksLikeSeadDirector accepted a mismatched RightSysDraw pointer");

            FakeMemory badFlags = makeSeadMemory(kSeadDirector);
            badFlags.Words[kSeadDirector + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset] = 1U;
            Require(!CtrRightEyeSkip::LooksLikeSeadDirector(badFlags, kSeadDirector, names),
                    "LooksLikeSeadDirector accepted nonzero TopRootDraw skip bits");
        }

        CtrRightEyeSkip skip;
        skip.SetSeadMethodTreeNames(names);
        unsigned scans = 0U;
        uint32_t scannedWord = 0U;
        const auto scan = [&](uint32_t word) {
            ++scans;
            scannedWord = word;
            return word == names.RightRootDraw ? kSeadDirector : 0U;
        };
        const auto seadRightFlags = [&]() {
            return memory.Words.at(kSeadDirector + CtrRightEyeSkip::kRightListOffset +
                                   CtrRightEyeSkip::kListFlagsOffset);
        };
        skip.Update(memory, 1, true, scan);
        Require(skip.UsingSeadDirect() && skip.GetStats().SignatureMatches && skip.GetStats().Skipping &&
                    skip.GetStats().Director == kSeadDirector && scans == 1U &&
                    scannedWord == names.RightRootDraw && seadRightFlags() == 3U && memory.Writes == 1U,
                "generic sead director was not found and skipped");

        // Steady frame: no extra scan or write.
        skip.Update(memory, 2, true, scan);
        Require(scans == 1U && memory.Writes == 1U, "generic sead path rescanned or rewrote unchanged flags");

        // Scene reset clears flags: re-applied without rescanning.
        memory.Words[kSeadDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
        skip.Update(memory, 3, true, scan);
        Require(scans == 1U && seadRightFlags() == 3U && memory.Writes == 2U,
                "generic sead path did not re-apply cleared right-eye flags");

        // Turn skip off: restores original flags cleanly.
        skip.Update(memory, 4, false, scan);
        Require(seadRightFlags() == 0U && !skip.GetStats().Skipping && memory.Writes == 3U,
                "generic sead path did not restore right-eye flags");

        // Savestate load with skip bits already set while skip is off clears them.
        FakeMemory restored = makeSeadMemory(kSeadDirector);
        restored.Words[kSeadDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 3U;
        CtrRightEyeSkip restoredSkip;
        restoredSkip.SetSeadMethodTreeNames(names);
        restoredSkip.NoteStateRestored();
        restoredSkip.Update(restored, 50, false, scan);
        Require(restored.Words.at(kSeadDirector + CtrRightEyeSkip::kRightListOffset +
                                  CtrRightEyeSkip::kListFlagsOffset) == 0U &&
                    restored.Writes == 1U && !restoredSkip.GetStats().Skipping,
                "generic sead path did not undo restored skip bits when skip is off");
    }

    TestInterleavedRightEyeFilterSkip();

    if (gFailures == 0) std::printf("ctr_right_eye_skip_tests: all passed\n");
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
