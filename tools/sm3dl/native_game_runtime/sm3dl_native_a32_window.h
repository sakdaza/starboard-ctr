#pragma once

struct Sm3dlNativeGameLaunch;

void RunSm3dlNativeA32Window(const Sm3dlNativeGameLaunch& launch);

namespace Sm3dlNativeGame {
void ShutdownSwitchBootStatusWriter() noexcept;
} // namespace Sm3dlNativeGame
