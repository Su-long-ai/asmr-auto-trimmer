# v0.7.1 — Installer UX hotfix

This is a launcher/setup hotfix. The v0.7.0 Boundary Refiner audio decision pipeline is unchanged.

- “检查环境” is now check-only: no network, no download, no installation.
- Added a separate “安装 / 更新环境” action.
- Added “暂停安装 / 继续安装 / 取消”.
- Pause stops the active install process tree and retains reusable caches.
- Large direct downloads use resumable .part files with curl -C -.
- uv and HuggingFace caches remain reusable after pause/cancel.
- Existing %LOCALAPPDATA%/ASMR-Auto-Trimmer/0.7.0 installs are reused in-place when upgrading.
- “开始处理” no longer silently triggers installation.
- Full v0.7.0 Boundary Refiner model/policy remains unchanged.
