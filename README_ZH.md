# weightsweep

[English](README.md) | **简体中文**

[![CI](https://github.com/haonan-ai/weightsweep/actions/workflows/ci.yml/badge.svg)](https://github.com/haonan-ai/weightsweep/actions/workflows/ci.yml)
[![Release](https://github.com/haonan-ai/weightsweep/actions/workflows/release.yml/badge.svg)](https://github.com/haonan-ai/weightsweep/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org)

**零第三方依赖、跨生态本地大模型（AI/ML）与全栈研发缓存语义审计、硬链接真实物理空间核算及安全回收 CLI 工具。**

`weightsweep` 专为 **Linux 工作站、无头 SSH 主机、macOS 与 Windows** 设计，统一覆盖 **30+ 生态的两大核心存储柱**：
- **AI/ML 模型权重与运行时缓存**：HuggingFace Hub & Xet、Ollama、LM Studio、llama.cpp、ComfyUI、PyTorch / vLLM / SGLang / Triton / CUDA JIT / CuPy / Numba / JAX / KaggleHub / MLX；
- **全栈研发与包管理缓存**：Conda / Mamba（含新版 `pkgs/https/` 镜像嵌套目录）、`uv`、`pip`、Poetry、npm / pnpm / Bun / Deno、Go、Cargo、`mise`、Gradle / Maven、Playwright 等。

一键揪出**孤立权重块（orphan blobs）、中断下载分片、跨工具重复大模型（支持至 64 GB），以及剔除硬链接假象后的真实可释放物理磁盘空间**（支持 `--markdown`、`--json` 与零外链离线 `--html` 报告）。

---

## 为什么需要 `weightsweep`？

在本地或 GPU 服务器上跑大模型与深度学习实验，往往几个月就会莫名爆满 **50–500 GB** 磁盘，而直接 `rm -rf` 或使用普通清理工具经常踩中三大深坑：

1. **内容寻址仓库的“隐形孤儿块”越积越多**：
   - **Ollama** 删除或更新模型后常在 `~/.ollama/models/blobs/` 残留数十 GB 无 manifest 引用的孤立分片（参见 [ollama#18595](https://github.com/ollama/ollama/issues/18595) 实测 21 GB 孤儿块无法自动 GC）。
   - **HuggingFace Hub** 经常残留 `.incomplete` 断点文件、损坏快照软链、过时旧 revision，以及对 `cache ls` 隐身的孤立 blob（参见 [huggingface_hub#5145](https://github.com/huggingface/huggingface_hub/issues/5145)）。
2. **硬链接“虚假释放空间”与 `uv` 软链删崩虚拟环境陷阱**：
   - `uv`（`~/.cache/uv/archive-v0`）与 `conda/miniforge`（`~/miniforge3/pkgs`）默认把缓存文件通过 **POSIX 硬链接（`st_nlink > 1`）** 映射进活跃的 `.venv` 和 `conda/envs/*`。普通工具按 `du` 大小宣称“能释放 50 GB”，删完发现 `df -h` **一字节都没腾出来**（因为活跃虚拟环境仍持有同一个 inode）；而一旦开启了 `uv` 的 `link-mode = "symlink"`，盲删缓存更会**直接毁掉现有虚拟环境**。
   - `weightsweep` 基于 `(st_dev, st_ino, st_nlink)` 精确解算物理块引用计数，严格区分 **真实可释放物理空间（True Physical Reclaimable）** 与 **活跃环境硬链接共享体积（HL-Shared）**，并自动识别 `uv` symlink 模式予以保护。
3. **跨工具重复存储几十 GB 相同权重 + 缺少无头服务器安全回滚机制**：
   - 利用零额外磁盘读取的 LFS/Ollama 文件名哈希索引与按体积门控校验，秒级抓出 HuggingFace、Ollama、LM Studio 之间完全相同的 **SHA-256 权重副本**及同家族多量化冗余（`Q4_K_M` / `Q8_0` / `FP16`）。
   - **纯 Python 3.10+ 标准库（零依赖）**、默认严格 **Dry-Run 预览**、自动扫描 `/proc/*/fd` 与 `mmap` 跳过正在运行推理进程的模型、支持 `keep.toml` 白名单、`--max-size` LRU 磁盘预算淘汰，以及带 SHA-256 完整性校验的 `--quarantine` 隔离与 `weightsweep restore` 一键无损恢复。

---

## 30 秒快速上手（≤ 3 条命令）

### 方式一：通过 `uvx` 或 `pip` 直接运行

```bash
# 1. 在隔离临时目录体验内置多生态沙盒 Demo（完全不触碰你的真实家目录）
uvx weightsweep demo --dir ./ws-demo --html ./ws-demo/report.html

# 2. 对本机执行纯只读体检并导出单文件离线 HTML 审计面板
uvx weightsweep audit --html ./storage-audit.html

# 3. 预览零风险清理清单（默认 Dry-Run），确认后启用隔离区安全执行
uvx weightsweep clean --safe-only
uvx weightsweep clean --safe-only --quarantine --apply
```

### 方式二：单文件可执行包 `weightsweep.pyz`（约 46 KB，适合无外网/受限 GPU 服务器）

```bash
curl -fsSLO https://github.com/haonan-ai/weightsweep/releases/latest/download/weightsweep.pyz
python3 weightsweep.pyz audit
```

---

## 核心命令速查

| 命令 | 说明 |
| :--- | :--- |
| `weightsweep scan [--target hf,ollama,...] [--markdown] [--json] [--html report.html]` | 全局汇总各生态缓存的逻辑大小、真实物理占用、硬链接共享大小及零风险/最大可回收物理空间。 |
| `weightsweep audit [--warn-over 200G] [--fail-on-findings]` | 深度检测孤立 blob、中断分片、损坏软链、跨工具重复权重与磁盘预算超限告警（超限返回退出码 `2`，便于接入 cron/CI）。 |
| `weightsweep clean [--safe-only]` | **默认 Dry-Run 零副作用预览**：仅筛选零风险垃圾（孤儿 blob、`.incomplete`、`*-partial`、损坏软链、过时 HF 快照、残留 `uv/.tmp*` 与 `.conda`/`.tar.bz2` 压缩包）。 |
| `weightsweep clean --max-size 80G --keep "llama3.1*" --apply` | **两阶段确定性 LRU 磁盘预算清理**：先清零风险垃圾，再按最久未使用顺序淘汰旧缓存直至物理占用 `<= 80 GiB`，自动跳过活跃进程锁与白名单模型。 |
| `weightsweep clean --older-than 30d --quarantine --apply` | 将超过 30 天未更新的缓存移入带 SHA-256 清单的隔离区，随时可反悔。 |
| `weightsweep restore [latest\|RUN_ID] [--list]` | 逐文件校验 SHA-256 完整性后，将隔离区快照原子级恢复至原始路径与时间戳。 |
| `weightsweep keep {list,add,remove} [PATTERN]` | 管理 `~/.config/weightsweep/keep.toml` 持久化保护白名单。 |

---

## 真实工作站实测基准（Ubuntu 24.04 + NVMe SSD）

1. **52.6 GB / 3,458 个缓存项只读全量扫描（`v0.2.0`）**：
   - **总耗时**：**`2.05 秒`**（含 `/proc` 活跃进程句柄扫描、Triton/CUDA/TorchInductor JIT 缓存扫描、Conda `pkgs/https/` 镜像嵌套目录解包、`uv` `.dist-info` 包名解析与全局硬链接去重）。
   - **真实空间洞察**：在 `52.6 GB` 物理缓存（`uv` `27.2 GB` + `conda` `20.5 GB` + `pip` `4.0 GB` + `JIT` `699.6 MB`）中，精准识别出 **`27.7 GB` 仍被活跃虚拟环境硬链接引用（删除仅释放 0 字节）**，实际最大物理可释放 **`24.9 GB`**，其中 **`4.2 GB` 为零风险残留**（含 `868` 个 `.conda` 遗留压缩包 `3.0 GB`、`1.1 GB` repodata 缓存、`8` 个 `uv/.tmp*` 崩溃残留临时目录等）。
2. **522.3 MB 多生态隔离沙盒读写与回滚端到端实测**：
   - 全量语义扫描 + 跨生态 SHA-256 重复模型检测：**`2.7 ms`**
   - 生成零外链严格 CSP 离线 HTML 报告（`44.9 KB`）：**`0.3 ms`**
   - `--safe-only --quarantine --apply` 安全隔离 `240.0 MB` + `restore latest` SHA-256 校验无损回滚：**`103.5 ms` / `100.6 ms`**
   - `--max-size 200M --apply` LRU 预算淘汰（精确释放 `362.3 MB`，剩余 `160.0 MB` 与二次扫描字节级完全一致）：**`16.2 ms`**

---

## 开源协议

基于 [MIT License](LICENSE) 开源发布。
