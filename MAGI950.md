# MAGI-2-Preview 单卡 FFN 性能测试

在 Linux 950PR 机器上准备兼容的驱动和固件、CANN Toolkit（上游使用 9.2.1，包含 bisheng、AscendC、ACL）、Git、Bash、CMake 3.20+、Make、C++17 编译器。原算子目标为 dav-3510，950PR 兼容性和耗时需上机验证。建议预留 8 GiB 可用设备内存。无需 PyTorch、模型文件或视频。

```bash
git clone -b magi950 https://github.com/iSoyabean/DeepEP-MAGI950.git
cd DeepEP-MAGI950
bash test_magi950.sh 0 32400
```

默认从 /usr/local/Ascend/cann/set_env.sh 加载环境。自定义安装可先 export CANN_ENV=/path/to/set_env.sh。首次构建自动拉取仓库指定的 third-party/catlass 子模块，离线可 export CATLASS_ROOT=/path/to/catlass，使用提交 2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1。

- bash build_magi950.sh 单独编译并跑 CPU 参考测试。JOBS 默认 4。
- bash build_magi950.sh check 检查已有依赖并配置 CMake。
- bash build_magi950.sh cpu 只跑 CPU 参考测试，无需 CANN。
- bash test_magi950.sh 0 split 只测 Shared 32400。full 只测 129600。默认 all 覆盖两种。
- SKIP_BUILD=1 bash test_magi950.sh 0 复用已有编译产物。

用法为 `bash test_magi950.sh [device] [tokens] [all|split|full]`。tokens 是单卡逻辑序列长度 T，不含 Head 和 Top-K。省略时沿用全局 518400、SP4 × HP4 对应的单卡 T=129600。第一次更新后正常运行一次以重编 benchmark，之后可用 SKIP_BUILD=1 切换长度。

例如 `bash test_magi950.sh 0 32400` 测试原长度的四分之一，3 个本地 Head，D=256，共 97200 行，Top-6 后 583200 行。split 的共享分支为 T/4=8100，要求 T 能被 4 整除。full 的共享分支为 T=32400。两者均打印 Avg、P50 和 P90（毫秒）。

每头独立 256 个专家，合并为 768 个，全局 ID 按 Head 偏移。Top-6 不重复，权重和 4.9。SwiGLU7，中间维 1280。Routed MXFP4，Shared MXFP8 两路宽 3072。split 假设 Shared 在 HP 重排前切分，full 假设 HP 内重复计算。

每种规模分别跑均衡、随机路由，固定合成输入和权重。每组预热 5 次、ACL Event 计时 30 次。只测单卡融合算子，排除跨卡通信、路由器打分、数据生成与拷贝。CPU 参考测试不验证大形状 NPU 输出。结果保存在 build/magi950/results-*/ 下的 summary.csv、环境信息和逐组日志。耗时单位为毫秒。

## 单卡逐核 Profile

需要 CANN 的 `msprof`、`msprof op` 和 Python 3.8+（含标准库 sqlite3）。建议独占一张卡。

```bash
# 已有支持 --magi-tokens 的 benchmark 时，无需重新编译
SKIP_BUILD=1 bash profile_magi950.sh 0 32400 split

# 首次编译或要比较两种 Shared 切分方式时
bash profile_magi950.sh 0 32400 all
```

参数沿用 test_magi950.sh。split 在 T=32400 时共享分支为 8100，full 为 32400。每种规模都测均衡和随机路由。每个用例独立执行三次，使用相同的合成数据和路由种子。

1. 普通计时预热 5 次，测 30 次。用 `baseline_ms` 的 avg、p50、p90 对比时延。
2. `msprof op --aic-metrics=PipeUtilization --launch-skip-before-match=5 --launch-count=1` 采集单个 FFN。专用 benchmark 只启动该算子。采集工具可能重放该次调用。脚本保留完整 OPPROF 目录，解析 PipeUtilization CSV 并核对可用的 OpBasicInfo。
3. 普通 msprof 另跑一次 task-based 采集，保留 PROF 目录和官方 msprof_*.db。若没有自动生成 DB，脚本再执行 msprof --export=on --type=db。以只读方式查询 TASK、COMPUTE_TASK_INFO 和 STRING_IDS，记录匹配的 FFN 任务，包括预热。它们和步骤 2 来自不同进程，不能按时间戳或任务 ID 直接对应。

结果在 `build/magi950/results-*/`。每个 profile-<切分>-<路由> 文件夹都保留以下内容。

- `op/` 下的 OPPROF 原始结果包括 dump、CSV 和工具生成的 visualize_data.bin 等文件。
- `db/` 下保存 PROF 原始数据和 msprof_*.db，可用于 MindStudio Insight。
- `op.log`、`db.log` 记录实际命令和工具输出。

外层 `profile.json` 覆盖本轮所有用例。按 `cases[].folder` 定位目录，`pipe_source` 和 `databases[].file` 是其下的相对路径。

- `cores[]` 保留逻辑 block_id 和 sub_block_id。一次混合调用中每个 block 预期有一个 cube0 和两个向量子块 vector0、vector1。这些编号无法确定跨次调用的物理核身份。
- `time_us` 和 `total_cycles` 是对应执行单元的时间和周期数。`pipe_pct` 为各流水线指令周期占本单元总周期的百分比。`pipe_time_us` 为相应指令耗时。Cube、Vector 和搬运可以重叠，不能将各项相加当作整体忙碌率。缺失值显示为减号。
- `databases[].matching_tasks` 来自独立 DB，`cores[]` 来自单算子 CSV。检查 warnings 和 errors 判断采集是否完整。缺 DB 或逐核数据时，脚本保留可解析部分并以非零状态退出。

重新解析整轮结果时，保留 summary.csv 及上述目录。无需 CANN 或 NPU。

```bash
python3 experiments/mhmoe_ffn/tests/profile_cores.py build/magi950/results-实际目录名
```

本版使用 schema_version 2。旧版 100 Hz 结果需用提交 7ce4fdf 的解析器。

参考 [msOpProf 官方指南](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/devaids/optool/docs/en/user_guide/msopprof_user_guide.md) 和 [msprof 官方输出说明](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/devaids/Profiling/docs/en/user_guide/profile_data_file_references.md)。
