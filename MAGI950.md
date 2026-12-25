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

需要 CANN 环境中的 msprof 和 Python 3.8+。Python 脚本仅使用标准库。建议独占测试卡，避免其他任务影响采样。

```bash
# 先跑普通计时，再分别采集均衡和随机路由，Shared 为 8100
bash profile_magi950.sh 0 32400 split

# 已有支持 --magi-tokens 的可执行文件时可跳过编译
SKIP_BUILD=1 bash profile_magi950.sh 0 32400 all
```

参数和 test_magi950.sh 相同。full 的 Shared 等于单卡序列长度。默认 all 会跑 split 和 full。普通计时仍为 5 次预热和 30 次实测。每个用例另起一个进程跑 msprof，使用 sample-based、100 Hz 和 PipeUtilization。Profile 采样覆盖整个进程，可能包含初始化、预热、同步和空闲时间，无法分辨每次短于 10 ms 的调用。对比算子耗时请使用 baseline_ms。

终端会打印逐核表格，最后一行给出 profile.json 的路径。每个结果目录保留 summary.csv、环境信息、各组的 profile-*/msprof.log 和原始 PROF_* 数据。

- cases[] 记录 tokens、shared_tokens、routing、baseline_ms 以及 cores[]。核由 type 和 id 一起标识。launch_aic 为本次启动的 AIC 数量。
- busy_pct 为 AIC 时间线 Utilization(%) 样本的算术平均，samples 保留时间戳和各采样点。AIV 通常只有流水线数据。缺失忙碌率为 null。
- pipe_pct 中 mac、vec、scalar、mte1、mte2、mte3 和 fixpipe 表示各类指令的周期占比，单位为百分数。不同流水线可以重叠，不能求和。没有上报的字段省略，终端显示减号。
- 每个用例的 warnings 标出缺失的时间线或核数差异。仅有 Average 汇总行时不会推算逐核数据。若某组完全没有逐核结果，脚本写出报告并返回非零状态。

保留原始文件后，可在没有 NPU 的机器上重新解析整个结果目录。

```bash
python3 experiments/mhmoe_ffn/tests/profile_cores.py build/magi950/results-实际目录名
```

字段定义见 [CANN msprof 性能数据文件参考](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/devaids/Profiling/docs/en/user_guide/profile_data_file_references.md)。
