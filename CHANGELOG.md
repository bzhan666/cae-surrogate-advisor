# Changelog

## v0.29.0 - 2026-12-30（Route D 去模板：数据 + physicsnemo-discover 推荐模型、用户确认；Docker 官方路径；G0 字符串参数识别）

### 背景

开发机 Pump-sample 实测（100 个逐例不同几何的 VTP 表面场）暴露了 Route D
的整条链路问题：`plan_training` 只返回静态菜单
"MGN / Transolver / BSMS"，`gaps` 只提示 `geotransolver_crash`；
`physicsnemo-discover` 在机器上存在却未被调用；两个内置模板都要求所有样本
共享点序、`<field>_t<time>` 数组名和数值参数，泵数据三条全不满足，最终
agent 只能读模板源码后手写 1000+ 行 `entrypoint`。同时 G0 因设计参数全是
字符串而只识别到 15 个恒定物理常数，`n_params=15` 与 thin-data 判断都错了。
本版删掉内置模板，把 Route D 收回到项目初衷：**skill 用数据 +
PhysicsNeMo 自己的 skill 推荐模型，用户确认后驱动训练，Docker 是官方路径**。

### Changed

- **删除内置 Route D 模板**：移除
  `scripts/route_d_templates/{mgn.py,geotransolver_crash.py,__init__.py}`。
  `scaffold_training` 不再复制模板，`training_entrypoint` 必填；
  `architecture` 变为用户确认的模型族标签（接受未来新族名，拒绝 `auto`），
  通用 `requirements.txt` 只保留 torch/numpy 并在注释中说明 Docker 镜像自带
  PhysicsNeMo/PyG；`architecture_guidance` 对已知族明确写“无内置训练器，
  需适配官方 example”。CI 删除只服务模板的 `mgn-cpu` job；
  `test_route_d_template.py` 换为 `test_route_d_contract.py`（保留契约/
  导入器依赖合并/张量/域守卫回归，删除模板专属 VTP/LayerNorm 测试）。
- **Route D 模型推荐**：新增 `cae_model_recommendation.py`；
  `plan_training(route="D")` 返回 `model_recommendation`：
  `data_shape`（dataset_kind / geometry / samples / n_inputs / task_intent /
  goal）、`candidates`（family / fit / why / physicsnemo_examples /
  `execution: "custom_entrypoint"` / `builtin: false` / `verified: false`）、
  `builtin_templates: []`、`requires_discovery_skill: true`、
  `requires_user_confirmation: true`、`next_step`。compact 输出也包含该字段；
  Route D 的 `executable` 在拿到真实 `training_entrypoint` 前为 false，
  `gaps` 明确要求 `physicsnemo-discover`、用户确认模型族、适配 entrypoint。
  `data.geometry` 区分 fixed / varying / unknown；`docker_needed` 对 D 恒为 true。
- **Skill 流程**：`SKILL.md` / `G3_NEURAL_ARCHITECTURE.md` /
  `ROUTE_AND_DISCOVERY.md` / `PHYSICSNEMO_EXAMPLES.md` / `README.md` /
  `HANDOFF.md` 统一为强制序列：`plan_training` → `physicsnemo-discover`
  实时核对（失败才降级静态索引并标 unverified）→ 给用户 ≤4 个候选并确认
  一个模型族 → 把官方 example 适配成项目 `training_entrypoint` →
  `scaffold_training(architecture=..., training_entrypoint=...)` →
  `run_training(runner="docker")` → `job_status` → `import_fit_result`。
- **Docker 作为官方执行路径**：`route_feasibility["D"]` 新增
  `recommended_runner: "docker"`；`execution_mode` 仅在 daemon 可达且镜像
  已在本地时为 `"docker"`（不再因 native 已安装而报 `"native"`）。
  `_select_runner("auto")` 只走 Docker 且不拉镜像、不静默回退 native；
  缺镜像或 daemon 不可用直接返回错误并给出 pull 命令 / install hint；
  `runner="docker"` 是显式可拉镜像路径；`runner="native"` 仅作显式开发
  逃生口并在 note 中注明非官方路径。`env_probe` / `_docker_note` 同步措辞。
- **G0 设计参数识别**：`cae_detection.sample_param_summary` 扫描最多 64 个
  逐样本 `params.json` / `parameters.json` / `inputs.json`，支持数字字符串
  强转、过滤并上报 `constant_inputs`（常数列不再冒充输入）、上报
  `duplicate_keys_ignoring_case`。`g0_audit.capabilities.scalar_qoi` 与
  `plan_training` 的 `_directory_parameter_count` 共用该扫描；Pump 形态
  由 15 个恒定常数修正为 13 个变化参数（thin-data 比例 6.67 → 7.69）。

### Verified

- 全套冒烟 **343/344 PASS，1 SKIP**（POSIX-only）；上版 362/364，减少的
  条目是随模板删除的模板专属检查，新增了 Route D contract、模型推荐结构、
  Docker-first 语义和 G0 字符串参数回归。
- 新增/更新测试：`test_planning.py` 断言 `model_recommendation`、geometry、
  discovery/确认 gap、无 entrypoint 时 `executable: false`；
  `test_route_d.py` 断言 scaffold 拒绝缺 entrypoint 与 `architecture="auto"`；
  `test_route_d_docker.py` 覆盖 native 已安装仍走 Docker、镜像未拉取报错、
  daemon 缺失报错、显式 `runner="native"` 生命周期；`test_g1_geometry.py`
  新增字符串参数 / 常数列 / 大小写重复键夹具；`test_route_d_contract.py`
  保留导入器 `extra_runtime_requirements` 合并、`physicsnemo` 分发包消歧、
  张量 reshape 与域守卫检查。
- ruff / pyflakes / compileall / mypy（77 文件）全过。

### Docs

- 根 README / 包内 README / SKILL / HANDOFF / G3 / ROUTE_AND_DISCOVERY /
  PHYSICSNEMO_EXAMPLES / CASE_STUDIES_EXTENDED 同步“无内置模板、强制
  physicsnemo-discover、用户确认、Docker 官方路径、native 仅显式 fallback”。

## v0.28.0 - 2026-12-25（Route F 作业模式 `wait=False` + `job_status`；truth 预算与 timeout 解耦；PhysicsNeMo 上游月度巡检）

### 背景

v0.27 收口契约层之后，Route F 还剩一个执行层问题：长时拟合（MotorShaft
186k 阶、600 步，真值 rollout 上千秒）仍是同步 MCP 调用，客户端超时或断连
就丢掉这次计算；truth 预算又绑在单次调用 `timeout` 的一半上，1800 s 上限
同时卡住了子步数。本版把 Route D 已有的作业模式复用到 F，并把 PhysicsNeMo
上游（skills / examples）的手写核对日期换成自动巡检。

### Added

- **Route F 作业模式**：`fit_surrogate` 新增 `wait=True` 参数。
  `wait=False, timeout=0, output=<作业目录>`：校验请求后写 `job.json`
  （`kind: route_f_fit`）、生成 `fit_job.py` 并以 detached 子进程启动，立即
  返回状态载荷（`next: "job_status"`）；`output` 必填，作业目录下是
  `job.json` / `fit_job.py` / `fit.log` / `route_f/progress.json` /
  `result.json` / `surrogate_package_f/`，不经过临时目录。`job_status` 对 F
  目录返回作业状态 + `fit`（`fit_summary`，compact/report）+ 拷贝自
  `route_f/progress.json` 的 `progress`（`phase` / `samples_done` /
  `samples_total` / `substeps`），完成后带 `package_dir`，没有 import 步骤；
  `cancel_training` 可停止。重启规则与 D 一致：`running` 但进程已死 →
  `returncode: null` 收尾并在同一次调用里重启；`completed` /
  `not_deployable` 目录拒绝覆盖；`cancelled` 重启。`run_training` /
  `import_fit_result` 拒绝 F 目录，`fit_surrogate(wait=False)` 拒绝 D 目录。
- **共享进程层 `cae_jobs.py`**：`job.json` 读写、detach 模式、pid 身份、
  `_finalize`、`_status_payload`、`_terminate_process` 由 D/F 共用；
  `job_kind()` 读 `kind`（旧 job.json 没有该字段时视为 `route_d_training`）。
  `_finalize` 把 fit 结果的 `ok` 归一为作业状态 `completed`，
  `job.result.status` 保留 `result.json` 的原值。`cae_fit_jobs.py` 承载 F 的
  启动 / 运行 / 读回。状态载荷新增 `kind`。
- **truth 预算与 `timeout` 解耦**：`cae_fitting._truth_budget` 三条规则：
  `params` 里 `truth_budget_seconds=`（`explicit_parameter`，同步调用时须小于
  `timeout`）；否则同步调用取 `timeout` 的一半（`half_of_timeout`）；作业取
  固定默认 900 s（`fixed_default`，与
  `route_f_projection._DEFAULT_TRUTH_BUDGET` 相同，有测试锁定）。结果顶层带
  `truth_budget_seconds` / `truth_budget_rule`。`timeout=0` 仅允许
  `wait=False`；`timeout` 类型沿 runtime / fit_common / arx / route_c /
  run_rom_case 放宽为 `int | None`。
- **PhysicsNeMo 上游巡检**：`scripts/check_physicsnemo_upstream.py`（仅标准库）
  读 `skills/*/SKILL.md` 的 sha256 与 `examples/<domain>/` 列表，与
  `references/physicsnemo_upstream.json`（commit `d727d21`，2026-12-23；2 个
  skill、15 个 example 域）比对。commit 移动仅信息，skill / 域 / 条目变化才算
  漂移。exit 0 无漂移 / 1 漂移或快照不可用 / 2 上游读不到；
  `--report-dir` 写 Markdown + JSON 报告，`--update-snapshot` 复核后更新，
  `--token-env` 指定 token 环境变量（不打印）。
  `.github/workflows/physicsnemo-upstream.yml` 每月 1 日 03:17 UTC +
  `workflow_dispatch`，`permissions: contents: read`，报告作为 artifact 上传。

### Verified

- 新增 `test_fit_jobs.py`（启动 / 读回 / `ok -> completed` 归一 / 旧进程重启 /
  完成目录拒绝 / 取消后重启 / F 与 D 目录互斥 / n=40 夹具真实跑完作业并导出
  包 / A 路线作业路径 / truth 预算三条规则与校验 / 默认值与脚本一致）和
  `test_upstream_check.py`（离线 mock 网络：无漂移 / skill 变化 / 新增删除 /
  域变化 / 条目变化 / commit-only 信息 / 快照缺失与 schema 错 / 报告文案 /
  `--update-snapshot`）。Windows 全套冒烟 **362 PASS / 2 SKIP**（上一版
  333/2；SKIP 与上版相同：posix-only 1、本机无 torch_geometric 的 MGN 端到端 1）。
- 本机实跑巡检脚本：上游 commit 仍为 `d727d21`，无漂移，exit 0。定时触发
  本机无法验证；推送后手动 `workflow_dispatch` 一次，结果见 GitHub Actions。
- ruff / pyflakes / compileall / mypy（79 文件）全过。

### Docs

- README / SKILL / 包内 README / HANDOFF 同步：D/F 共用作业层、F 作业目录
  结构与 `job_status` 返回键、truth 预算三种规则；`PHYSICSNEMO_EXAMPLES.md`
  头部指向自动巡检与快照 commit。

## v0.27.0 - 2026-12-24（口径与契约收口：Route F 主库改 scipy、数据集描述可显式传入、场模型包自带参考网格、Route E 可部署判定）

### 背景

v0.26 之后盘点剩下的非产品性问题，用户定了四条一起进本版：Route F 的库口径
说实际跑的东西；陌生但规整的数据集不必等发版就能被正确推荐；场模型包离开
原数据目录也能定位场数组；Route E 的拟合结果要像 C 一样给出
`selected_deployable`。Route F 异步作业与 PhysicsNeMo 上游巡检留到下一版。

### Fixed

- **Route F 口径**：`cae_route_specs` 的 F `primary` 从 "pyMOR (IRKA) + scipy"
  改为实际运行的 `scipy (rational Krylov); pyMOR optional for IRKA`，
  `primary_packages=("scipy",)`，安装提示拆成 scipy 必装 / pyMOR 可选；
  README 路线表与 `G2_ROUTE_SELECTION.md` 同步。`test_g0` 新增两条：所有路线
  卡上的包名都能在 `cae_runtime.LIBRARY_SPECS` 解析、F 的 primary 是 scipy。
- **Route E 没有 `selected_deployable`**：`route_e_smt.py` 新增
  `deployable_rel_l2`（默认 0.05，与 C 一致）。有验证集时按 held-out
  `max_rel_l2` 判定（`deployable_basis="held_out_validation"`）；没有验证集时
  用精确帽子矩阵（SVD）算 leave-one-out，`h_ii >= 1-1e-12` 的饱和设计
  basis `none`、不可部署并写 warning。模型 / 结果 / `--json-out` / 导出包
  metadata 与 `validation/metrics.json` 带 `selected_deployable` /
  `deployable_basis` / `deployable_threshold`（LOO 时加 `leave_one_out`）。
  `fit_surrogate` 把非 deployable 映射为 `status: not_deployable`，
  `export_skipped_reason` 文案改为通用。

### Added

- **`plan_training(dataset_kind=..., output_cols=...)`**：调用方可显式声明
  数据集类型与输出列。`auto_route` 用 `match_entry(kind)` 走同一路由表，记
  `detection_source: "parameter"`；路径可读时仍跑启发式并记
  `layout_detected_kind` / `kind_agrees_with_heuristic`，不一致加 warning。
  未知 kind 返回结构化 error 含合法列表。`output_cols`（逗号分隔）优先于
  表头，`output_columns_source: parameter|table`，列名在表里找不到进 gaps。
- **场模型包自带参考网格**：`geometry_varying_linearity_check.read_case` 多
  返回原坐标；`build_field_dataset.py` 写 `reference_mesh.npz`
  （`points` = bbox 归一化的重采样目标点集，`points_raw` = 物理坐标）并在
  `ports.json` 记 `reference_mesh{file, n_points, coordinates, source_case,
  ref_stride, connectivity: not_available}`。`Dataset` 读取该条目（点数与
  `n_points` 不符则丢弃并打印 note），新增 `mesh_block(dataset)`；Route A / B
  的 fit 模型写 `mesh` 块，坐标数组 `mesh_points` / `mesh_points_raw` 随 fit
  npz 进包。导出器：`model/selected_model.json` 带 `mesh`，manifest 新增
  `mesh`（仅 static 类），`included` 需要 metadata 声明与 npz 数组同时存在，
  否则降级为 `not_available` 并写原因；model card 加 Reference mesh 行。
  没有网格的数据集（表格、Twin Builder 包、v0.27 之前的 fit 结果）如实写
  `not_available`。

### Verified

- WS12.4 真实数据三列各自 `output_col` 拟合：mode1 `1.28e-3` / mode2
  `1.36e-3` -> `deployable=True`，mode3 `6.15e-1` -> `status: not_deployable`，
  导出跳过并给出原因；包 metadata 三个键与 `mesh.status: not_available` 如实。
- 几何变化夹具：`reference_mesh.npz` 的 `points` / `points_raw` 与
  `read_case` 逐位一致；Route A 进程内 fit 与 Route B 端到端包均
  `mesh.status: included`，坐标数组与夹具逐位相同；无网格的 Route B /
  Route E 包报 `not_available`。
- Windows 全套冒烟 **333 PASS / 2 SKIP**（上一版 315/2，新增 18 项；两个
  SKIP 与上版相同：posix-only 1、本机无 torch_geometric 的 MGN 端到端 1）。
  ruff（E/F/I/W）、pyflakes、compileall、mypy（74 文件）通过。

### Not done here

- Route F 长时拟合仍是同步 `fit_surrogate` 调用；作业模式（复用 Route D 的
  `run(wait=False)` -> `job_status` -> import）与 truth 预算解耦留下一版。
- PhysicsNeMo 上游巡检（月度 sha 比对 + examples diff）未做。
- Twin Builder 静态包的参考网格未接入：包内 vtu 与 ROM 点序的对应关系
  未核实，先如实报 `not_available`。
- 连接关系（cells）不进包，只有点坐标与点序。

## v0.26.1 - 2026-12-24（真实 WS 数据全流程复跑：G0 深层包、TB 布局、LTI/LPV 缺陷、ONNX 图名冲突）

### 背景

v0.26.0 只对真实 Twin Builder 工作坊数据做了检测与推荐探针，拟合数字引自
旧版本。本轮把 WS11.1 / 11.2 / 12.1-12.4 / 13.3 沿推荐路线真正跑完
（`fit_surrogate` + 便携导出），暴露出一批只在真实导出目录上出现的缺陷。
官方案例只作为推荐正确性与计算一致性的基准，全程不调用 Twin Builder。

### Fixed

- **G0 审计漏掉工作坊根目录下的包**：候选只扫 `2_TwinBuilder_files/*` 与
  `*/*`、`*/*/*`，`WS13.2/Input files`、`WS13.3/2_TwinBuilder_files/<case>`、
  `WS11.2/data` 这类深度 1 的包被跳过。候选模式补 `"*"`。
- **Twin Builder 布局进入 `Dataset`**：`_dataset.py` 新增
  `_tb_static_package`（`doe.csv` + `Snapshots/`，含 `2_TwinBuilder_files/`
  前缀）与 `_tb_response_surface_dir`（`inputs.dat` + `outputs.dat`），
  `load(root, params)` 先识别 TB 布局。Static ROM 用官方
  `svdLearnSnapshots` / `buildLearnSnapshots` 划分训练/验证并带出
  `official_rom` 摘要；Response Surface 按 `output_col` 取一列。
- **Route E 多输出表的契约缺口**：`route_e_smt.py` 每次只拟合一个标量列
  （设计如此，WS12.4 官方也是每列一张响应面），但多输出表上失败信息只说
  "Route E exports one scalar output"，路线卡说"需要拟合 3 次"却没给选列
  参数；更糟的是通用 `outputs.csv` 布局上 `output_col` 根本没被应用
  （提示让传 `output_col`，传了也被忽略）。现在：
  `Dataset.load(root, params)` 在通用 snapshot 布局真正按 `output_col`
  （列名或 0 基索引）切列，`validation/` 目录同步切并做范围检查；field /
  trajectory 布局传 `output_col` 报明确错误。多输出失败返回结构化
  `details{required_parameter, reason, output_columns, fits_required,
  example.params}`（`DatasetError.details` -> `--json-out` ->
  `run_fitter` 透传），`ALLOWED_PARAMS["E"]` 含 `output_col`。
- **`plan_training(route="E")` 不预选列**：多输出表现在
  `commands.mcp.arguments.params="output_col=<第一列>"`，`data` 带
  `output_columns` / `fits_required`，note 说明每列一次。
- **Response Surface 目录布局缺样本数**：`twin_builder_response_surface`
  目录上 `n_train` / `n_params` 为 null 并报两条假缺口；现在复用
  `Dataset.load` 读表。Route E 数据充足性改用 QP 项数判据
  （`1+d+d(d+1)/2`，每项 >= 2 样本），thin 提示写明项数。
- **`discover_lti` 选错变体**：同深度候选按字母序取第一个，可能选到没有
  `FitErrorInfo.txt` 的变体。现在优先选带 `FitErrorInfo.txt` 的（Twin Builder
  实际拟合过的那个），其时域误差矩阵才是 vendor 基线。
- **LTI 没有基线却报 compared**：`parse_fit_errors` 返回 `None` 时
  `official_comparison_status` 为 `missing`，不再因空矩阵算出 0 误差。
- **LTI/LPV 没有 `selected_deployable`**：拟合脚本新增 `--deployable-rel-l2`
  （默认 0.05），输出 `selected_deployable` / `deployable_basis` /
  `deployable_threshold`；`fit_surrogate` 把非 deployable 映射为
  `status: not_deployable`。LPV 无 vendor 参考时
  `deployable_basis=training_range_only`（只证明调度点在采样范围内，不证明
  插值精度），有参考时 `training_range+reference_comparison`，并带 warning。
- **LPV 缺参时先给候选**：`run_route_c(method="lpv")` 在缺少
  `aedt_file` / `schedule_dataset` 时不再启动子进程，返回
  `missing_parameters` + `_lpv_hint` 扫描到的 `.aedt` 文件与
  `ProjectDataset` 名单；子脚本的 traceback 通过 `execution.report_tail`
  回传，`run_rom_case.py` 恒 0 退出不再掩盖 fitter 失败。
- **`fit_lpv.load_step` 把 p=1 匹配到 1.5 的文件**：glob
  `f"{input}_{p:g}*.txt"` 会命中 `1.5LPM.txt`，Windows 字母序 `1.5` < `1LPM`，
  p=1/2 的核取自 1.5/2.5 的阶跃响应。改为解析文件名前缀数字并
  `math.isclose` 精确匹配；多个匹配报 `ambiguous step responses`。
- **LTI 包丢采样周期**：`_export_lti` 不写 `sample_period`，推理、ONNX、
  torch 全部静默按 1.0 s 离散（WS11.1 真值 1.0 s，夹具 2.0 s）。现在从
  `channels[*].time` 的中位差计算并写入 `selected_model.json`。
- **LPV 核长度不一致**：各阶跃文件时域不同，导出核长度取 max，而推理契约
  要求等长。现在取公共时域 `[max(start), min(end)]`，记录
  `kernel_time_range`、`source_horizon_max_s`、
  `kernel_truncated_to_common_horizon`；无公共时域直接报错。
- **ONNX 图输出名与输入名冲突**：TDVF 包把输出命名为输入名（`IGBT` ->
  `IGBT`），checker 报 SSA 冲突，导出 `unverified`。新增
  `graph_output_names()`，仅冲突的输出加 `__out1` 后缀（保序）；四个序列图
  构建器与 `_validate_onnx` 使用图名，`export()` 在名字不同时报
  `graph_output_names`，`output_names` 契约不变。
- **ONNX 验证门限对近零参考失真**：参考接近 0 时 `rel_L2` 被 float32 噪声
  放大。新增尺度感知的 `abs_tolerance`、`max_abs_diff`、`pass`（rel 或 abs
  任一过门限即 pass），`threshold_pass` 改用 `pass`。
- **`compact_exports` 剥掉 `sampling`**：model card 与 compact 读错层级
  （`exports.onnx.sampling` -> `exports.onnx.validation.sampling`）；compact
  现在保留 `sampling`，ONNX 契约明确 `time_input: false` 与 `required_dt`。
- **Route B 默认核换成 TPS**：Twin Builder 包上高斯核条件数 7e10，float32
  ONNX 诚实 `unverified`。默认改为 thin-plate-spline + 线性尾（`kernel` /
  `rbf_degree`，TPS/gaussian/poly 三分支 NumPy + ONNX，contract 加
  `poly_coefficients`）。WS12.2 条件数降到 3.3e2，ONNX 通过。
- **ONNX 导出对显式 `null` 数值不健壮**：TPS 包的 `length_scale: null` 被
  `float()` 直接炸掉（`onnx export failed`）。现在只有 gaussian 分支读取
  `length_scale`；`sample_period` 的三处读取改为 `or 1.0`，与推理侧一致。
  夹具 `pod_rbf_tps` 显式带 `length_scale: null` 锁住这条路径。
- **A/B 逐快照指标与官方对比**：`snapshot_metrics` 产出 `per_snapshot`，
  `official_comparison` 把我们的 relL2 与 `svdLearnSnapshots` /
  `buildLearnSnapshots` 的 vendor `relErr` 逐快照并排；compact 剥
  `per_snapshot`（完整行在 `metadata/manifest.json`）。
- **测试夹具**：手写 run.json 缺 `schema_version` 被 `read_result` 静默拒绝，
  改用 `result_contract.write_result`；`fit_b_gaussian` 的 compact 改从
  manifest 读 `exports.onnx.validation.rows`。

### Changed

- Route B 默认核由 `gaussian` 改为 `thin_plate_spline`（`rbf_degree=1`）。
  需要旧行为时传 `kernel=gaussian`（仍需 `length_scale`）。
- Route E 在多输出表上必须显式 `output_col`（每列一张响应面）；错误体现
  在带候选列名，`plan_training` 已预填第一列。`fit_surrogate` docstring
  补齐 A/B/C/E/F 各自接受的 `params` 键。

### Verified

- 真实 WS 数据沿推荐路线全部跑通，七个案例的 ONNX roundtrip 均 `ok`
  （逐项数字见 `references/RECOMMENDATION_BENCHMARK.md`）：WS12.1 A、
  WS12.2 B、WS12.3 B、WS12.4 E、WS13.3 C、WS11.1 C/LTI、WS11.2 C/LPV。
- WS11.1：4 个非零通道保留，`retained_relL2_max=1.455e-4`，
  `sample_period=1.0 s`，官方对比 `compared`，逐通道
  `ours/official = 0.268 / 1.00003 / 0.114 / 1.0000017`，ONNX `7.95e-8`。
- WS11.2：`method=both`，调度点全在采样范围内，核截断到公共 300 s
  （6001 步），ONNX `5.55e-8`；无 vendor 输出映射，
  `deployable_basis=training_range_only`，LOO 探针 `11.75` 如实上报。
- WS12.1 `1.151e-14`（vendor `2.925e-12`）；WS12.2 rank 4 TPS
  `max 5.98e-2`（vendor `5.26e-1`）；WS12.3 rank 2 TPS `1.02e-5` ONNX；
  WS12.4 `mode1=1.28e-3` / `mode2=1.36e-3` / `mode3=6.15e-1`；
  WS13.3 NARX `9.36e-3`。
- Windows 全套冒烟 **315 PASS / 2 SKIP**（posix-only 1、本机无
  torch_geometric 的 MGN 端到端 1）；上一版 289/2，新增 26 项。
  WS12.4 三列各自 `output_col` 拟合 + ONNX `ok`，数字与上表一致。
  ruff（E/F/I/W）、pyflakes、compileall、mypy（74 文件）通过。

### Not verified here

- WS11.2 没有 vendor 输出映射，本轮只验证了范围与自洽性，没有与官方
  预测逐点对比（需要 `reference_map` 指向 AEDT 数据集）。

## v0.26.0 - 2026-12-24（推荐正确性：Twin Builder 包三类分流、Route A 需 G1 EXACT、TFRecord 数据集 -> D；推荐基准表）

### 背景

用户澄清：WS 案例是 Ansys Twin Builder 官方案例，只用于检验本项目的推荐与
调用计算是否与官方工作流一致，不是本项目的依赖。本轮按项目最初的知识地图
§12 工程选型表逐行核对 `plan_training(route="AUTO")`，发现三类问题：
Twin Builder 包不分 static / response_surface / dynamic 全部走同一张路由表；
Route A 不看 G1 判定就被推荐；MGN 的 TFRecord 数据集被当成纯格式转换。

### Fixed

- **Twin Builder 包按角色分流**：`detect` 新增 kind
  `twin_builder_static_package`（`Snapshots` + `doe.csv`，候选 A/B）与
  `twin_builder_response_surface`（`inputs.dat` / `outputs.dat`，候选 E）；
  `twin_builder_package` 只保留动态包（`<scenario>_exc.csv` / `_out.csv`、
  `dataInfo.txt`、`Input_PortNames.txt`，候选 C）。角色扫描覆盖根目录、
  子目录与孙子目录（`2_TwinBuilder_files/<pkg>`、`Input files/<scenario>`、
  `<LTI 变体>/<方法>`），混合根目录里动态优先。修复前 WS12.4 Response
  Surface 与 WS12.x Static ROM 都被当成动态包推荐 C。
- **Route A 需要 `g1_verdict="EXACT"`**：`_kind_routes` 在判定不是 EXACT 时
  把 A 从候选中剔除。AUTO + NOT_LINEAR 时 gap 写 "Route A (affine static
  ROM) excluded by the G1 verdict NOT_LINEAR; route B is the recommended
  candidate"；未传判定时写 "was not considered: no g1_verdict was passed"。
  显式 `route="A"` 不再静默通过：无判定 `route_eligible: false` +
  "requires g1_verdict='EXACT'"，NOT_LINEAR 时 `route_eligible: false` +
  "contradicts the G1 verdict"。修复前 WS12.2 / 12.3（NOT_LINEAR）在候选
  `[A, B]` 里被推荐 A。
- **MGN TFRecord 数据集 -> Route D**：`.tfrecord` 且同目录有 `meta.json`
  时 `detect` 返回 `tfrecord_mgn_dataset`（目录与单分片都认），不再落到
  `format_adapter`。无 `meta.json` 的裸分片仍是 `format_adapter`，G0 审计
  如实报 "meta.json not found next to the tfrecord"，`next_step` 改为
  "resolve the format adapter error first"（之前失败时仍写 "use the
  audited arrays to assemble a model-ready dataset"）。
- **config 入口的 kind 映射**：`CONFIG_PKG_ROUTE` 把
  `package_type: static_rom / response_surface` 映射到新 kind，
  `package_type` 字符串本身不变。
- **`mesh_files_dir` / `mesh_dataset_manifest` 候选加入 D**（知识地图 §12
  "固定网格完整流场 -> POD+MLP / FNO"）：EXACT -> A，NOT_LINEAR 低秩 -> B，
  高秩 -> D。
- **非 JSON 数据文件 / 目录作为 `g1_config` 的文案**：之前只说
  "config not found"，现在说明这是数据文件，应传 config.json 或把数据目录
  直接交给 `plan_training`。
- **`g1-geometry` 冒烟复用 `--workdir` 时崩溃**：`copytree` 目标已存在
  （`FileExistsError`），测试先清理目标。

### Added

- `plan_training(..., g1_verdict="")`：`""`（未跑 G1）/ `EXACT` /
  `NOT_LINEAR`，非法值返回 `unknown g1_verdict`。
- 报告与 compact 都带 `g1_verdict`；`auto_route_info` 带
  `detection_source`（`layout` / `config`）与 `g1_verdict`；
  `intent_routing` 带 `route_eligible`、`intent_candidate_routes`
  （G1 剔除前的候选）。AUTO 失败时 error 附 `auto_route_info`。
- `g0_audit` 对 `tfrecord_mgn_dataset` 的记录级审计（子进程
  `format_adapters.py --max-records 1`，返回 `fields`、
  `recommended_route: "D"`）。
- `references/RECOMMENDATION_BENCHMARK.md`：官方案例 WS12.1-12.4 /
  13.1-13.3 / 11.1-11.2 与知识地图 §12 每一行的期望路由、显式路由与
  G1 判定的组合，以及 "逆问题 / 同化 / 状态估计不是代理路由" 的边界。
  SKILL.md、G2、两个 README 指向它。
- `test_recommend.py`（`--only recommend`，40 项）：路线可行性全部固定为
  feasible，期望路由不随本机安装变化。

### Changed（破坏性，仅 detect kind 字符串）

- `detect` kind `static_rom` -> `twin_builder_static_package`，
  `response_surface` -> `twin_builder_response_surface`；config 里的
  `package_type` 取值不变。按 kind 字符串匹配的下游需同步。
- AUTO 路由下未传 `g1_verdict` 的 Static ROM 数据不再推荐 A（改为 B +
  gap 说明）；需要 A 的调用必须传 `g1_verdict="EXACT"`。

### Verified

- 本机对真实 WS 数据的检测探针 9/9：WS12.1 / 12.2 / 12.3 顶层目录与
  `2_TwinBuilder_files/<pkg>` 均 `twin_builder_static_package`（static），
  WS12.4 `twin_builder_response_surface`，WS13.1 / 13.2 / 13.3 与 WS11.1 /
  11.2 `twin_builder_package`（dynamic）。
- 30 条推荐探针（mock 全路线可行）与基准表逐行一致。
- Windows 全套冒烟 **289 PASS / 2 SKIP**（posix-only 1、本机无
  torch_geometric 的 MGN 端到端 1）；上一版 248/2，新增 41 项
  （`recommend` 40、`adapters` 1）。ruff（E/F/I/W）、pyflakes、compileall、
  mypy（74 文件）通过。

### Not verified here

- 真实 WS 数据本轮只做了检测与推荐探针，没有重跑 G1 / 拟合；历史一致性
  数字（WS12.1 `1.151e-14`、WS12.2 `7.115e-02`、WS12.3 `2.106e+01`、
  WS12.4 逐输出、WS13.3 `7.85e-04`、WS11.1 `6.64e-04`、WS11.2 6001 步）
  引自之前版本的条目，本轮未重算。

## v0.25.3 - 2026-12-24（Route F 真值受限标记 + 极点分解；Route D 发行版歧义；progress 时钟；冒烟路径）

### Fixed

- **P2-A 真值受限（reference-limited）时报告不说**：MotorShaft `S=2` 时测得
  `relative_l2` 1.399e-5 低于参考自身的误差估计 2.078e-5，`order_scan` 的
  24/48/72 阶 max 2.834/2.862/2.861e-5 分不开，但 fit 只报数字，不说明
  "测到的是参考的离散误差"。新增 `validation.reference_limited`
  （`reference_error_estimate > relative_l2`）、`validation.reference_limited_by`
  和 `train_metrics.reference_limited / reference_limited_by`，`order_scan`
  每行同名字段。warning 两条：第一条沿用 "measured error is not resolved by
  the reference"；第二条 "measured max_rel_l2 X is dominated by the reference's
  own discretization error (estimate Y); the ROM error is bounded by X+Y; S=2S
  needs about ... s of truth budget (fit_surrogate timeout >= ... s)"。
  `projection.estimate_pole_shares` 对 ROM 做特征分解，按
  `|V^-1 B|^2 |C V|^2` 加权逐极点算 BDF2 与精确 ZOH 的份额（`top_poles`：
  real / imag / share / `h_abs_lambda`），直接回答 "est 为什么每翻倍只减半"
  （`S=2` 时 h|lambda| 大，BDF2 不在二阶渐近区）。加法口径
  `effective_relative_l2 = max_rel_l2 + est` 保持不变（它是上界）。
  - **对提案的一处扩展**：候选收敛后 rel 与 est 相等到 1e-3（0.998–1.0004），
    `est > rel` 在平台上是抛硬币，同一 `order_scan` 一半 True 一半 False。
    加第二条规则 `_plateau_limited`：稳定候选的 `max_rel_l2` 极差 <= est 且
    est >= 0.5 x max_rel_l2 时同样标记，`reference_limited_by` =
    `candidates_share_the_reference_error`。B 跑（24 阶 1.946e-5 对 est
    9.73e-6，48/72 阶更低）不满足极差条件，仍为 false。
  - `selection_reason` 只在未 veto 且 reference-limited 时追加说明：极差 <= est
    写 "orders a/b/c indistinguishable at S=N (reference-limited): candidate
    max_rel_l2 spans lo-hi against a reference estimate E; the order choice is
    not resolved by this reference; smallest deployable order selected"；候选
    分得开时写 "reference-limited at S=N: ... spans ..., so differences below
    the estimate are not resolved; smallest deployable order selected"。veto
    路径不写这句（reason 已带 vetoed）。
  - `projection.spectral_reach` = max |ROM pole| / Gershgorin 界；< 1e-4 时
    warning "the ROM carries none of the FOM's fast modes; fast modes are
    outside the reference proxy, so reference_error_estimate bounds the
    slow-mode error only"。
- **P3-A `progress.json` 继承陈旧文件的 `started_unix`**：`fit()` 入口的
  `_Progress(progress_path, fresh=True)` 忽略旧文件，同一 `output` 目录第二次
  跑不再把两次之间的间隔算进 `elapsed_s`；export / done 阶段仍沿用 fit 的时钟。
- **P3-B `packages_distributions` 歧义丢掉核心包**：`physicsnemo` 同时由
  `nvidia-physicsnemo.sym` 和 `nvidia-physicsnemo` 提供，`_dependency_closure`
  把核心包当作 `.sym` 的依赖删掉，`inference/requirements.txt` 两行都不剩
  （容器冒烟 53/54 的唯一 FAIL；开发机说的"取第一个"不对，是闭包去重）。
  同一 import name 的候选里，被其他候选 requires 的基础包保留、其余丢弃；
  `runtime_requirements.ambiguous_distributions` 记
  `{module, candidates, chosen, dropped, reason}`，manifest 透传 `ambiguous_note`。
- **P3-C 1e-6 列规则**：`column_metrics` docstring 改为"低于 1e-6 x 最大列范数的
  相关性门限，不参与 max_rel_l2"（不是"分辨不了"）；`per_column` 对
  unresolved 列也给 `relL2`；`validation` 新增 `unresolved_ratio`、
  `max_truth_norm`、`unresolved_rel_l2_max`；`_unresolved_veto` 抽成函数：
  未分辨列的绝对误差 > deployable_rel_l2 x max_truth_norm 才 veto。
  MotorShaft 的 6 对 relL2 6.4e-6…2.25e-5 全是良定义的数，不触发。
- **P3-D 冒烟从其他目录启动 FAIL**：`SmokeContext.run` 给子进程注入
  `PYTHONPATH = <checkout> + 原值`；从上一级目录 `--only planning` 13/13。
- **P3-E 宽谱夹具**：n=600 纯对角 13 量级谱会触发 `splu` 主元比 2.5e-13 <
  1e-12 的奇异误报（启发式，本轮不动）；且 n <= 1000 走精确参考，est=None，
  scope warning 永不触发。夹具改为 n=1600、谱 2.5e-3…1e8（主元比 2.5e-11
  通过）。本夹具 est/真值约 1.2、无平台，所以 truth S4/S16 = 6.37e-5 /
  2.48e-6 和 est(S=4) 7.64e-5、est(S=16) 7.28e-7 只记录不断言。
- CI Python 3.10 矩阵 mypy 失败（`estimate_pole_shares` 的 BDF2 模态滚动里
  `state` / `previous` 被推断成一维 ndarray，循环内换赋的 `following` 在 3.10 的
  numpy stub 下是任意形状）；两处显式标注 `np.ndarray`，运行时不变。

### Tests

- 新增 `route F flags a converged order scan as reference-limited on every row`
  （orders 20/28/36，极差 1e-7 对 est 4.5e-4）、`route F does not call
  distinguishable orders indistinguishable`（orders 8/16/24）、`route F
  unresolved-column backstop vetoes only on absolute error`、`route F starts a
  new fit's progress clock instead of inheriting a stale file`、`route d
  resolves an import name shipped by several distributions to the base package`。
- 本机 248 PASS / 2 SKIP（基线 240 / 2；route-f 34 -> 41，route-d-template +1）。

### Verified on MotorShaft (186,527 states, `timeout` 1800, budget picked S=2)

- ROM 响应与 v0.25.2 的 A 跑逐位相同：`relative_l2` 1.3988e-5、`max_rel_l2`
  2.8336e-5、`effective_relative_l2` 4.9121e-5，24 阶，deployable 不变。
- `reference_limited: true`（`estimate_exceeds_measured`，est 2.078e-5）；
  24/48/72 阶 max 2.834/2.862/2.861e-5 三行均标记；`selection_reason` 写
  "orders 24/48/72 indistinguishable at S=2 (reference-limited)"。
- warning "the ROM error is bounded by 4.91e-05; S=4 needs about 1.19e+03 s of
  truth budget (fit_surrogate timeout >= 2.38e+03 s)"；`spectral_reach`
  1.26e-7 触发 scope warning；`estimate_pole_shares`：-18.75 实极点 36.9%
  （h|lambda| 37.1），-1.21 +/- 1.10j 各 25.0%（h|lambda| 3.23），与
  `cae_v0252_est_real.py` 的参考实现一致。
- 墙钟 1168 s（v0.25.2 的 A 跑 1093 s；truth 868 s 对 770 s，同一 S=2）。

### Verified on the dev machine (2026-12-24; Windows 11, Docker Desktop 29.2.1, RTX 3090, 20 cores)

本机无 Docker，以下由开发机回传（`F:\cae-surrogate-advisor-0.25.3\TEST_REPORT.md`）：

- 容器冒烟 `--only route-d-template,route-d-docker`（`--gpus all`）：55/55 PASS，
  rc 0（开发机有 torch 栈，MGN 端到端 / 包构建 / 预测都真跑；本机无 torch，
  这些项不计入）。上轮唯一 FAIL `mgn package declares torch-scatter for the
  runtime` 关闭：`source = static_imports+template_declared`，
  `inference/requirements.txt` 含 nvidia-physicsnemo / torch-geometric /
  torch-scatter / warp-lang<1.13；manifest `ambiguous_distributions` =
  chosen `nvidia-physicsnemo`、dropped `nvidia-physicsnemo.sym`。
- `run_training(runner="docker", image="physicsnemo-norne:26.03", wait=True)`：
  `job.json.runner.image_source == "parameter"`；`result.runtime` =
  `{cgroup_cpu_quota: null, thread_pools: 20, affinity_cpus: 20, device: cuda,
  layer_norm_backend: te}`。`runner="auto"` + 未拉取的 `:99.99` 镜像保持
  native、不下载，note 给出 pull 命令。
- 镜像 `physicsnemo:26.03` 内栈：torch 2.10.0a0+a36e1d39eb.nv26.01、physicsnemo
  2.0.0、torch_scatter 2.1.2、torch_geometric 2.7.0、pyvista 0.47.1、warp 1.11.1；
  nproc 20，cgroup `cpu.max = max 100000`（无配额）。
- MotorShaft Run A：墙钟 894 s（本机 1168 s）；`relative_l2` 1.39857e-5 对本机
  1.3988e-5，第 5 位有效数字不同。v0.25.3 不改 ROM 响应路径，两台机器各自的
  v0.25.2 -> v0.25.3 都逐位相同，跨机差异应是 BLAS/LAPACK 线程数与库版本带来的
  求和顺序差异（未单独验证）；两值都低于 est 2.078e-5，所有标记与本机一致。
  `relative_l2_modal` 2.837e-5 对实测 `max_rel_l2` 2.834e-5（极点份额的模态估计
  复现实测值到 0.1%）；极点份额 36.9% / 25.0% / 25.0%、`spectral_reach`
  1.2606e-7 与本机一致。

## v0.25.2 - 2026-12-23（Route F 宽谱修复：主导极点包住搜索、零输出列剔除；Route D CPU 构建绕过 TE LayerNorm；`image=` 覆盖）

### Fixed

- **P1-A Route F 主导极点搜索**（宽谱 FEM 上视界错 5700 倍）：`fom_poles` 的
  移位反演点 `sigma = -1e-9 x Gershgorin` 对宽谱系统落在快极点区，ARPACK
  找回的"最慢极点"就是 |sigma| 附近的快极点（MotorShaft 186k 阶：G = 1.44e10
  -> sigma = -14.4，horizon = 6/14.4 = 0.4165 s，而物理最慢 tau = 395 s，应
  ~2372 s）。改为**迭代收缩 sigma 直到包住最慢极点**
  （`_POLE_SEARCH_ROUNDS = 6`、`_POLE_BRACKET_RATIO = 10`）：找到的极点比 sigma
  远 10 倍以上（sigma 已在慢端内侧）或继续收缩找不到更慢的（已越过最慢极点）
  即停；`poles_source` = `arpack_shift_invert_bracketed` /
  `arpack_shift_invert_bracket_max_iter`。`fit_model.json.fom` 新增
  `dominant_poles`（最多 8 个 `[re, im]`）、`slowest_time_constant`、
  `poles_source`、`pole_search`（每轮 `{sigma, min_abs_pole}`）。窄谱系统仍是
  1 次 eigs（热模型 n=10,000 不变）；宽谱 n=4000 合成夹具 4 轮、horizon
  0.61 -> 2387 s，与 `6/min|lambda|` 相对误差 < 1e-6。
- **P1-B 逐通道 relL2 分母为零**：`column_metrics` 的分母
  `max(truth_norm, 1e-30)` 让窗口内真实输出 ~0 的通道报出 |pred|/1e-30 ~ 1e22，
  并静默锁死 `max_rel_l2` / `effective_relative_l2`（MotorShaft A/B/C 三跑逐位
  相同的 6.69e22，vetoes / warnings 为空）。改为 `floor = 1e-6 x max(truth_norms)`，
  `max_rel_l2` / `mean_rel_l2` 只对 `truth_norm > floor` 的列取；
  `unresolved_columns` 列出未分辨列，`per_column` 带每个未分辨列和最差 8 个已分辨
  列的 `{truth_norm, error_norm, relL2|null}`，超过 64 个未分辨列时
  `per_column_omitted` 计数；全部未分辨时 `max_rel_l2` 仍是有限 float（退回
  1e-30 口径、仍 not_deployable）且 `warnings` 写明 "no resolvable output
  column"。`evaluate` 把列映射成 `(input_index, output_index)`，
  `validation.unresolved_pairs` 点名；非空时 warning 说明已从 max_rel_l2 剔除
  并给出排查方向（零输出行 / 提高 `horizon_factor`）。新增 `dead_outputs(fom)`
  （C 行和 D 行都 ~0 的结构性零输出）与 `dead_inputs` 一样剔除并上报，把
  "结构性零"和"窗口内未激发"分开。MCP payload 剥掉 `validation.per_column`
  （`fit_model.json` 保留）。
- **P2-C MGN / Crash 模板在 CPU 上构建时绕过 TE LayerNorm**（开发机容器冒烟
  37/38 唯一 FAIL 的根因）：PhysicsNeMo 2.0.0 `get_layer_norm_class()` 只看
  `torch.cuda.is_available()` 就返回 TE LayerNorm，TE 2.11 的 fuser 对 CPU 张量
  跑 CUDA 核（`CUDAGuardImpl initialized with non-CUDA DeviceType: cpu`）。
  两个模板在 `_build_inner` 期间按 `device` 设 `PHYSICSNEMO_FORCE_TE=0`
  （cpu 且 cuda 可见时），`finally` 恢复原值（未预设则 pop）；`runtime.layer_norm_backend`
  （`torch` / `te`）和 `cpu_te_layernorm_bypassed` 进 `metrics.runtime`，启动器
  `main()` 把它合并进 `result.runtime`。Crash 模板额外 `use_te=False`——Transolver
  走自己的 `use_te` 开关，不经过 `get_layer_norm_class`。
  `import_neural_operator.py` / `load_model.py` 走 builder 时把
  `builder_kwargs.device` 改成 `cpu`（导入器只做 CPU 冒烟 + ONNX）。冒烟里的
  `device: cpu` 保持不变，现在它是"CPU x CUDA 可见"的回归测试。
- **N5 `image=` 覆盖**（开发机有两个 PhysicsNeMo 镜像，`auto` 只认默认）：
  `run_training(..., image=...)` > `CAE_DOCKER_IMAGE` 环境变量 > 路由默认
  （`cae_docker.resolve_image()` 返回 `(image, source)`）；`auto` 按**解析后的
  镜像**是否在本地判定，note 的 pull 命令指向该镜像；`job.json.runner.image_source`
  = `parameter` / `env` / `default`。`route_feasibility` 的 `pull_command` 和
  `docker_status` 的 `recommended_image` 同源。
- **P3 `progress.json`**：`_Progress` 首写记 `started_unix`，后续实例（export /
  done / failed）沿用，`elapsed_s` 不再归零（MotorShaft 末态曾是 0.011 s）；
  写 `.tmp` 后 `os.replace` 原子落盘。
- **P3 超时文案**：`fit_surrogate` 在 rc=124 且 progress 有 phase 时，`error` =
  `"killed in {phase} rollout, {done}/{total} samples, S substeps after {timeout}s"`。
- **P3 veto / 预检给目标数**：真值预算不够时的 error 和 `deployable_vetoes`
  文案加 `S=4 needs about X s of truth budget (fit_surrogate timeout >= Y s)`。
- CI 首跑 Python 3.10 两个 job 的 mypy 失败（`route_f_projection.py` 极点搜索里
  `best_values` 被推断成一维 ndarray，而 `spla.eigs` 的返回在 3.10 的 numpy stub 下是
  任意形状）；显式标注 `np.ndarray`，运行时不变。

### Changed

- 更正记录：v0.25.1 本机复现夹具全是窄谱（G/lambda_dom <= 4e3），移位点规则碰巧
  成立，P1-A 没被抓到；v0.25.2 起单测夹具含一个宽谱系统。开发机 TEST_REPORT
  附录 §4 的 `cuda False` / "Driver not detected" 是旧探针 `docker run` 没带
  `--gpus all` 的产物，不是容器事实（探针已修）。开发机 TEST_REPORT 写的修法
  `layer_norm.TE_AVAILABLE = False` 与本包不同：本包按 PhysicsNeMo 文档用
  `PHYSICSNEMO_FORCE_TE=0`（每次 `get_layer_norm_class()` 读取，不改模块全局），
  且 Transolver 的 TE 走 `use_te`，需要单独关。

### 本机 MotorShaft 复跑（i9-12900H，Windows，无 Docker）

数据 `E:\demo\state_space`（186,527 阶，死输入 2/3，无死输出），三次只改 `timeout` /
`truth_substeps`，其余默认，`export_formats=onnx`。全部 `status: ok`、`deployable: True`、
`selected_order: 24`、deployables `LTI_ROM.mo`。

| 跑 | timeout / S（rule） | wall | est | rel_l2 / max / effective | order_scan effective 24/48/72 | 官方 72 阶 `krylov_rom` max / mean | unresolved / vetoes / warnings | progress `elapsed_s` |
|---|---|---|---|---|---|---|---|---|
| A | 1800 / 2（`wall_clock_budget`，预算 900 s） | 1092.6 s | 2.08e-5 | 1.40e-5 / 2.83e-5 / 4.91e-5 | 4.91 / 4.66 / 4.66 e-5 | 2.86e-5 / 1.29e-5 | 6 / [] / 2 | 1090.6 |
| B | 3600 / 4（`explicit_parameter`，预算 1800 s） | 1731.5 s | 9.73e-6 | 1.11e-5 / 1.95e-5 / 2.92e-5 | 2.92 / 1.25 / 1.25 e-5 | 9.82e-6 / 4.25e-6 | 6 / [] / 1 | 1729.5 |
| C | 5400 / 10（`wall_clock_budget`，预算 2700 s） | 3307.6 s | 2.41e-6 | 1.09e-5 / 1.70e-5 / 1.94e-5 | 1.94e-5 / 0.17e-5 / 0.17e-5 | 1.34e-6 / 5.85e-7 | 6 / [] / 1 | 3305.1 |

| 真值计时 | A | B | C |
|---|---|---|---|
| `truth_t_solve` / `truth_t_factor` / `truth_seconds` | 0.393 s / 110.0 s / 770.3 s | 0.410 s / 157.3 s / 1365.3 s | 0.390 s / 110.7 s / 3001.2 s |

`fom` 三跑相同：`slowest_time_constant` 395.31 s，horizon 2371.87 s（= 6/|最慢极点|；
v0.25.1 是 0.4165 s），`poles_source` `arpack_shift_invert_bracketed`，`pole_search` 4 轮：
sigma −14.43 → min|p| 14.406（v0.25.1 卡死在这一点）、−0.144 → 0.0338、−3.4e-4 → 2.53e-3、
−2.5e-5 → 2.53e-3。`dominant_poles` 8 个实极点 −2.53e-3 … −0.157。

读法：
- v0.25.1 同数据三跑 `max_rel_l2` = 6.69e22、horizon 0.4165 s、逐位相同。现在 horizon
  2372 s，`max_rel_l2` 有限且随 S 变化，24 阶在 1e-4 门槛下 deployable。
- est 随 S：S=2 → 4 → 10 为 2.08e-5 → 9.73e-6 → 2.41e-6（×2.1、×4.0）。48/72 阶的
  `max_rel_l2` 同时从 2.86e-5 → 9.8e-6 → 1.36e-6，与 est 同步下降，即 S=2 时高阶候选量到的
  "误差"里大半是真值自身的离散误差，这正是 est 进 `effective_relative_l2` 的理由；
  S=10 时 24 阶停在 1.70e-5，已是截断误差主导，真值分辨得开（est 2.4e-6 ≪ 1.7e-5）。
- 6 对 unresolved（Temp Amb1 / Temp Amb2 × 3 个温度输出）两跑一致，`truth_norm`
  4e-6 … 2e-5、`error_norm` ~1e-10：是窗口内未激发的通道，不是 P1-A 症状；已从
  `max_rel_l2` 剔除并点名。A 的另一条 warning 是 rel_l2 1.4e-5 低于 est 2.08e-5（未分辨），
  B 在 S=4 后不再出现。
- 官方 72 阶 `krylov_rom`（fidelity 100%）与我们的 72 阶在同一网格同一真值上 max 相同到
  第 4–5 位有效数字（基一致；S=10 时 1.343e-6 vs 1.3431e-6）；24 阶 S=4 时 max 1.95e-5、
  S=10 时 1.70e-5，同样远低于门槛。
- 时间线（本机）：load + basis + 极点搜索 ≈ 320–360 s；真值 ≈ 600 × S × t_solve +
  2 × t_factor（定尺式子，实测比它高 5–17%：A 770 s、B 1365 s、C 3001 s 对预算
  900 / 1800 / 2700 s）；其余 < 10 s。C 的真值比自己的预算多 11% 仍在 timeout 内，
  所以预算是规划数，默认的 2× 余量要留着。t_factor 在 B 跑时升到 157 s
  （笔记本热节流），README 的 timeout 配方按实测数给。

### Added

- `cae_docker.resolve_image()` / `cae_docker.image_pull_command()`。
- 测试：`test_route_f.py` 新增宽谱 n=4000 极点搜索、零输出列、全零真值、
  `dead_outputs`、`progress.json` 原子写与 `elapsed_s`、超时文案、veto 目标数；
  `test_route_d_template.py` 新增两模板 x cpu/cuda/auto x env 预设的 LayerNorm
  绕过单测；`test_route_d_docker.py` 新增 `resolve_image` 优先级、`auto` 对非默认
  镜像的三种判定、`run_training(image=...)` 透传。

## v0.25.1 - 2026-12-22（Route F 参考真值 BE→BDF2：墙钟预算、误差估计进 deployable、progress.json；Route D 冒烟可诊断性）

### Fixed

- Route F 大系统的参考真值从一阶隐式欧拉改为**二阶 BDF2 子步**
  （`route_f_projection.py` `step_response` / `reference_response`）。一阶格式
  的真值误差严格 ∝ 1/S，本机 n=1600 二维热模型（40×40 五点 Laplacian，
  dt=0.01，600 步，精确解用 `zoh_step_response`）实测：

  | S | 1 | 2 | 4 | 8 | 64 |
  |---|---|---|---|---|---|
  | BE | 1.76e-3 | - | 4.4e-4 | 2.2e-4 | 2.8e-5 |
  | BDF2 | 4.9e-5 | 1.2e-5 | 3.1e-6 | 7.7e-7 | - |

  同样每子步一次 sparse solve，S=4 时 BDF2 准 143 倍；BDF2 S=4 比 BE S=64 还准
  9 倍而耗时 0.21 s vs 3.05 s。opencode 在 n=10,000 热模型上按 0.55 s/solve
  外推 186k 阶 MotorShaft：BE 即使给 5.9 h 也只到 5e-5 量级，所以换格式而
  不是加预算。实现：两个 BE 半步（`I − h/2·A`，局部 O(h³)）启动，之后
  `(3I − 2hA)x_{k+1} = 4x_k − x_{k−1} + 2h·b`；两次 `splu`，每子步一次回代。
  `reference_discretization="bdf2_substeps"`；n ≤ min(1000, dense_limit) 仍是
  精确 ZOH（`exact_reference`）。
- 子步数不再由 Gershgorin 圆盘的 `wanted` 推（那只反映最快模态，与真值误差
  无关），改为**墙钟预算**：`splu` 后计时一次探针 solve，
  `S = clip(floor(budget / (steps × t_solve)), 1, 64)`，`truth_substeps_rule`
  = `wall_clock_budget`；显式 `truth_substeps=` 覆盖时 = `explicit_parameter`。
  预算来自新参数 `truth_budget_seconds`，`cae_fitting.py` 在 route F 未显式
  传入时按 `0.5 × fit_surrogate timeout` 传给脚本。新增**预检**：连一子步都
  放不进预算（`steps × t_solve + 2 × t_factor > budget`）立即返回
  `status: error`，消息带数字（"truth needs ≥ N s at 1 substep; raise timeout
  / lower steps / shorten horizon"），不再跑满 timeout 再被杀。
  `truth_budget_seconds` / `truth_t_solve` / `truth_t_factor` /
  `truth_budget_exceeded` / `truth_substeps_capped` 如实上报。
- `reference_error_estimate` 进 deployable 判定。每个候选用**同一 BDF2 格式**
  在 ROM 上跑一遍估真值误差（v0.25.0 的代理是 ROM 上 BE vs ZOH，参考格式换了
  之后它不再是正确代理；本机实测 est/gap：n=40 夹具 1.15、n=1600 fit 1.04）；
  `validation.effective_relative_l2 = max_rel_l2 + est`，`_select` 按 effective
  判门槛和排序；`est > threshold/2` 或 ROM 上 BDF2 发散无法解析 →
  `deployable_vetoes` 追加 "reference discretization error X cannot resolve
  threshold Y; raise truth_budget_seconds (or the fit_surrogate timeout) for more
  BDF2 substeps"。此前 v0.25.0 的 est 只 warning 不 veto，点输出那次报着
  "measured error is not resolved by the reference" 仍 `deployable=True`。
  `implicit_euler_deviates_from_package_by` 保留但改为 informational（它是给默认
  implicit Euler 的 Modelica 积分器的诊断，不再参与 deployable）。
- Route F 新增 `fit_dir/progress.json`：阶段 load / basis / truth / rollout /
  export / fit_complete / done / failed，truth 阶段每 10 个样本 flush
  `{phase, samples_done, samples_total, substeps, t_solve}`；`run_fitter` 失败
  时把 progress 内容并入 error payload（`progress` 字段）。超时被杀时能直接
  看到 "killed in truth rollout, 120/600 samples, S=4"，不再只有 log 尾巴。
- Route D 冒烟（`test_route_d_docker.py` MGN 段）：in-process
  `template._import_operator()` 探测改为 `python -c` 子进程（套件进程不再
  import GPU 栈，顺手排除一个变量）；等待 300 → 600 s；失败 detail 从只有
  log 尾巴改为 JSON `{status, runner, returncode, arch_ok, graph_ok,
  checkpoint, data_stats, result_error_tail(800), log_tail(400), waited_s}`。
  容器里失败的真实原因要靠这个 JSON 回传，拿到之前不按"二次导入"猜修。

### Added

- `cae_fit_common.ALLOWED_PARAMS["F"]` 新增 `truth_budget_seconds`（>0）、
  `truth_substeps`（None 或 ≥1）。
- `README.md` Install 段新增 "Skill install"：仓库根即 skill 目录，
  `cae-advisor-mcp` 入口与 cwd 无关；程序化改写 skill 文件用 Python
  `Path.write_text(encoding="utf-8")`，不要 PowerShell 管道（BOM /
  `-NoNewline` 吞字符）。
- 测试（`test_route_f.py`，29/29）：n=1600 热模型断言
  `err(BDF2,S=4) < err(BE,S=64)/4` 且 `< err(BDF2,S=1)/4`；
  `truth_substeps=4` → rule `explicit_parameter`、S=4、capped False、
  `0.2 ≤ est/gap ≤ 5`、est > threshold/2 → veto "cannot resolve"、
  `deployable=False`、effective == max + est、progress 末态 `fit_complete`；
  `truth_budget_seconds=1e-9` → `StateSpaceError` 含 "truth budget" 和
  "600 steps"；n=40 夹具检查改名 "budgeted BDF2 truth"。

### Changed

- 文档同步：`README.md` Route F 段；`HANDOFF.md` `metrics.projection` /
  `train_metrics` 字段表；`references/G2_ROUTE_SELECTION.md`、
  `G4_TRAINING_DISCIPLINE.md`（删掉 "Gershgorin bounds the BE substep size"）、
  `CASE_STUDIES_EXTENDED.md`（S11 注明 186k MotorShaft 行是旧 implicit-Euler
  真值测的、待重测，lesson 4 改写）；`cae_route_specs.py` Route F 文案；
  `test_route_f.py` 两处把 fixture 真值说成 implicit Euler 的过期注释。

### Not verified here

- MotorShaft 186k 本体：本机没有该数据，"0.55 s/solve" 和 "BDF2 S=4 → 22 min"
  是 opencode 在 n=10,000 热模型上测的常数外推，阶数不变但误差常数会不同。
  需开发机用默认 timeout 跑一次，回传 `truth_seconds` / `truth_t_solve` /
  `reference_error_estimate` / `effective_relative_l2`。
- opencode 提的 "S=8 est ≤ 3e-7" 是 n=10,000、dt=0.01 的数字；本机 n=1600
  夹具 dt 不同，不可硬套，所以测试断言的是 est/gap 比值而不是绝对值。
- Docker 容器里 Route D MGN 失败的真实原因：本机没有 Docker，
  `test_route_d_docker.py` 的 JSON detail 要等开发机回传。同时请把
  `cae_docker_probe.py` 的输出块（`runtime{cgroup_cpu_quota, thread_pools}`
  和镜像内栈版本）附进 TEST_REPORT.md。
- MGN e2e 本机仍 SKIP（torch_scatter 残缺），由 CI `mgn-cpu` job 覆盖。

## v0.25.0 - 2026-12-22（opencode v0.24.1 九条清单：首用即撞的 3 个 bug、按字段的预检契约 v2、Route F 参考误差估算、CI 真跑 MGN）

### Fixed

- 内置模板 `requirements.txt` 里的发行版名字：`physicsnemo>=2.0` →
  `nvidia-physicsnemo>=2.0`（PyPI 上没有叫 `physicsnemo` 的发行版，照着装 pip
  直接报错）；`torch_scatter` → `torch-scatter>=2.1` 并注明 torch-scatter 的 wheel
  只在 PyG index 上（`pip install torch-scatter -f https://data.pyg.org/whl/torch-<ver>+<cpu|cu...>.html`）；
  torch_geometric 以发行版名 `torch-geometric>=2.4` 列出。没有用
  `nvidia-physicsnemo[gnns]`：那个 extra 拉 natten（要编译）、wandb、mlflow、
  torch-sparse、torch-cluster，远超模板需要。测试断言 `nvidia-physicsnemo` 存在
  且没有裸 `physicsnemo>=`。
- smoke 套件崩溃隔离：某个测试模块的 `run(ctx)` 抛异常时，记一条带完整
  traceback 的 FAIL，继续跑完剩余模块；末尾打印 skip 名单（带原因）；新增
  `--only a,b` 只跑指定模块。此前一个模块崩溃会让整个套件在那里停住。
- 模板声明运行时依赖：两个内置模板顶层 `extra_runtime_requirements` 字面量，
  `import_fit_result` 用 AST 读它（不执行模板代码），合并进
  `inference/requirements.txt` 和 manifest `runtime_requirements.packages`，
  `source` 标 `observed_imports+template_declared`。此前 torch-scatter 只在
  physicsnemo 内部 import，静态扫描看不到，包里的 requirements 漏掉它，部署机
  照着装就 import 失败。模板声明里带版本约束的条目（两个模板都声明
  `warp-lang<1.13`：PhysicsNeMo 2.0 的 radius search 在 import 时读
  `wp.context.Device`，Warp 1.13 移除了 `context`，而 physicsnemo 对 warp 只写
  `>=1.5.0`）覆盖扫描到的裸名，且不作为 nvidia-physicsnemo 的依赖被剪掉：上界是
  API 兼容约束，不是训练机的版本，`inference/requirements.txt` 原样写入。
  `scaffold_training` 写给训练环境的 `requirements.txt` 同步带上同一个上界，
  否则 pip 装的训练环境会在同一个 import 上失败。
- `route_d_precheck.py` 重写，按**字段**比较时间戳集合。此前只比较样本级的
  并集：某个字段少导出一步完全不可见，直到训练时 `_load_vtp_sample` 才抛错，
  而且 `job_status` 的 log tail 是空的（模板不写 stdout），用户只能看到
  `status: failed, rc=1`。现在契约 v2 新增 `fields`、`reference_field_times`、
  `field_inconsistent[{sample, field, kind, missing, extra}]`（kind ∈
  missing_step / extra_step / field_absent / extra_field）和
  `scan{method, seconds, fallback_samples}`；旧字段 `inconsistent` 保留，这是
  新增字段，不是破坏性变更。扫描改为流式 XML 标签读取（1 MB 块，只看标签名
  和 `Name` 属性，不解析二进制）：10 样本 × 300k 点 × 12 步 = 590 MB 的数据集
  0.29 s（1212 MB/s）对 pyvista `pv.read` 5.1 s，结果一致；多 Piece 或没有
  `Name` 的文件才回退 pyvista，`scan.method` 记录走了哪条路。
  `scaffold_training` 新增 `precheck_timeout`（默认 900 s，`>=1`）。
- 模板报错与预检对齐：`_load_vtp_sample` 的缺步错误带
  `sample / field / missing / field_steps / selected_steps / time_index`，并给出
  补救路径（补齐导出、`fields=<subset>` 或 `time_index=<单步>`）；跨样本不一致
  带 `reference_name` 和双方 per-field steps。预检、模板、scaffold 三处对同一个
  夹具报同一个样本和字段，有测试锁定。
- CHANGELOG v0.23.4 对 `implicit_euler_deviates_from_package_by` 的描述改为
  "recorded (informational)"，与代码一致：它不参与 `deployable` veto，veto 只看
  `samples_per_fastest_period`。
- `_state_space.py`：没有 `A_format` 的对称方阵放行（CSR 和 CSC 的 indptr 长度
  相同，对称矩阵两种读法结果一样，此前被当作歧义拒绝）；bsr 构造失败包成
  `StateSpaceError`；`shape` 不是二维时明确报错。
- Route F `projection` 新增 `reference_error_estimate`：真值是 backward-Euler
  子步时，用同样的子步数把选中 ROM 做 BE rollout，与它自己的精确 ZOH 比较，
  作为参考自身离散化误差的代理（ROM 紧跟 FOM，所以 ROM 上的 Euler-vs-ZOH
  差距是 FOM 同一差距的合理估计）。heat 夹具：估算 9.36e-05 对 FOM 真实
  gap 9.46e-05。精确真值或 rollout 发散时为 `None`。`model.warnings`：
  `truth_substeps_capped` 时提示真值比目标 `|p| h` 粗；估算值大于
  `validation.relative_l2` 时提示"测到的误差被参考自身的误差淹没，未分辨"。
  `deployable_vetoes` 不动。`fit_surrogate` 透传 `warnings`，`status=ok` 时顶层
  `warning` 也带这句话（此前只有 `not_deployable` 才有 warning）。
- CI 新增 `mgn-cpu` job（ubuntu / Python 3.11）：torch 2.6.0 CPU +
  `nvidia-physicsnemo>=2.0,<2.1` + `tensordict<0.15` + `warp-lang<1.13` +
  `torch_geometric` + PyG index 上的
  `torch-scatter` 预编译 wheel，先断言 `graph_types.PYG_AVAILABLE`，再跑
  `--only route-d-template,route-d-docker`。此前没有任何 CI job 同时装 torch 和
  physicsnemo，GeoTransolver 和 MeshGraphNet 两条 e2e 在 CI 里永远是 SKIP，只有
  本机手工跑过；现在两条都在 CI 真跑（训练 1 epoch → import → 包内 predict）。
  两个 pin 都是这个 job 撞出来的：首轮 `tensordict>=0.10` 解析到 0.16（要求
  torch>=2.11 nightly），pip 把 torch 换成 547 MB 的 CUDA 构建并拖进
  cuda-toolkit 13，磁盘爆掉；`tensordict<0.15` 后 torch 2.6 保住，安装通过，
  但 `graph_types` import 时在 `_warp_impl.py` 访问 `wp.context` 失败
  （pip 装的是 warp-lang 1.20.1）；`warp-lang<1.13` 修掉，断言块加了
  `hasattr(wp, "context")` 把这个契约钉在 CI 里。

### Changed

- `manifest.inference.runtime_requirements.source_note` 每段带上它解释的 `source`
  分段名（`static_imports: ... + template_declared: ...`），与 `source` 字段按 `+`
  一一对应。v0.25.0 新加的 MGN e2e 断言 `"template_declared" in source_note` 此前
  从没在 CI 跑到（job 死在安装步骤），第三轮才暴露：文案写的是 "template
  declares"，不含字面量。现在段名就是契约的一部分。
- `scaffold_training` 新增 `precheck_timeout: int = 900`。
- `run_smoke_tests.py` 新增 `--only <module>[,<module>...]`。
- mypy 修掉上一版遗留的 8 个类型错误（`_state_space` 的 shape 元组、
  `cae_route_d` 的 `detail` 复用、`import_neural_operator` 的 AST 分支和
  list/tuple）。

### Not verified here

- MGN e2e 本机仍 SKIP（本机 torch_scatter 残缺，`PYG_AVAILABLE=False`），由 CI
  `mgn-cpu` job 覆盖；本机没有 Docker，Docker 路径仍只在 CI 和开发机验证。

## v0.24.1 - 2026-12-22（`runner="auto"` 不再隐式拉取镜像；Route D smoke 不再因首个作业失败而中止）

### Fixed

- v0.24.0 的 CI（11 个 job）全部挂在 Smoke suite，根因是 `run_training(runner="auto")`
  的回退规则："原生栈不完整 + Docker daemon 可达"就走 Docker。GitHub 的 ubuntu 和
  windows runner 都自带 Docker 但没有 PhysicsNeMo 镜像，于是 `auto` 对每个测试作业
  隐式执行 `docker run` 去拉多 GB 镜像：ubuntu 上拉取挂住直到测试 30 s 超时，Windows
  上 `docker run` 立刻失败且不写 `result.json`，随后 `test_route_d.py` 末尾无条件读
  `result.json` 抛 `FileNotFoundError`，整个套件中止。这也是设计问题：`auto` 不该在
  调用方不知情时触发大流量下载。现在 `auto` 只在 daemon 可达 **且镜像已在本地**时
  走 Docker；daemon 可达但镜像缺失时保持原生启动（`train.log` 带出真实的 import
  错误），note 写明 `docker pull ...` 和显式 `runner="docker"` 两条路；`runner="docker"`
  仍是允许隐式拉取的显式路径。
- `route_feasibility["D"].execution_mode` 与 `auto` 的实际行为对齐：原生可行 →
  `native`；否则 daemon 可达且镜像已在本地 → `docker`；否则 `None`。
  `feasible_via_docker` 仍表示 daemon 可达（拉镜像即可用），`feasible` 不变。
  `env_probe.docker_note`、`plan_training` 的 `reason` / `gaps` / `docker_needed`
  同步：镜像未拉取时明确写出拉取命令和 `runner="docker"`，不再提示 "pull first"
  却又声称 `auto` 会走 Docker。
- `test_route_d.py`：首个 Route D 作业失败时记录一条带 `train.log` 尾部的 FAIL 并
  结束该模块，后续模块继续运行；此前会在复制作业 / 读 `result.json` 时抛异常，
  整个 smoke 套件中止且看不到失败原因。
- 新增测试 `runner='auto' never pulls`：假 Docker 以 `state/no_image` 标记模拟
  "daemon 可达、镜像缺失"，断言 `auto` 保持 native、note 含拉取命令、
  `execution_mode` 为 `None`、`feasible_via_docker` 为 `True`。
- MGN 模板的运行时探测测试原先只接受 `torch_scatter` 这一种缺失文案；
  CI 的 no-mcp job 有 torch 没装 PhysicsNeMo，模板正确报出 "physicsnemo is
  required" 却被判 FAIL。现在断言放宽为"解析出 MeshGraphNet，或错误点名
  physicsnemo / torch_geometric / torch_scatter / MeshGraphNet 之一"。
- `SKILL.md` 的 `version` 从 0.23.0 补同步到 0.24.1（v0.24.0 漏改）。

## v0.24.0 - 2026-12-22（Route D Docker 执行路径 + 内置 MGN 模板 + time_index=all 预检）

### Added

- Route D Docker 执行路径。开发机有 PhysicsNeMo 镜像
  `nvcr.io/nvidia/physicsnemo/physicsnemo:26.03` 但没装原生栈时，`env_probe` /
  `route_feasibility` 只看原生库，直接判 D 不可行，录制视频时就卡在这里。
  现在 `route_feasibility["D"]` 拆成 `feasible_native` / `feasible_via_docker`，
  `execution_mode` 指明 `run_training(runner="auto")` 会选哪种；`env_probe`
  返回 `docker`（CLI、daemon、本地 PhysicsNeMo 镜像、`pull_command`）、
  `docker_available`、`docker_daemon_reachable`、`execution_modes` 和一句话
  `docker_note`；`refresh_docker=True` 在 Docker Desktop 启动或镜像拉取后重新
  探测（只缓存 ok / missing，失败会重试）。三种状态都有说明：原生可用时
  Docker 是可选项，原生缺失时写明镜像和拉取命令，两者都没有时点名缺哪些
  包、Docker 为什么不可用。
- `run_training(job_dir, runner="auto"|"native"|"docker", docker_gpus="all")`：
  `docker` 写 `config.docker.json`（作业挂 `/work`，数据只读挂 `/data`，作业
  目录外的入口只读挂 `/entry`），以同样的 detached 方式启动
  `docker run --rm --name <job> [--gpus ...] --ipc=host -v ... -w /work <image>
  python /work/train.py ...`；`job.json` 记录
  `runner = {mode, image, gpus, container, executable}`。`auto` 在原生栈完整时
  走原生，否则回退镜像；两者都没有时仍原生启动，让 `train.log` 带出真实的
  import 错误。Docker 训出的作业 `import_fit_result` 在同一镜像内跑导入器；
  `cancel_training` 先 `docker kill <container>`，只在 CLI pid 身份已知时才发
  信号。`runner="docker"` 而 daemon 不可用是带 `install_hint` 的结构化错误。
- 内置 `architecture="mgn"` 模板（`route_d_templates/mgn.py`）：MeshGraphNet
  跑在对称、无自环的 k-NN 点图上（`k_neighbors`、`message_passing_steps`、
  `n_hidden`、`n_layers`、epochs），逐通道归一化，Adam + cosine，按参数向量
  划分留出集，写出 Route D 交付契约和 `data_stats.pt`，`architecture.json`
  带 `graph` 块。没有 torch_geometric / torch_scatter 时模板点名缺什么并指向
  `run_training(runner="docker")`；`requirements.txt` 列出这两个包。
- `scaffold_training` 的 `time_index="all"` 预检：每个 VTP 样本必须带相同的
  时间步和点数（`route_d_precheck.py`，只依赖 pyvista）。不一致拒绝 scaffold，
  带上参考时间步和出问题的样本；`npz` 输入报 `unsupported`（本身只有一条
  时间轴），不再误报警告；预检不可用是 warning，不会静默通过。
  GeoTransolver 模板在数据加载时再做一次同样的检查。
- 训练 runner 的线程 / cgroup 限制：`OMP/MKL/OPENBLAS/NUMEXPR` 默认取 CPU
  配额（cgroup quota 或 affinity），调用方已设置的值不覆盖；看不到配额时
  什么都不设，保留库默认值（否则 Windows 会被钉成单线程）。`result.json`
  记录 `runtime`。

### Changed

- `plan_training` 的 Route D `commands.docker_argv` 显式运行
  `/work/train.py`，不依赖 `-w`；内置模板也返回 `native_argv` / `docker_argv`。
- `env_probe` compact 增加 `docker_daemon_reachable`。

### Not verified here

Docker 路径用一个替身 `docker` CLI 验证（参数列表、挂载、容器路径翻译回
宿主），本机没有 Docker，没有跑过真实容器、GPU 标志和 Linux 文件属主。
开发机需要确认 `--gpus all`、`--ipc=host`，以及容器写到 `/work` 的文件宿主
用户可读（Linux 下容器以 root 写出的文件需要 chown）。

## v0.23.4 - 2026-12-22（opencode v0.23.3 评审修复）

### Fixed

- Route F validation truth, N1: the FOM reference and every candidate were
  advanced with the same backward Euler on a grid sized by the slowest pole
  alone, so for `omega * dt >> 1` both were over-damped identically, the
  error cancelled and `validation.relative_l2` measured how alike two BE
  rollouts were, not how accurate the shipped (exact-ZOH) ROM was: a 5 %
  structure was reported at 2e-4 against a true 2e-2, unstable Krylov
  candidates at 2.4e-9. Now the grid is capped at
  `dt <= 2 pi / (20 * omega_max)` (up to 50,000 steps), FOMs up to 1000
  states use the exact ZOH response as truth, larger ones backward-Euler
  substeps with `|p| h` near 0.02 within a 40,000-solve budget; candidates
  are advanced with `discretize_zoh`; the spectral abscissa is checked
  before any rollout; fewer than 10 samples per fastest period is a
  `deployable` veto, while `implicit_euler_deviates_from_package_by` is
  recorded for Modelica integrators that default to implicit Euler
  (informational). `projection`
  reports `samples_per_fastest_period`, `reference_discretization`,
  `truth_substeps_per_sample` and `truth_substeps_capped`.
- Route F, N2: default parameters on a zeta = 5 % structure crashed the
  whole fit (`ValueError: array must not contain infs or NaNs` from
  `lu_solve`): the Krylov path had no exception guard and rolled out the
  unstable candidate the new `auto_full_order_minus_one` default produced.
  Unstable candidates are skipped before the rollout, the Krylov path has
  the same guard as IRKA, and `step_response` raises `StateSpaceError` on
  the first non-finite state.
- Route F loader, N3: a sparse matrix without `<key>_format` was always
  read as CSC, so a non-symmetric CSR `A` was silently transposed and a
  rectangular CSR `B` crashed in scipy; sparse `D` was not densified. The
  format is inferred from the indptr length, a square matrix is refused
  with a request for `A_format`, and `D` is densified like `B`/`C`.
- Route F, N4: the fallback shift ladder started 0.1 % left of the dominant
  pole, which was accepted first and collapsed the basis (order-6 relL2
  0.92 against 0.18 for the halved shift on the integrator fixture). The
  halved shift comes first, every attempt is recorded with its column
  count, and the widest basis wins when none reaches the wanted width.
- Route F, N6: orders dropped by the full order or by the basis width are
  recorded in `orders_dropped` instead of vanishing.
- Route D, N7: `run_training` on a finished job now explains how to rerun
  (copy the job directory, or set `job.json` status to `failed` and remove
  `result.json`).
- `result_contract.finite_numbers` never cleaned a NaN or inf (the identity
  comparison was always false); it now uses `np.isfinite` and handles
  tuples.
- Route F, found while re-running the 10,000-state heat baseline: ARPACK in
  regular mode (`which="LR"`/`"SR"`) never converges on a clustered
  spectrum and burns its default `maxiter = 10 n` restarts, 13 minutes per
  call, before `fom_poles` gave up; the horizon then came from Ritz values
  of a possibly unstable candidate. Large sparse FOMs now search the
  dominant poles with shift-invert around a point just left of the origin
  (`maxiter` 1000; 0.05 s on the heat model, poles to 1e-15), bound `|p|`
  by Gershgorin discs instead of a second ARPACK call, and size the horizon
  from the FOM's own poles. `step_response` also crashed with a dense `A`
  larger than `irka_dense_limit` (`ndarray.tocsc`).

### Changed

- Route D portable package requirements, N5: the `sys.modules` difference
  wrote 16 unrelated entries (`Cython`, `gmpy2`, `pyOpenSSL`, `bcrypt`,
  ...) with the dev machine's version floors into `inference/requirements.txt`.
  Requirements are now computed from a static import scan of
  `model/builder.py`, `load_model.py`, `predict.py` and the architecture
  module (`manifest.runtime_requirements.source: static_imports`; the
  observed-module scan remains the fallback), the tested version is
  recorded as `version_tested`, and no `>=` floor is written.
- `cae_fit_common.fit_metrics` passes `deployable_vetoes` through.

### Verified

- Full suite 196/197, 1 posix skip, 0 fail; `test_route_f` 26/26.
- zeta = 5 %, n = 20: reported 0.0155 against the exact ZOH truth (gap
  0.0), 20 samples per fastest period; the default parameters return
  `not_deployable`, never an error.
- n = 10,000 sparse heat conduction: 5 s wall (26 minutes in ARPACK before
  the fix), ROM against the analytic step response 9e-9, DC gain 1e-16;
  the reported 4.7e-7 is the BE truth's own error, i.e. conservative.

## v0.23.3 - 2026-12-21（opencode v0.23.2 评审修复）

### Fixed

- Route F loader, P1-1: `standardize()` crashed with `AttributeError` for a
  dense `A` together with a non-identity `E` (`dia @ ndarray` returns a
  dense array, which has no `.tocsc()`); only the `dense_solve` branch
  wrapped the product. The `row_scaling` branch now wraps both products in
  `sp.csc_matrix`. The layout is documented for `.mat`/`.npz`/`.red`, but no
  fixture had ever carried such an `E`, so the path had never run.
- Route F loader, P1-2: the `A_data`/`A_indices`/`A_indptr`/`A_shape`
  branch was unreachable (the loop skipped a key before looking for its
  prefixed form), and a file written by `scipy.sparse.save_npz` itself
  (unprefixed keys, `format` stored as bytes) was refused with "does not
  contain A/B/C". Both layouts load now (csc/csr/bsr; coo and dia name the
  supported formats in the error), and membership is tested through
  `payload.files` rather than `payload.get`.
- Route D, P2-1: a copied job directory wrote its result, checkpoint and
  metrics into the directory named by the inherited `config["job_dir"]`,
  while the copy itself was finalized as `failed` with `returncode: 0` and
  no error. The runner takes `--job-dir`, `run_training` always passes the
  launched directory, records the override in `result.json`
  (`job_dir`, `job_dir_override`) and in the returned note, and regenerates
  an outdated `train.py` from the current runner before launching.
  `_finalize` now states why an attempt without a `result.json` error
  counts as failed ("training process exited with code N without writing
  result.json", ...).
- Route F, P2-2: the fallback shift was the real part of the dominant
  stable pole, i.e. exactly a full-order pole; SuperLU factors that matrix
  without raising, the solves return noise, the basis collapses and the
  user was told to lower the order. Every factorization now checks
  `min|diag(U)| / max|diag(U)|` against 1e-12 and treats a smaller ratio as
  singular; the fallback candidates sit left of the pole (`sigma -
  max(1e-3|sigma|, 1e-6)`, then `sigma - max(1e-2|sigma|, 1e-5)`, then
  `sigma / 2`); every attempt is recorded in `shift_attempts`; the final
  error lists the attempts. An explicit `shifts=` gets the same guard.
- Route F, P3-1: `horizon_from_poles` used `|Re p|` only, so an undamped
  oscillator (purely imaginary poles) fell to `default_horizon_no_poles`
  and reported a 9.4% error over 1 s of a 12.6 s period. Undamped poles
  (`|Re p| <= 1e-12 |p|`) now contribute `factor / |p|`. Damped poles keep
  the decay-time rule on purpose: `|p|` for a lightly damped mode would
  shrink a 600 s horizon to about 12 s, which is the wrong direction.
- Route F, P3-2: a small FOM (n=5) with the default ladder `24,48,72`
  failed with "every requested order >= the full order". Without an
  explicit `orders` parameter the ladder is `[n-1]` and the result records
  `orders_rule = auto_full_order_minus_one`; an explicit `orders` that is
  too large is still refused.
- Route D, P2-3: the portable package declared only `torch>=2.0` and
  `numpy>=1.24` although the GeoTransolver builder imports `physicsnemo`
  at inference time, so a clean environment installed from the package
  could not run `predict.py`. `import_fit_result` diffs `sys.modules`
  across the build and the forward smoke, maps the new top-level modules
  to distributions, drops the torch dependency closure and the modules
  shipped inside the package, keeps only roots, and writes them to
  `inference/requirements.txt`, `manifest.inference.runtime_requirements`
  and the model card. The static `neural_operator_inference/requirements.txt`
  is removed; the file is generated per package.

### Added

- CI job `wheel-install` (ubuntu, Python 3.12): builds the wheel, installs
  it, asserts that `cae_surrogate_advisor` resolves inside site-packages,
  and runs the full suite from outside the checkout with
  `CAE_SMOKE_TEST_INSTALLED=1`. In that mode `smoke_lib` takes every script
  path from the installed package and refuses to run if the import fell
  back to the checkout. README and HANDOFF now require this job (and every
  other) green before a tag is created; v0.22.0, v0.23.0 and v0.23.1 were
  tagged on red CI.
- Route F result fields `shift_attempts` and `orders_rule`; Route D result
  fields `job_dir` and `job_dir_override`; runner flag `--job-dir`.

### Deferred

- `time_index=all` timestamp consistency is still checked at training time
  only, not when the job is scaffolded.
- Docker thread and cgroup limits (`OMP_NUM_THREADS` from the cpu quota or
  `sched_getaffinity`) and a `runner` option for `docker exec`.

### Verified

- Full suite from the repository with every library installed: 190 pass / 1
  skip (posix only) / 0 fail. ruff, pyflakes and mypy (69 files) clean.
- Full suite against a `pip --target` install of the built wheel, run from
  outside the checkout: 190 pass / 1 skip / 0 fail.
- Route F: 18 layout combinations (six storage layouts x no E / diagonal E
  / dense E) load; a 12th-order integrator-plus-real-pole system leaves the
  singular default shift 0 for `dominant_stable_pole_offset_left` and fits
  `orders=8`; `krylov_basis` with a shift on a full-order pole raises
  "numerically singular" (pivot ratio 1.8e-15); the undamped horizon is
  12.0 s; n=5 selects order 4 automatically; explicit `orders=24` is still
  refused.
- Route D: a copied job with a stale `job_dir` and a dead pid completes,
  writes into the copy, leaves the original untouched and reports the
  override. The GeoTransolver package lists `nvidia-physicsnemo>=2.0.0` and
  17 root dependencies with `unresolved_modules: []`.

## v0.23.2 - 2026-12-21（v0.23.0 CI 补丁，第二条）

### Fixed

- The second v0.23.0 CI blocker, hidden behind the first one because the
  suite aborted: `test_adapters` imports every script under `scripts/` as a
  package member, and the Route D template
  `route_d_templates/geotransolver_crash.py` (added in v0.22.0) imports torch
  at module level. The CI `smoke` and `adapters` runners do not install torch,
  so the `ModuleNotFoundError` aborted the suite. The check now skips a module
  only when the missing import is a library registered in
  `cae_runtime.LIBRARY_SPECS` (torch, pyMOR, EZyRB, ...) and reports the skips
  in the check detail. A bare import of a sibling module (`result_contract`,
  ...) is not in that set and still fails the check as the package-member
  regression it is; `export_formats/torch_model.py` keeps its explicit
  exclusion because it exits with `SystemExit` instead of raising.
- Recorded late: CI has been red on every `smoke` / `adapters` job since
  v0.22.0 (`17fdd99`, the commit that introduced the template); v0.21.1 was
  the last green run. v0.22.0 and v0.23.0 were released on local results only,
  and the v0.23.1 fix exposed this second blocker.

### Verified

- Simulated CI `smoke` environment (torch, pyMOR, EZyRB, PyDMD and SMT hidden
  from the test process and every subprocess through a `sitecustomize` on
  `PYTHONPATH`, launched from the repository root like CI): 158 pass / 22
  skip / 0 fail; `scripts import as package members` imports 33 modules and
  records the one torch-dependent template as skipped.
- Full suite with every library installed: 182 pass / 1 skip / 0 fail, the
  import check imports all 35 modules with nothing skipped. ruff, pyflakes
  and mypy clean.

## v0.23.1 - 2026-12-21（v0.23.0 CI 补丁）

### Fixed

- `test_route_f` without pyMOR aborted the whole smoke suite on every CI
  runner that has the MCP SDK installed: all `smoke` and `adapters` jobs of
  v0.23.0 were red for this reason, only the `no mcp SDK` job was green. The
  IRKA refusal check assumed `fit_surrogate(route="F", params="method=both")`
  returns a dict, but with the SDK present the MCP wrapper raises
  `ToolError` carrying the same JSON payload. The check now accepts both
  forms, as `test_route_fits` already does. The branch had never run on the
  development machine because pyMOR is installed there.

### Verified

- `test_route_f` with pyMOR hidden from the test process and its fitter
  subprocesses (`sitecustomize` on `PYTHONPATH`): 15 pass / 0 fail; with
  pyMOR visible: 15 / 0. ruff, pyflakes and mypy clean on the changed file.

## v0.23.0 - 2026-12-21（Route F 从 plan-only 变为可执行 + Route D 模板 P1）

### Added

- Route F is executable: `fit_surrogate(route="F", data_dir=...)` takes a
  first-order state-space model (`A`/`B`/`C`[/`D`][/`E`]) as MAT v5/v7,
  `.npz` (dense or CSR triplets) or a Twin Builder ROM Builder `.red`
  container, and runs `scripts/route_fits/route_f_projection.py` in a
  subprocess. `method` is `krylov` (default, scipy `splu` only), `irka`
  (pyMOR) or `both`; `orders` is the candidate ladder, default `24,48,72`).
  `g0_audit` proposes the ladder in `next_step` (powers of two below the
  full order for small systems, `24,48,72,96` otherwise) with
  `method=both` and a note on when to use Krylov only. Every candidate is validated
  against the full-order unit-step response (implicit Euler on the FOM,
  horizon `6 / slowest stable pole`, 600 steps), unstable candidates are
  rejected, and the smallest order under `deployable_rel_l2` (1e-4) is
  selected. `order_scan` keeps every candidate with `spectral_abscissa`,
  relL2 and the IRKA convergence record. The result is packaged through
  the existing `continuous_lti_state_space` exporter (npz / ONNX / torch /
  Modelica) and `LTI_ROM.mo` is copied into `package/model/` via the new
  `deployables` list.
- IRKA: dense up to `irka_dense_limit` (3000), Krylov stage basis
  (`irka_stage_factor` 2.0) beyond it; `irka_projection="orth"` leaves
  `E != I`, so the generalized form is returned to standard form with a
  linear solve and the candidate is rejected when `cond(E) > 1e12`; real
  shifts on real matrices give complex Krylov columns, the real part of
  the basis is used; a failed candidate is reported with its `error` and
  the ladder continues.
- G0: new kind `state_space_lti` for `.mat` / `.npz` / `.red` inputs;
  `scripts/state_space_audit.py --dir <dir>` reports order, matrix shapes,
  sparsity, `E` form, sample time, pole range, dead inputs and the vendor
  ROM fidelity table read from the ROM Builder manifest (`project_config.json`
  + `project_data.json` + npz payload + `project_model.json`); input /
  output names come from the dataset labels, aliases or the vendor
  fidelity table. A `.red` is a vendor container: its ROMs are advisory
  baselines, not pyMOR state.
- `official_comparison` for Route F simulates the vendor ROMs found in the
  `.red` container on the same unit-step horizon (`status`: `compared` /
  `no_vendor_baseline` / `missing`, `best_max_rel_l2`); the nominal
  fidelity from the manifest is kept next to the simulated relL2.
- Dead inputs: zero columns of `B` are listed in `dead_inputs`, get
  `selected_order: 0` and `dead_input: true` in `channels`, and are
  excluded from the validation metric.
- MAT v7.3 (HDF5) files are refused with an actionable message (export
  `A/B/C[/D][/E]` as `.npz` or re-save as MAT v5/v7) instead of a scipy
  `NotImplementedError` traceback.
- Planning: `plan_training(route="F")` is `executable: true` with
  `commands.mcp.tool == "fit_surrogate"`; `auto_route` accepts `.mat` /
  `.red` files and the `state_space_lti` kind; sample count and parameter
  count for a state-space input are read from the matrices (`order`,
  `inputs`, `outputs`) instead of being reported as gaps; `loss_design`
  and `acceptance_checklist` describe the step-response validation and
  the order scan; F counts as a scalar-output route.
- Route D built-in template (`geotransolver_crash`): non-numeric keys in
  `params.json` (`material`, `note`, ...) are skipped and listed in
  `ignored_param_keys` instead of being cast to `float` and failing the
  sample; `params_names` holds the numeric keys only.
- `surrogate_inference.py`: when `time` is omitted the LTI predictor uses
  the exported `sample_period`, so the package CLI needs no explicit time
  grid for state-space models.
- `result_contract.finite_numbers` is public and `write_fit_result` runs
  the model through it, so a NaN in a fit result no longer raises inside
  `json.dumps(allow_nan=False)`; `_dataset._scaled_norm` makes the shared
  relative-L2 helpers overflow-safe for 1e5-scale outputs.
- S11 (Route F projection ROM: synthetic n=40, `demo_beam2D.red` 73
  states, `MotorShaftFull.mat` 186 527 states) in
  `references/CASE_STUDIES_EXTENDED.md`, with the vendor ROM comparison
  and the IRKA / shift / discretization lessons.
- `HANDOFF.md`: Route F calling contract, params table and return keys;
  G0 / G2 / G4 updated for state-space inventory, executable Route F and
  projection-ROM discipline.

### Changed

- Route F route spec: `min_packages` is `numpy + scipy` (the default
  Krylov path); pyMOR moves to `optimal_packages` and `primary_packages`,
  so a machine without pyMOR plans F as feasible with a "primary stack
  missing" hint, which matches `missing_libraries("F", "krylov")`.
- `modelica_lti_source` is shared by the Route C LTI exporter and Route F.

### Fixed

- `plan_training` no longer appends the "route F is plan-only" gap.

### Verified

- Windows full regression: **182 PASS / 1 SKIP / 0 FAIL (183 checks)**
  (167 before). The single skip is the POSIX `os.kill` fallback case,
  covered by the Linux CI job.
- ruff, mypy (**69 source files, no issues**), pyflakes and compileall
  clean.
- Route F on real data: `demo_beam2D.red` (73 states) selects Krylov r=8
  at 6.3e-9; `MotorShaftFull.mat` (186 527 states, 464 s for both methods
  and four orders) selects Krylov r=24 at 8.8e-6; vendor AKSA 72 states
  4.6e-9 reported alongside. Package `predict.py` vs exact-ZOH FOM on the
  synthetic fixture 1.0e-6.
- Not verified here: `.red` containers from other ROM Builder versions
  (only the Simcenter 2404 demos were available); IRKA beyond the stage
  basis on systems above the dense limit was run, but not its `biorth`
  projection.

## v0.22.0 - 2026-12-21（SHIFT-Crash 反馈：内置 Route D 模板 + 报告诚实性）

### Added

- Built-in Route D template: `scaffold_training(architecture=
  "geotransolver_crash")` copies `entry_geotransolver_crash.py` into the job
  and needs no `training_entrypoint`. It reads crash-style VTP sample
  folders (`params.json` + `<field>_t<time>` point arrays) or an advisor
  npz, builds `physicsnemo.experimental...GeoTransolver` (falling back to
  `physicsnemo.models.transolver.Transolver` on older PhysicsNeMo), trains
  with physical-unit targets scaled by per-channel RMS, and writes
  `progress.json` per epoch. `metrics.json` records `deployable` against
  `deployable_rel_rmse` (default 0.05), per-channel RMSE / rel-RMSE, the
  operator actually used (`training.operator`, `operator_family`) and the
  history. `architecture.json` carries per-axis `input_ranges` and a
  256-point `example_input`, so the importer runs a real forward smoke.
  `time_index=-1` (default) trains the last frame, `time_index=all` trains
  every frame as `[N, T, C]`.
- `run_training` / `job_status` surface the entrypoint's `progress.json` as
  `progress` (`epoch`, `epochs`, `epoch_time_s`, `elapsed_s`, `loss`,
  `val_loss`) plus the advisor-derived `projected_total_s = epoch_time_s *
  epochs`. The 25-minute budget that buys one crash epoch is now visible
  before the first epoch ends.
- `HANDOFF.md`: a return-key table for `run_training`, `job_status`,
  `cancel_training` and `import_fit_result`. The state key is `status`
  (never `state`); the job README documents the `config.json` schema and a
  minimal `run(config)` entrypoint.
- G0 `capabilities.scalar_qoi` is now `{inputs, outputs,
  derived_outputs_required}`. A dataset whose `params.json` holds only
  design parameters (SHIFT-Crash) reports `outputs: []` and
  `derived_outputs_required: true` instead of listing itself as a scalar
  QoI source.
- S10 (SHIFT-Crash Yaris frontal crash) in
  `references/CASE_STUDIES_EXTENDED.md`: G1 clean verdict (match distance
  0.044 vs Wing 0.097 contaminated), Route B per-field displacement 9.8 %
  / stress 50.1 %, and the first real GeoTransolver run (7.13M parameters,
  1265 s/epoch, `not_deployable`).

### Fixed

- `import_fit_result` keeps `status: "not_deployable"` when the model
  builder fails on a non-deployable job and reports the failure separately
  as `builder_error: {error, error_type}`; previously the training verdict
  was overwritten by `status: "error"`.
- G1 worst-case warning is dual-criterion: `WARNING ... explains nothing`
  only when both max and mean are >= 0.9x the train-mean baseline; a fit
  that improves the mean but not the worst output now gets a `NOTE` about
  a coverage / interpolation gap. All four linearity scripts share
  `linearity_common.baseline_warning`.
- `predict.py::_tensor` and `import_neural_operator._tensor` reshape the
  `-1` dimension to the declared shape instead of returning a flat tensor.
- Neural-operator domain guard: `_check_domain` accepts per-axis ranges
  `[[min, max], ...]` for `coords`, and `_cast_bound` rounds each bound
  into the tensor dtype before comparing, so a float32 copy of a float64
  training extreme is no longer flagged out-of-domain by one ulp.
- Built-in template, VTP reader: time stamps are parsed as floats, so the
  SHIFT-Crash naming `displacement_t0.120` is read (an integer-only parser
  silently skipped every array and failed with "no point arrays named
  '<field>_t<time>'"). With `time_index=all` the reader now builds one
  `[N, C]` block per step and stacks them as `[N, T, C]`; the previous
  field-major reshape interleaved time and channel, and the channel list
  was duplicated per step. `global_features.json` records `time_values`.
- Built-in template, importer path: `import_neural_operator` passes flat
  `builder_kwargs` (no `_stats`), so `build_model` received empty stats
  (`params_dim=0`) and would otherwise have fallen back to default
  normalization, producing physically wrong outputs. `build_model` now
  reassembles the stats from the flat keys and passes `params_dim`
  explicitly.
- Planning: the Route D gap and the scaffold warning name the built-in
  template as the no-entrypoint alternative instead of claiming
  `run_training` always refuses.

### Verified

- Windows full regression: **166 PASS / 1 SKIP / 0 FAIL (167 checks)**
  (151 before). The single skip is the POSIX `os.kill` fallback case,
  covered by the Linux CI job.
- ruff, mypy (**65 source files, no issues**), pyflakes and compileall
  clean.
- Built-in template end to end on synthetic data: scaffold (no
  entrypoint) -> `run_training` -> `job_status` with `epoch_time_s` and
  `projected_total_s` -> `import_fit_result` (`load_verified`, forward
  smoke) -> package `predict.py` in-domain / out-of-domain; plus a VTP
  fixture with SHIFT-Crash float stamps checking `time_index=-1` and
  `time_index=all` ordering.
- Not verified here: the SHIFT-Crash subset itself is not on this machine.
  The dev-machine run in the proposal used a custom entrypoint; rerun it
  with `architecture="geotransolver_crash"` to confirm the template on the
  real 376k-node data.

## v0.21.1 - 2026-12-21（v0.21.0 评审补丁）

### Fixed

- `run_training` no longer invents a `returncode` for a stale `running`
  job. It now finalizes the dead attempt with `returncode: null` and starts
  a new one in the same call, returning the new pid with
  `note: "previous process was gone; restarted"`; previously the same job
  reported `null` through `job_status` and `0`/`1` through `run_training`.
  Finalizing with an unknown code also clears a stale value from a damaged
  job file instead of letting it pass as the real exit code.
- A failed GPU probe is no longer cached for the server's lifetime. A
  timeout or killed torch subprocess is exactly the case worth retrying, so
  only the `ok` and `missing` answers are cached.
- POSIX `_terminate_process` falls back from `os.killpg` to `os.kill` when
  the process-group signal cannot be delivered, instead of reporting "did
  not stop" without having signalled anything.

### Verified

- Windows full regression: **151 PASS / 1 SKIP / 0 FAIL (152 checks)**
  (149 before this patch). The single skip is the POSIX `os.kill` fallback
  case, which is unreachable on Windows and covered by the Linux CI job.
- ruff and mypy clean: **61 source files, no issues**.

## v0.21.0 - 2026-12-21（半安装环境与 Route D 生命周期）

### Fixed

- Route B now requires torch in its minimum package set. `ezyrb` can be
  present while its reduction/AE modules fail at import time because torch is
  missing, so `find_spec("ezyrb")` alone overstated feasibility. A fitter
  subprocess that dies with `ModuleNotFoundError` is also mapped back to the
  same structured `missing_libraries` / `install_commands` answer the
  pre-flight check gives, instead of returning a raw traceback.
- `auto_route` reports `fallback_from` when the first candidate for the
  intent is not runnable here and a later feasible candidate is selected.
  The plan carries the same flag in `intent_routing` and `gaps`; the field
  intent no longer slides from D to B without saying so.
- Windows `cancel_training` no longer spends `2 x timeout`. Each `taskkill`
  call has its own 5-second budget independent of the graceful-wait
  deadline, a nonzero `taskkill` exit code skips the wait, and the forced
  attempt runs immediately. Measured with `timeout=3`: 7.23 s before,
  3.36 s after, and the process is actually gone.
- `cancel_training(job_dir, timeout=10, force=False)` refuses to kill a job
  whose `pid_create_time` is unknown, because a recycled pid cannot be told
  from the job process; `force=True` accepts that risk explicitly.
- `job_status` and `cancel_training` report `returncode: null` for an async
  job that finished on its own. The exit code is not observed by this
  process, so inventing 0 or 1 from the presence of `result.json` was
  metadata that could be wrong.
- `env_probe` caches the torch subprocess per server process. The probe
  costs about 2.3 s here, and repeated calls no longer pay it every time;
  restart the server after installing or removing torch.

### Verified

- Windows full regression: **149/149 PASS** (142 before this release).
- ruff and mypy clean: **61 source files, no issues**.

## v0.20.3 - 2026-12-18（Route D 无 torch 冒烟补丁）

### Fixed

- The smoke suite no longer fails on CI machines without torch. The Route D
  module now finishes its job with a placeholder checkpoint plus a valid
  architecture and metrics pair, so `import_fit_result` reaches the importer and
  really reports `missing_libraries: ["torch"]` instead of the misleading
  "cannot import a job with status 'running'" error. The two assertions that
  genuinely need torch (manifest provenance and the `not_deployable` import)
  are recorded as SKIP with `torch not installed`; previously the 60-second
  slow entry timed out and the missing `metrics.json` aborted the whole suite.
- The no-torch path no longer leaves a 60-second sleeping training process
  behind after the checks complete.

### Verified

- Windows full regression with torch: **142/142 PASS**; simulated no-torch
  Route D: **14 PASS / 2 SKIP / 0 FAIL**; simulated no-MCP SDK:
  **140 PASS / 1 SKIP / 0 FAIL**.
- ruff, pyflakes and compileall clean; mypy 1.20.2 with numpy 2.2.6 and with
  numpy 2.4.6: **61 source files, no issues**.

## v0.20.2 - 2026-12-18（CI 兼容性补丁）

### Fixed

- `export_formats/torch_model.py` is skipped by the package-member import
  sweep when torch is absent. It is the standalone `predict.py` copied into
  torch exports and intentionally exits at import with a clear
  `torch unavailable` message; importing it inside the smoke runner aborted
  the whole suite on CI machines without torch. With torch installed it is
  still imported and checked.
- numpy 2.2 / Python 3.10 typing: `export_rom_model.py` annotates the LTI
  state as a broad `np.ndarray`, and `torch_export._lpv_arrays` annotates
  its accumulator as `dict[str, np.ndarray]`, so assigning a generic ndarray
  no longer fails the type check under the numpy 2.2 stubs.
- The adapters CI job installs `onnx` and `onnxruntime`; the ONNX contract
  checks are part of that job's full adapter coverage.

### Verified

- mypy 1.20.2 with numpy 2.2.6 and with numpy 2.4.6: **61 source files, no
  issues**; ruff, pyflakes and compileall clean.
- Windows full regression: **142/142 PASS**.

## v0.20.1 - 2026-12-18（CI 修复补丁）

### Fixed

- Route D POSIX liveness no longer treats a zombie child as alive. On Linux
  `os.kill(pid, 0)` still succeeds for an exited child that has not been
  waited on, so `_posix_pid_exists` now reaps it with
  `os.waitpid(pid, WNOHANG)` before reporting the verdict; a pid that is not
  our child (server restarted) keeps the `kill()` answer. Jobs therefore
  finalize after completion or cancellation instead of polling `running`.
- `export_formats/onnx_export.py` imports when the optional `onnx` package
  is absent: `_DTYPES` stays empty and `export()` returns
  `status: "skipped"` with `onnx unavailable`. Previously the module-level
  `_DTYPES` crashed on `TensorProto.FLOAT`.
- mypy 1.20 / numpy 2.4 compatibility: `importlib.util` is imported
  explicitly in `import_neural_operator.py` and two test modules, loop
  variables narrowed by `np.flatnonzero` are renamed in `cae_arx.py` and
  `onnx_export.py`, and `contract.py` passes a `dict[str, Any]` to
  `np.savez_compressed`.
- Planning contract tests that inspect `route_availability` now request
  `response_format="report"`; the compact response does not carry that key.

### Changed

- `auto_route` no longer returns `route: None` when every candidate route is
  unrunnable on the current machine. It returns the data-driven first choice
  with `feasible: false` and the install commands in `reason`, so a plan can
  still be produced before PhysicsNeMo (or another optional stack) is
  installed. Feasible routes still win in the same priority order. Callers
  that used `route is None` as "cannot route" must check `feasible` instead.

### Added

- Route D contract check `posix liveness reaps an exited child` covering
  zombie, running and foreign-pid probes.
- Planning contract check `mcp plan keeps the data-driven route when nothing
  is installed`.

### Verified

- Windows full regression: **142/142 PASS**; local no-mcp simulation
  **140/140 PASS** with one expected skip for server registration.
- CI-version type check (mypy 1.20.2 + numpy 2.4.6): **61 source files, no
  issues**; ruff, pyflakes and compileall clean.
- No-onnx import: `export_formats.onnx_export` imports and `export()`
  returns `skipped / onnx unavailable`.

## v0.20.0 - 2026-12-18（Route D lifecycle hardening + no-mcp production path）

### Added

- `cancel_training(job_dir, timeout=10)`: stops a live Route D job with a
  graceful-to-forced escalation and marks it `cancelled`; an already-exited
  job is finalized instead of raising. The MCP server now registers twelve
  tools.
- Process identity for Route D jobs: `job.json` stores `pid_create_time`
  (Windows `GetProcessTimes`, Linux `/proc/<pid>/stat` starttime), and
  `job_status` compares it before treating a job as alive. A reused pid can
  no longer keep a dead job `running` forever.
- `HANDOFF.md`: the two calling contracts (direct dict vs MCP `ToolError`),
  per-platform detach behaviour, PID/cancel semantics, the training
  entrypoint contract and release hygiene.
- `cae_surrogate_advisor/requirements-core.txt`: the training-container
  dependency set (numpy/scipy/pyvista/pandas/scikit-learn) without the MCP
  SDK. `requirements.txt` now includes it and adds `mcp`.
- CI job `smoke-no-mcp` (Ubuntu, Python 3.11): installs the core set plus CPU
  torch, installs the package with `--no-deps`, asserts the MCP SDK is
  absent, and runs the full smoke suite. This mirrors the real PhysicsNeMo
  training container, which needs torch but not the MCP SDK.

### Fixed

- `import_neural_operator.py` no longer writes an empty `manifest.exports`:
  the `pt` entry records `status: "source"`, the checkpoint SHA-256, tensor
  dtype, the reported validation (`max_rel_l2` from `metrics.json`) and
  `runtime: "torch"`. The importer still verifies checkpoint load and a
  forward smoke test.
- `run_training` removes a stale `result.json` before starting, so a failed
  retry cannot inherit a previous success.
- `import_fit_result` propagates `deployable: false` from the job result;
  `status: "not_deployable"` now arrives with `deployable: false` instead of
  an ambiguous payload.
- `env_probe` probes torch in a subprocess. The MCP process no longer pays
  the torch/CUDA load cost (GB-scale in a training container) just to report
  GPU availability.
- Windows Route D jobs try `DETACHED_PROCESS | CREATE_BREAKAWAY_FROM_JOB`
  first and fall back to `DETACHED_PROCESS`, then
  `CREATE_NEW_PROCESS_GROUP`; `job.json` records the mode that was actually
  used and whether the child survives agent exit.
- Route D contract tests no longer assume the MCP SDK: direct module calls
  assert the dict contract, and the `ToolError` adaptation has its own
  SDK-conditional check. One missing-library assertion read only the error
  text; it now serializes the structured payload so the direct path is
  covered too.

### Changed

- The single ~1900-line smoke suite is split into per-area modules
  (`test_g0`, `test_route_fits`, `test_g1_geometry`, `test_route_fits_dynamic`,
  `test_g1_mcp`, `test_adapters`, `test_planning`, `test_route_d`,
  `test_mcp_contracts`, `test_geometry`) with shared setup in `smoke_lib.py`.
  `run_smoke_tests.py` is now a thin orchestrator.
- `cae_route_d.py` documents the two calling contracts and the platform
  process model in its module docstring.

### Verified

- Windows full regression: **140/140 PASS**, no skips (Route D scaffold ->
  async run -> status -> import -> torch inference, stale-result removal,
  pid reuse, cancel, `not_deployable` propagation, manifest `exports.pt`,
  `env_probe` subprocess contract).
- Local no-mcp simulation (MCP SDK shadowed with an `ImportError` package):
  **138/138 PASS**, one expected skip for server registration. Direct calls
  return error dicts and the MCP process stays torch-free.
- G1 and the linearity gate are untouched in this version; the synthetic G1
  gates pass. The historical real-data box-boom baseline (max per-field
  relL2 `1.983e-06`, EXACT) is unchanged by construction.

## v0.19.0 - 2026-12-18（CRM field-data feedback + Route D execution layer）

### Added

- Route D execution layer as explicit asynchronous jobs:
  `scaffold_training` (config.json + generated train.py + job.json),
  `run_training` (detached subprocess, pid returned, optional wait),
  `job_status` (state, liveness, log tail, stale-job finalization) and
  `import_fit_result` (checkpoint -> portable `neural_operator` package).
  `plan_training(route="D")` now returns a ready `scaffold_training` call;
  `fit_surrogate(route="D")` defers to it instead of stopping at the plan.
- `scripts/import_neural_operator.py` and
  `scripts/neural_operator_inference/` (`load_model.py`, `predict.py`): a
  torch+numpy runtime with `applicability` and `ood_policy`, plus a
  `builder_file` path so a project-local model factory is copied into the
  package as `builder.py`.
- `scripts/build_field_dataset.py`: VTP series + per-sample parameters ->
  snapshot dataset with `ports.json`, using the same normalization and
  reference-set resampling as the geometry-varying G1 (bit for bit).
- The MCP server now registers eleven tools. The MCP process still never
  imports torch; training and import always run in subprocesses.

### Fixed (CRM field-data feedback)

- `loads_json` accepts both `key` (dotted path) and `keys` (list of dotted
  paths); the module docstring example matches the implementation.
- Route B field layout is documented, and a mismatch between
  `outputs.json` names and the matrix width now falls back to the
  `ports.json` field declaration with a printed note instead of failing.
- JSON config reads use `utf-8-sig`, so PowerShell-written BOM configs load.
- A missing VTP array name reports the available names and a `difflib`
  "did you mean" suggestion.
- Route B validation adds a `per_field` block (relative_l2 / max_abs / RMSE per
  declared field); pointwise `rel_l2` is labelled sensitive to near-zero
  field values.
- The geometry G1 verdict adds `spectrum_rank_limited: true` when fewer than
  30 snapshots are available, and prints a rank-limitation warning.
- The geometry G1 verdict and basis store `match_distance_per_case` and
  `match_distance_exceeding` so contaminated cases can be located.
- S9 (SHIFT-Wing CRM surface fields) is recorded in
  `references/CASE_STUDIES_EXTENDED.md`, including the 8 -> 80 sample
  comparison (4.8% -> 2.98% global relL2) and the Route B -> D handoff.

### Verified

- Full synthetic regression: **134/134 PASS**, including the Route D chain
  (scaffold -> async run -> status -> import -> torch inference -> OOD
  rejection) and the missing-torch error path.
- `ruff`, `mypy` (50 source files) and `pyflakes` pass.
- A wheel built from a clean `git archive` contains the Route D importer and
  `neural_operator_inference/` runtime.

## v0.18.0 - 2026-12-18（task-intent gate, CRM schema fixes）

### Added

- Task-intent gate between G0 and G1 (a required answer, not a new numbered
  gate). `g0_audit` returns `capabilities` (`field_surfaces` formats/n_cases
  and `scalar_qoi` sources/n_cases) and sets `task_intent_required`,
  `task_intent_options` and `task_intent_question` when a dataset carries
  both deliverables. `plan_training` accepts `task_intent`
  (`scalar` / `field` / `both`): auto-routing filters candidate routes by
  intent, an explicit route is checked via `route_serves_intent`, and a
  missing intent is assumed `scalar` with `intent_assumed: true` plus a
  `gaps` reminder.
- Thin-data warning: when `data_sufficient` is false, `gaps` states the
  sample count, parameter count and the heuristic ratio.
- `plan_training` accepts a data directory (CRM-style per-sample folders)
  instead of only a JSON config; sample and parameter counts are derived
  from the first `params.json`.

### Changed

- `parametric_mesh_series` now routes `["D", "B"]` and declares
  `scalar_routes: ["E", "B"]`; the G0 verdict hint separates field delivery
  (Route D) from scalar QOI (Route E/B).
- DMD `rank` is an integer mode count again; the energy threshold moved to
  `energy_threshold` (`rank_selection`: `energy` / `explicit` /
  `all_modes`). Downstream code that read the threshold from `rank` must
  switch to `energy_threshold`.
- A fit that completes but fails validation reports
  `status: "not_deployable"` with `export_skipped_reason` instead of
  `status: "ok"` + `deployable: false` (`fit_surrogate`, ARX and Route C).
- `cae_legacy.py` is renamed `cae_route_c.py`; it is the long-lived
  Dynamic/LTI/LPV dispatch, not legacy code.
- `plan_training(route=...)` now lists `AUTO` in its schema; the
  implementation already accepted it.

### Fixed

- `scalar_linearity_check` and `count_numeric_rows` no longer fail opaquely
  on a leading identifier column such as `sample_id`: it is dropped with a
  printed note, while any other non-numeric column is named in the error.
- `g1_linearity` with `package_type: "response_surface"` pointed at a
  CSV/TSV table now returns an actionable hint (omit `package_type`) instead
  of "Response Surface files not found".
- README release note: setuptools never prunes `build/`; delete stale
  `build/`, `dist/` and `*.egg-info/` before cutting a release, or old
  modules are packaged next to the current ones.

### Verified

- Full synthetic regression: **118/118 PASS** (G0 capabilities, task-intent
  routing for field/scalar/both/assumed/invalid, directory input,
  leading-id CSV, response-surface guidance, DMD rank semantics,
  `not_deployable`).
- `ruff`, `mypy` (45 source files) and `pyflakes` pass.
- A wheel built from a clean `git archive` installs with all seven tools,
  imports the exporter as a package member, resolves `scripts_dir()` inside
  `site-packages`, and answers the CRM-style directory probe
  (`field -> D`, `scalar -> E`, default `scalar` + `intent_assumed`).

## v0.17.0 - 2026-12-17（package-member exporters, fitting split, canonical validation）

### Breaking changes

- The MCP tool `compute_ansys_rom` is removed (it had been a deprecated alias
  of `fit_surrogate` since v0.16.0). Dynamic/LTI/LPV fits go through
  `fit_surrogate(route="C", data_dir=..., params="method=dynamic|lti|lpv|auto;...")`.
  `cae_runner.py` is deleted; the Dynamic/LTI/LPV dispatch now lives in
  `cae_legacy.py`. The server registers seven tools.
- Recorded late: the v0.16.0 commit `c8deb97` renamed the `cae_detection`
  kind `ansys_twin_builder` to `twin_builder_package` and the scripts
  `ansys_g0_audit.py` to `g0_audit.py` and `ansys_g1.py` to `g1_linearity.py`
  without a changelog entry. Downstream code matching those strings must be
  updated.
- Route fit results now expose one canonical `validation` block:
  `model["validation"] = {max_rel_l2, mean_rel_l2, max_abs, relative_l2}` and
  `metrics.validation.*` in the MCP result. The top-level keys
  `validation_max_relative_l2`, `validation_mean_relative_l2`,
  `validation_max_absolute_error` and `validation_metrics` were removed; DMD
  `scenarios.held_out` and ARX scenario rows use `max_rel_l2` / `mean_rel_l2`.
  The exporter still reads the legacy keys when packaging older fit results.

### Fixed

- `export_surrogate_package.py` and `export_rom_model.py` used bare top-level
  imports, so importing them as package members succeeded but calling
  `export_package(...)` raised `ModuleNotFoundError`. Both now use dual-mode
  imports, and the smoke test calls the exporter as a package member instead
  of only importing it.
- Route B RBF interpolation used a fixed `1e-12` ridge. It now defaults to
  `ridge="auto"` (`1e-10` when the kernel condition number exceeds `1e10`,
  otherwise `1e-12`) and records `ridge` / `ridge_selection` in the model.

### Changed

- DMD `rank` defaults to the energy threshold `0.999`. An integer `>= 1` or
  `-1` (all modes) must be passed explicitly; the model records
  `rank_selection` (`energy` / `explicit` / `all_modes`).
- `cae_fitting.py` (907 lines) is now the `fit_surrogate` entry only. Shared
  parameter, subprocess and export helpers moved to `cae_fit_common.py`, the
  ARX fit to `cae_arx.py`, and the Dynamic/LTI/LPV dispatch to
  `cae_legacy.py`.
- Ephemeral `fit_surrogate` output (no `output`) is flagged
  `ephemeral: true, cleanup: "caller"` on success; failed runs are still
  removed. Route D/F deferral text no longer hardcodes a version number.
- README, SKILL.md and the package README document the seven tools, the new
  modules and the output ownership contract.

### Verified

- Full synthetic regression: **105/105 PASS** (exporter called as a package
  member, canonical validation keys, DMD energy rank, adaptive RBF ridge,
  ephemeral cleanup contract on success and failure, explicit output
  containment).
- `compileall`, `pyflakes`, `ruff` and `mypy` (45 source files) pass; the
  wheel installs and imports all seven tools.

## v0.16.0 - 2026-12-17（Route A/B/C/E execution layer）

### Added

- Fit-result contract now covers `pod_rbf` (POD basis + RBF kernel),
  `dmd_operator` (DMD/DMDc modal operator) and `scalar_response_surface`
  (polynomial surface). Each has portable NumPy inference and an ONNX builder
  validated against `predict.py`.
- `scripts/route_fits/` adds per-route subprocess fitters: `route_a_lstsq.py`
  (numpy), `route_b_pod_surrogate.py` (EZyRB), `route_c_dmd.py` (PyDMD) and
  `route_e_smt.py` (SMT), all reading one dataset layout (`train/` or the
  root, optional `validation/`, `inputs.json`, `outputs.json`, `ports.json`).
- New MCP tool `fit_surrogate(route, data_dir, params, output,
  export_formats)` for routes A/B/C/E: runs the fitter, exports immediately
  and returns the export summary. Missing libraries produce a structured
  error with the exact `pip install` command.
- `plan_training` returns `executable` and `reference_tutorials`, and for
  routes A/B/C/E a ready `fit_surrogate` call in `commands.mcp` instead of
  requiring `training_entrypoint`. Route D keeps the entrypoint semantics;
  Route F is explicitly plan-only.
- `references/TUTORIALS_CLASSICAL.md` links the concrete EZyRB, PyDMD, SMT
  PODI and pyMOR tutorials; the stale SMT PODI path was corrected.

### Changed

- Fitters and loaders are named by role, not by the vendor used to test them:
  `fit_dynamic_rom.py`, `fit_lti_state_space.py`, `fit_lpv.py`, `fit_arx.py`
  and `loaders/twin_builder_exports.py`. `official_rom_header.py` moved into
  `loaders/`.
- `compute_ansys_rom` is a deprecated alias of `fit_surrogate` and returns
  `deprecated: true` with `successor: "fit_surrogate"`.
- Route B fitting uses an uncentered POD basis, matching EZyRB's `POD`
  implementation; the previous mean subtraction was incompatible with a
  Gaussian RBF kernel that has no constant term.

### Verified

- Full synthetic regression: **100/100 PASS**, including route A/B/C/E fits,
  DMD eigenvalue recovery, ONNX roundtrips for all new model types and the
  LPV schedule-sweep checks from v0.15.1.
- `compileall`, `pyflakes`, `ruff` and `mypy` pass across 43 source files.
- No commercial solver is called anywhere in the package; `compute_ansys_rom`
  remains only as the deprecated alias required for one release.

## v0.15.1 - 2026-12-17（LPV export validation patch）

### Fixed

- LPV export validation compared the linear ONNX/PyTorch graph against a linear
  reference, so PCHIP interpolation error was invisible: constant-schedule
  probes make linear and PCHIP identical, and the old fixture had only two
  scheduling points. A `schedule_sweep` probe now sweeps the exported parameter
  range, and `pchip_divergence` enters the threshold gate (`rel_L2 <= 1e-3`
  once at least five parameter points exist). The result is `unverified` with
  an explicit reason instead of `ok`.
- Parameter grids with fewer than five points are reported with
  `warning: parameter_grid_too_coarse_to_validate_interpolation` for ONNX
  float32, ONNX float64 and PyTorch instead of silently passing.
- Exported packages no longer contain `__pycache__`: the PyTorch validator
  disables bytecode writing and removes any cached directory before returning.
- Compact `export_surrogate` and `compute_ansys_rom` output strips per-request
  `validation.rows`, keeping status, file, `max_rel_L2`, interpolation and
  warning fields.
- Unknown fit-result `model_type` values now produce `status: "unsupported"`
  instead of `unverified`, because this is a contract capability gap rather
  than a failed roundtrip.
- `write_fit_result` validates that every required array is present, numeric
  and finite, matching `load_fit_result`.

### Changed

- `validate_export_formats` moved from `cae_runner` to `cae_runtime`; the MCP
  server no longer imports a private helper.
- ONNX and PyTorch manifests declare `batching: "none"` because the exported
  graphs have no batch axis.
- Smoke checks can report `SKIP` with a separate count. PyTorch cases skip when
  torch is absent instead of counting as silent passes.
- The LPV fixture now uses a five-point scheduling grid with a nonlinear
  kernel, so interpolation fidelity is actually exercised.

### Verified

- `python -m compileall`, `pyflakes`, `ruff` and `mypy` pass across the package.
- Full synthetic regression suite with torch and ONNX runtime installed:
  **89/89 PASS**. In CI (no torch) the PyTorch cases print `SKIP` and are
  counted separately.
- LPV `schedule_sweep` divergence is `1.105e-3 > 1e-3` on the new fixture, and
  the export is correctly reported as `unverified`.

## v0.15.0 - 2026-12-17（Validated ONNX and PyTorch exports）

### Added

- Array-only fit-result contract (`export_formats/contract.py`) so external
  Route B/C/D/E fits can be exported without importing EZyRB, PyDMD, SMT or
  PhysicsNeMo.
- ONNX exporters for `affine_field_basis`, `polynomial_narx`,
  `continuous_lti_state_space` and `causal_lpv_convolution`. Dynamic types use
  `Scan`; float32 and float64 roundtrips are checked against `predict.py`.
- PyTorch exporter that writes `model.pt`, `config.json` and a self-contained
  `predict.py` copy per package, validated at `rel_L2 <= 1e-8`.
- `run_rom_case.py --export-formats`, the `export_surrogate` MCP tool and an
  `exports` block in `metadata/manifest.json` with SHA-256, validation rows and
  `applicability_guard: "not_embedded"`.
- Optional extras: `.[export,validate]` for ONNX and `.[export,validate,torch]`
  for PyTorch. Neither backend is a core dependency.

### Fixed

- Static ONNX export used the wrong default for `field_sizes` and ignored the
  legacy `field_name` output naming, which broke reshape and output naming.
- The exported PyTorch LPV predictor ignored request `schedule_time` and
  `schedule_value` and always replayed the training schedule.
- The exported PyTorch NARX predictor ignored request `initial_outputs` and
  `initial_history` and had no divergence guard.
- Shared probe-request and reference-comparison helpers moved from
  `onnx_export.py` into `export_formats/common.py` so both exporters use one
  definition.
- `compute_ansys_rom(export=False)` resolved the empty export directory to the
  current working directory, so a stray `metadata/manifest.json` in the caller's
  cwd could be reported as a derived export. Export discovery is now skipped
  entirely when no export directory exists.
- `run_rom_case.py --export-dir` left an `export_result.json` sidecar inside the
  delivered package. The structured result now lives in a temporary directory,
  so a package contains only `model/`, `inference/`, `metadata/`, `validation/`,
  `reports/` and `export/`.
- The wheel omitted `scripts/export_formats/`, so `pip install .` produced a
  package whose `export_surrogate` tool could not import any exporter. The
  subpackage is now declared in `[tool.setuptools] packages` and verified by
  building the wheel and running an export from the installed copy.

### Changed

- CI installs `.[export,validate]`, so ONNX is actually validated instead of
  being accepted as `skipped`.
- FMU stays `unsupported` with an explicit reason: no OpenModelica or C
  compiler exists in the reference environment.

### Verified

- `python -m compileall`, `pyflakes`, `ruff` and `mypy` pass across the package.
- Full synthetic regression suite: **84/84 PASS**, including float32/float64
  static ONNX, dynamic/LTI/LPV ONNX, all four PyTorch roundtrips, the
  `export_surrogate` onnx+torch MCP path, the no-export guard and the clean
  package layout.

## v0.14.3 - 2026-12-17（Registration and script import consistency）

### Changed

- Recommended installed console entry points for Claude Code and OpenCode
  registrations so launches do not depend on the client's working directory.
- Added package/file dual-mode imports to executable scripts. They continue to
  run by file path while also supporting
  `import cae_surrogate_advisor.scripts.*`.
- Cleaned Markdown indentation in the package installation command block and
  documented the dual execution contract.

### Added

- Regression coverage that imports every executable script as a package member.

### Verified

- `python -m compileall`, `pyflakes`, `ruff` and `mypy` pass across the package.
- Full synthetic regression suite: **71/71 PASS**.
## v0.14.2 - 2026-12-17（Package identity fix）

### Fixed

- Renamed the implementation directory from `mcp/` to `cae_surrogate_advisor/`
  so a repository checkout can never shadow the official `mcp` SDK package.
- Moved executable scripts into the `cae_surrogate_advisor.scripts` package and
  removed the source-tree `package-dir` mapping.
- Removed the compatibility launcher and replaced repository launches with
  `python -m cae_surrogate_advisor.cae_server`.
- Removed the duplicate JSON reader from runtime; package and scripts now share
  `cae_surrogate_advisor.scripts.result_contract`.
- Passed the package version to the MCP server constructor so initialize
  responses include `serverInfo.version`.
- Added `.mypy_cache/` and `.ruff_cache/` to `.gitignore`.

### Verified

- A repository-root `import mcp` resolves to the installed SDK and exposes
  `mcp.server`.
- `cae_surrogate_advisor.cae_runner` imports before `cae_server` without any
  server-side import side effect.
- `python -m compileall`, `pyflakes`, `ruff` and `mypy` pass across the package.
- Full synthetic regression suite: **70/70 PASS**.
- Wheel install exposes six tools, reports version `0.14.2` and packages all
  executable scripts and example configs.
## v0.14.1 - 2026-12-17（Package boundary fixes）

### Fixed

- Converted the MCP implementation into a real `cae_surrogate_advisor` package:
  runtime, planning, runner and server modules now use relative imports, and
  installed submodule imports no longer depend on running the server entrypoint
  first.
- Kept `python mcp/cae_advisor_mcp.py` working through a launcher only; package
  modules no longer inject implementation directories into `sys.path`.
- Centralized repository/installed scripts discovery in
  `cae_runtime.scripts_dir()` and removed three duplicate path-resolution lists.
- Made the CI mypy gate match local verification by checking both `mcp` and
  `scripts`.
- Added range checks for Dynamic/LTI/LPV runner parameters and aligned the MCP
  default amplitudes with the runner CLI.
- Returned a structured audit error when protected directories raise
  `PermissionError` during detection.
- Added NumPy 2.5 stub compatibility for dynamic array ZIP exports and optional
  PyVista imports.

### Verified

- `python -m compileall -q mcp scripts` passed.
- `python -m pyflakes mcp scripts` passed.
- `python -m ruff check mcp scripts` passed.
- `python -m mypy mcp scripts` passed across 30 source files.
- Full synthetic regression suite: **70/70 PASS**.
- Built and verified `cae_surrogate_advisor-0.14.1-py3-none-any.whl`; installed
  `cae_runner` and `cae_server` imports work without server-first side effects
  or implementation directories appearing in `sys.path`.
## v0.14.0 - 2026-12-17（Architecture refactor）

### Changed

- Split the MCP god module into focused runtime modules while preserving all
  six tools and their structured contracts:
  `cae_detection`, `cae_route_specs`, `cae_runtime`, `cae_discovery`,
  `cae_planning`, `cae_runner`, and the compact server entrypoint
  `cae_advisor_mcp`.
- Made `cae_runtime.cae_runtime_run` the single subprocess path shared by
  G0/G1/format conversion and the Dynamic/LTI/LPV runner.
- Removed runner-local subprocess aliases that could diverge from runtime
  behavior in instrumentation or test scenarios.
- Updated repository and MCP documentation with the server module layout and
  the stable runtime boundary.

### Fixed

- Regression diagnostic tests now target the shared runtime boundary instead
  of module-local aliases, proving that G0, G1 and runner failure output all
  preserve stderr tails.

### Verified

- `python -m compileall -q mcp scripts` passed.
- `python -m pyflakes mcp scripts` passed.
- `python -m ruff check mcp scripts` passed.
- `python -m mypy mcp scripts` passed across 28 source files.
- Full synthetic regression suite: **69/69 PASS**.
- Built and inspected `cae_surrogate_advisor-0.14.0-py3-none-any.whl`; an
  install-target import exposed the six MCP tools, new runtime modules and
  packaged example configs.

## v0.13.2 - 2026-12-17（Code-review follow-up）

### Fixed

- Corrected `plan_training(goal=...)` to use the actual G3 model-selection
  values (`stress`, `displacement`, `both`) instead of the incompatible
  documentation/implementation values introduced with the MCP enum. Compact
  plan output now includes `goal` and `goal_guidance` so callers can verify the
  selected Route D model intent.
- Added `scripts/examples/*.json` to wheel package data so installed console or
  MCP launches can resolve `box_boom.config.json` and `ahmed_body.config.json`.
- Removed `.result.json` sidecars beside user-requested G1 bases and format
  conversions. Structured subprocess results now live in temporary directories
  and are removed after parsing; MCP returns the parsed contract inline.
- Fixed empty Dynamic scenario sets being summarized as `selected_deployable`.
- Extended detection pruning to `.hg`, `.svn`, `.venv` and `site-packages`, and
  made the bounded depth a named constant.
- Completed LPV method enum validation and removed the obsolete text-scraping
  helper.

### Changed

- Ruff now enables the full `E`, `F`, `I` and `W` families with a 120-column
  project limit; import order and legacy style findings were cleaned up.
- mypy now checks all scripts with untyped-function bodies enabled. Dynamic
  containers and NumPy boundary conversions were typed or normalized; the
  suite passes across all 24 source files.
- Documented exact G1/format side effects, including the ephemeral basis path
  returned when no explicit output is supplied.

### Added

- Regression coverage for the corrected `goal` enum and MGN guidance, explicit
  output calls without `.result.json` sidecars, empty-scenario deployability,
  inline structured G1 schemas and format-conversion contract parsing.

### Verified

- `python -m compileall -q mcp scripts` passed.
- `python -m pyflakes mcp scripts` passed.
- `python -m ruff check mcp scripts` passed.
- `python -m mypy mcp scripts` passed across 24 source files.
- Full synthetic regression suite: **69/69 PASS**.
- Isolated wheel build/install passed for `0.13.2`; the installed package
  exposed both `scripts/examples/*.json` resources and result contract 1.0.

## v0.13.1 - 2026-12-17（CI compatibility fix）

### Fixed

- Set the MCP type-check target to Python 3.12 while runtime support remains
  Python 3.10+. Current NumPy type stubs use `type` statements that mypy
  rejects when analyzing a 3.12+ environment under a 3.10 syntax target.
  Runtime compatibility is still exercised by the Python 3.10 CI matrix and
  compile checks.

## v0.13.0 - 2026-12-17（Structured tool contracts and honest applicability guards）

### Fixed

- G1, Ansys ROM, portable export and format adapter subprocesses now write a
  versioned `--json-out` result file. MCP reads those files instead of parsing
  `VERDICT` text or tool JSON from stdout. Human-readable terminal output is
  unchanged for direct CLI users.
- Portable Static and Dynamic models carry train-only `input_ranges`; inference
  reports `applicability`, clamps out-of-domain inputs by default, and rejects
  them with `ood_policy="error"`.
- LTI metadata no longer claims input-range enforcement that was not sampled.
  It records the unit-step source excitation and fitted time horizon; portable
  LTI inference flags or rejects requests outside that horizon.
- Invalid MCP arguments now use the SDK `ToolError` channel (`isError=true`)
  instead of returning ordinary `{"error": ...}` dictionaries. Parameter
  schemas use `Literal` enums for response formats, formats, routes and ROM
  package types.
- Successful compact calls no longer include large raw `report_head` evidence
  from G0, G1 or format conversion; diagnostics remain available on failure and
  in `response_format="report"`.
- `_detect` bounds recursive TFRecord discovery and prunes VCS/cache trees.
- `official_comparison_status` distinguishes `compared`, `missing`, and
  `no_vendor_baseline` instead of always counting an absent vendor as missing.

### Added

- A shared strict JSON result contract (`scripts/result_contract.py`) with
  schema validation and finite-number serialization.
- A real console entry point (`cae-advisor-mcp`) and setuptools package
  discovery, verified with an isolated `pip install .` build.
- CI coverage for Python 3.10-3.13, ruff, MCP mypy, read-only workflow
  permissions, SHA-pinned actions, and a TensorFlow adapter job so TFRecord
  checks are not silently skipped in the core matrix.
- Regression coverage for the default G1 output path, structured result
  contracts, Dynamic OOD rejection, MCP `ToolError` input validation and
  explicit vendor-comparison status.

### Changed

- `route_specs.py` was renamed to the less collision-prone
  `cae_route_specs.py`.
- README documents package installation, the console command, structured MCP
  contracts and CI behavior.

### Verified

- `python -m compileall -q mcp scripts` passed.
- `python -m pyflakes mcp scripts` passed with no findings.
- `python -m ruff check mcp scripts` passed.
- `python -m mypy mcp` passed with no issues.
- Full synthetic regression suite: **66/66 PASS**, including structured G1
  contracts, Dynamic OOD rejection, MCP `ToolError`, portable Dynamic/LTI/LPV
  inference, TFRecord adapter coverage and Windows re-export overwrite.
- Isolated wheel build/install passed; the installed `0.13.0` package exposed
  `cae-advisor-mcp`, resolved bundled scripts and loaded result contract 1.0.

## v0.12.0 - 2026-12-16（Review follow-up: contract, diagnostics, numerics, CI）

### Fixed

- Added `mcp/route_specs.py` with a frozen `RouteSpec` dataclass for routes
  A-F as the actual single source of truth; legacy route dicts are derived
  views. Corrected the v0.11.0 changelog entry that had claimed this change
  before it landed.
- `_run()` now returns `(returncode, stdout, stderr)` with an accurate type
  annotation. `g0_audit`, `g1_linearity` and `convert_format` merge stderr
  into failure diagnostics instead of discarding it.
- `compute_ansys_rom(..., response_format="compact")` keeps `error_tail` on
  failure instead of removing all diagnostics. `export=True` without an
  explicit `output` is rejected so deliverables cannot land in the system
  temp directory.
- Compact outputs clean `None` fields across MCP tools, and
  `env_probe(check_discover=True)` retains the skill-version result in compact
  mode. `env_probe` side effects are documented accurately.
- Portable NARX inference computes polynomial features in pure NumPy with
  sklearn-compatible ordering; exported inference requirements no longer
  include `scikit-learn`.
- Portable LTI inference uses exact zero-order-hold discretization via
  `scipy.linalg.expm`; LTI export verification uses the same exact step.
- Portable LPV inference accepts request `inputs` and `time`, validates
  schedule/time grids, clamps interpolation consistently, and reports
  `applicability` (`in_domain` / `out_of_domain`). `ood_policy="error"`
  rejects out-of-domain requests instead of silently extrapolating.
- Exported package metadata records a `domain_guard` policy; LPV metadata
  includes parameter range/grid, schedule range, kernel dt and horizon.
- `compare_dynamic` no longer silently drops validation scenarios when vendor
  or open-source metrics are missing; rows carry explicit `status` and
  `missing` fields, and run summaries report compared/missing counts.

### Changed

- Route D discovery delegation is consistently documented as preferred, with
  an explicitly unverified fallback when `physicsnemo-discover` is absent.
- References loading guide is single-sourced in
  `references/REFERENCES_LOADING.md`; `SKILL.md` points to it.
- `mcp/README.md` documents `commands.docker_argv` / `commands.native_argv`
  as argument lists and notes that `env_probe` only uses the network when
  `check_discover=True`.
- Dependency bounds added to `mcp/requirements.txt` and `pyproject.toml`;
  unused `scikit-learn` removed from portable inference requirements.

### Added

- Smoke-test coverage for RouteSpec consistency, stderr preservation,
  compact/report behavior, export path guard, argv safety, NARX feature order,
  LTI exact discretization, LPV OOD guard and `compare_dynamic` missing status.
- GitHub Actions CI workflow running compile checks, a syntax/undefined-name
  lint gate and the full smoke suite.
- `pyproject.toml` with dependency bounds and ruff configuration.

### Verified

- `python -m compileall -q mcp scripts` passed.
- `python -m pyflakes mcp scripts` passed with no findings.
- Full synthetic smoke suite: **63/63 PASS**, including RouteSpec, stderr and
  compact diagnostics, static legacy-field inference, NARX feature order,
  exact LTI ZOH, LPV inputs/time and OOD guards, dynamic missing-metric status,
  and Windows package re-export overwrite.

## v0.11.0 - 2026-12-16（P1 endpoint fixes and documentation）

### Fixed (P1)

- `_auto_route` fallback no longer defaults to Route D; returns None with
  guidance to provide explicit route.
- Route D `min` feasibility now includes `PhysicsNeMo` (not just `torch`).
- `plan_training` commands changed from shell strings to argv arrays
  (`docker_argv` / `native_argv`) to prevent injection.

### Changed

- SKILL.md description rewritten with trigger phrases and explicit out-of-scope
  statement.
- References loading guide added (initially duplicated in SKILL.md and
  `references/REFERENCES_LOADING.md`).

### Note

- The RouteSpec single-source refactor and broader compact-output cleanup were
  planned for this tag but did not land until v0.12.0. `_compact()` was used
  only by `plan_training` in this version.

### Verified

- 49/49 smoke tests passed.

## v0.10.9 - 2026-12-16（P0 hardening）

### Fixed

- Windows-safe temporary directories (`mkdtemp` instead of
  `NamedTemporaryFile`) and default tool outputs moved out of source data
  directories.
- `_run` split stdout/stderr, `compute_ansys_rom` gained `response_format`,
  and `env_probe` compact output restored `install_commands`.
- Removed default network access from `env_probe`; the GitHub check is opt-in
  via `check_discover=True`.
- Whitelisted `package_type` values to prevent path injection; removed dead
  compact-output code.

### Added

- Apache-2.0 `LICENSE`.

## v0.10.0 - 2026-12-15（Scope Reset / Portable Surrogate Package）

### Changed

- Project boundary is fixed to open-source surrogate model building: data
  routing, deterministic fitting, validation, and a portable model package.
- The project explicitly excludes a digital twin runtime, live data ingestion,
  state estimation, online calibration, and drift monitoring.

### Added

- Unified surrogate package exporter for Static/Response Surface, Dynamic NARX,
  LTI/TDVF and LPV.
- Portable inference runner for all four packaged model types.
- Package metadata, validation evidence, model card and validation report.

### Defaults

- Existing `compute_ansys_rom(..., export=True)` writes the standard package.
- MCP tool count remains six and compact output remains the default.
- LPV portable packages use stable causal convolution kernels by default.

## v0.9.1 - 2026-12-15（LPV 外推 guard / LOSO uncertainty / Dynamic deployment gate）

### Added

- LPV 每个实现自动携带：
  - `schedule_guard`：调度点是否离开训练范围、外推步数、归一化距离、外推因子；
  - `uncertainty`：leave-one-scheduling-point-out PCHIP 重建误差，
    逐输出 RMSE / max abs / relL2。
- Dynamic ROM：
  - 每个验证工况新增 `deployable`；
  - 汇总输出 `selected_deployable`；
  - 发散或非有限 rollout 拒绝导出可部署 artifact。
- MCP `compute_ansys_rom` compact 输出携带 `selected_deployable`，
  可供调用方直接判断是否进入部署流程。

### Verified

- 合成回归升级至 **49/49 PASS**。
- WS11.2 uncertainty：调度全程位于训练范围；LOSO 重建误差按输出单独记录。
- WS13.3 model zoo：最终 rollout 稳定且 `selected_deployable=true`。

## v0.9 - 2026-12-15（动态模型库 + 状态空间 LPV + 自动导出）

### Added

- **Dynamic ROM model zoo**：
  - 候选：`ARX1`、`ARX2`、`Poly2`、`Poly2_M2`、`Poly3_M2`。
  - 只用 learning 场景做 leave-one-learning-scenario-out 选型；不 tune final
    validation。
  - 选型在同误差带内优先简单结构；最终发散候选明确标记不可部署。
- **LPV 双实现**：
  - 局部对角状态空间 `A/B/C/D` + PCHIP 参数插值 + exact ZOH 离散；
  - 保留因果卷积作为稳健 fallback。
  - 支持嵌入 AEDT 参考曲线的同口径对比。
- **LTI 稳定导出修复**：Modelica/NPZ 的 `B` 从 `1` 修正为 `1/tau`，
  `C` 保持通道增益，并新增阶跃响应复现自检。
- **LTI 稳定模型识别**：弱交叉通道和 cancellation-prone 双指数自动退回
  单指数或零阶。
- **MCP `compute_ansys_rom` 自动化**：支持 `package_type="auto"`、
  Dynamic split/header 推断、LPV reference map 和 `export=True`。

### Verified

- 合成回归升级至 **47/47 PASS**。
- WS13.3 model zoo：learning-only 选中 `Poly2`，两个官方验证工况
  max relL2 约 `0.00936 / 0.00922`，稳定无发散。
- WS11.2 state-space + causal：6001 步滚动完成。状态空间 absolute
  relL2 `0.0027–0.0040`；因果 `0.00073–0.00123`。两模型均未发散。
- LTI synthetic：Modelica/NPZ step-response max error `0.0`。

## v0.8.1 - 2026-12-15（统一入口 / 导出器 / 合成回归）

### Added

- **`run_rom_case.py`**：从单个案例根目录自动识别 Dynamic / LTI / LPV，
  复用官方 `learnCases` 推断 Dynamic split，调用拟合器、生成统一 comparison
  和 `.run.json` 元数据。
- **`export_rom_model.py`**：
  - LTI → 状态空间 `.npz` + Modelica block；
  - Dynamic NARX → 系数/标准化元数据 `.json` + `.npz`；
  - LPV → 调度轨迹模型 `.npz` + `.json`。
- **46 项合成回归**：新增 TDVF MIMO、LPV 调度验证、统一入口、模型导出测试。
- LTI 结果新增官方 order / time-fit error 和同通道比值。

### Verified

- Dynamic synthetic：NARX max relL2 `2.053e-03`，stable；
- LTI synthetic：max relL2 `7.180e-08`，Modelica/NPZ 导出成功；
- LPV synthetic：41 步滚动，max delta error `0.246 C`，NPZ/JSON 导出成功；
- 全量回归 **46/46 PASS**。

## v0.8 - 2026-12-15（开源执行层产品化 + token 优化）

### Added

- **正式迁移真实案例验证过的执行路径**：
  - `ansys_dynamic_rom.py`：多场景 Dynamic ROM 的静态仿射与固定二次多项式 NARX 基线；
  - `ansys_lti_rom.py`：TDVF/MIMO 阶跃响应的每通道二指数模态 LTI 拟合；
  - `ansys_lpv_rom.py`：局部阶跃响应的因果 LPV 卷积与 PCHIP 参数插值；
  - `official_rom_header.py`：解析厂商 `.rom` JSON 头、官方学习工况和验证误差；
  - `ansys_aedt_datasets.py`：解析 `.aedt` ProjectDatasets 及时间/数值曲线。
- **MCP `compute_ansys_rom`**：统一调度 Dynamic / LTI / LPV 本地确定性基线。
- **MCP token 策略**：所有工具默认 compact 输出；仅诊断或用户要求时返回
  `response_format="report"`。`g1_linearity` 不再默认携带 4000 字符 report tail。
- **递归 G0**：识别 `WS*/2_TwinBuilder_files/<package>` 顶层目录以及第二层
  Dynamic ROM 子包。

### Verified

- v0.7 既有回归升级后 **43/43 PASS**；MCP 工具注册从 5 个扩展到 6 个。
- 真实案例烟测：
  - WS13.3 Dynamic ROM：NARX max relL2 `7.85e-04`，稳定无发散；
  - WS11.1 TDVF LTI：6/6 通道保留，max relL2 `6.64e-04`；
  - WS11.2 LPV：官方流量调度 6001 步滚动计算成功；
  - WS13.3 `.rom` header 解析成功。

### Token changes

- `SKILL.md` 正文从约 12.4 KB 压缩到约 3.6 KB，判断规则保留、实现细节留在
  references。
- MCP 默认返回结构化关键字段；raw report 变为诊断模式。

## v0.7 - 2026-12-15（Ansys Static ROM / Response Surface G1 闭环与口径修复）

### Added

- **`scripts/ansys_g1.py`**：Ansys Twin Builder Static ROM 与 Response Surface
  专用 G1 闸门脚本，无需导出 VTU/VTP 网格即可完成 G1 判定并输出兼容
  `linear_predict.py` 的 `.npz` 基文件：
  - `package_type: "ansys_response_surface"`：读取 `inputs.dat` + `outputs.dat`，
    支持 `evaluation: "loo"` 或显式 `train_indices` / `validation_indices`。
  - `package_type: "ansys_static_rom"`：读取 `Snapshots/*.bin`（8 字节 `<u8`
    计数头 + float64）、`doe.csv`、`settings.json`，自动解析 `roms/*.rom`
    二进制头中的 `svdLearnSnapshots` 零基索引复现官方训练/验证划分，也支持
    显式索引或 `evaluation: "loo"`。
- **MCP `g1_linearity()` 与 `plan_training()` 原生支持 Ansys 包**：
  `g1_linearity()` 直接识别 `ansys_static_rom` 与 `ansys_response_surface`，
  返回 `evaluation`（`loo` / `rom_split` / `split`）、`verdict`、
  `max_test_relL2`、`mean_test_relL2`、`baseline_mean`、`baseline_max`、
  `design_rank`、`condition_number` 与 `basis_path`；`evaluation == "loo"` 时
  `n_train` / `n_test` 保持 `None`，避免将全量样本误记为固定训练集。
- **冒烟测试扩展至 43 项**：新增合成 Response Surface（含零输出点、大幅值
  线性输出与小幅值三阶交叉项输出）、Static ROM `.rom` 头解析、以及 MCP
  `g1_linearity` 对两类 Ansys 包的端到端回归测试。

### Fixed

- **Response Surface 逐输出（per-output）relL2 口径与训练折内标准化**：
  修复 `ansys_g0_audit.py` 原先按整行向量计算 relL2 导致小量级高非线性输出
  （如 WS12.4 `mode3`，幅值 `~1`）被大量级输出（`mode1 ~ 90`、`mode2 ~ 40`）
  掩盖的问题（旧版报 `0.0365`，真实逐输出 max relL2 为 `1.065`）；同时修复
  LOO 中使用全数据均值/标准差的标准化泄漏，改为每个训练折内部独立计算
  `mu` / `sd`。
- **完整三阶多项式基（含混合项 `x²y` / `xy²`）**：
  `poly_design_matrix()` 使用 `itertools.combinations_with_replacement` 生成
  完整 $d$ 阶多项式基；2 输入三阶由原先不完整的 8 项补齐为完整 10 项
  （含 `x1²*x2` 与 `x1*x2²`）。
- **顶层 Ansys 工作坊目录识别**：`ansys_g0_audit.py` 与 MCP `g0_audit()`
  支持直接传入包含 `2_TwinBuilder_files/<field>/Snapshots` 的顶层目录
  （如 `WS12.1` / `WS12.2` / `WS12.3`）。

### Verified

- **Ansys Module 12 四个官方案例复测**：
  - `WS12.1`（线性静力 FEM，30 快照，`.rom` 15 train / 15 val）：
    MCP `g1_linearity` 判 **EXACT**，max test relL2 `1.151e-14`（LOO `1.380e-14`），
    1 阶 POD 能量 `100%`。
  - `WS12.2`（2D 弯管 CFD，24 快照，`.rom` 15 train / 9 val）：
    MCP `g1_linearity` 判 **NOT_LINEAR**，仿射 max test relL2 `7.115e-02`，
    99.9% 能量仅需 3–5 阶模态 → 路由至 Route B（POD + RBF/Kriging）。
  - `WS12.3`（非线性弹簧大变形 FEM，34 快照，LOO）：
    MCP `g1_linearity` 判 **NOT_LINEAR**，仿射 LOO max relL2 `2.106e+01`，
    单模态能量 `99.67%` → 路由至 Route B（1–3 阶 POD + 1D 非线性回归）。
  - `WS12.4`（2 输入 3 输出 Response Surface，12 设计点，含 `(0,0)->(0,0,0)`）：
    MCP `g1_linearity` 判 **NOT_LINEAR**，逐输出 LOO relL2 暴露
    `mode1=9.125e-04`、`mode2=5.376e-03`、`mode3=1.065e+00`（不再被整行范数
    掩盖）；二阶完整多项式（6 项）将 `mode3` 降至 `7.725e-01`，三阶 10 项在
    11 点训练折上过拟合升至 `2.630e+00`。
- **自动化回归**：Windows 开发机 **43/43 PASS**。

## v0.6 - 2026-12-14（格式陷阱实测 + Route C 首个动态案例 + 版本合并）

### 版本说明

本版本将开发机上分散的 v0.5 与 v0.5-20261214 两份副本合并为单一主版本。
以 2026-12-14 修复版（CSV/TSV、动态 ROM 场景、相对路径、UTF-8 BOM、34 项
冒烟测试）为主体，合并本机实测补丁，去除重复目录。

### Added

- **`scripts/route_c_arx.py`**：Route C 参考实现（一阶 ARX 逐通道动力学模型），
  来自电池热真实案例。静态仿射 G1 判 NOT_LINEAR 后，用
  `T(t+1) = a*T(t) + b*Q(t) + c` 捕获热惯性；输出时间常数 tau、DC 增益、
  逐通道序贯仿真 relL2，并与 G1 静态基线做同口径对比。
- **S8 电池热案例**（`CASE_STUDIES_EXTENDED.md`）：Route C 首个动态系统
  闭环案例——G0 `simcenter_scalar_table` → G1 NOT_LINEAR (0.219) →
  ARX 动力学 mean relL2 0.072 vs 静态 0.159（2.2×，逐通道 1.6×-4.9×），
  含 OOD 局限说明（测试段温度范围超出训练段）。
- **MCP 闭环实测**：`g0_audit → g1_linearity → plan_training(Route C)` 在
  真实电池热数据上端到端跑通，g1 数值与独立脚本逐位一致。

### Fixed

- **Route C ARX 多输入修复**：输入增益改为 `(n_channels, n_inputs)` 矩阵，
  序贯仿真使用矩阵乘法；不再静默丢弃第二个及后续输入。新增单通道双输入
  确定性回归，验证系数恢复和 `relL2 < 1e-9`。
- **CGNS MultiBlock 导出修复**：多叶网格不再尝试把 MultiBlock 写成单个
  `.vtu`，改为写入 `<stem>_leaves/leaf_XXXX.*`；每个叶按实际数据类型选择
  `.vtu/.vtp/.vti/.vts/.vtr/.vtk`。新增嵌套 MultiBlock 展平和多叶导出回归。
- **G0 单输入文案修复**：N/A 条件改为“无输入变化（数值秩 0）”，避免把
  合法的一维参数或单输入动态案例误判为必须有至少两个输入。
- **CGNS MultiBlock 崩溃**：CGNS 文件天然多层嵌套 zone，pyvista 返回嵌套
  MultiBlock 树；`format_adapters.py` 新增 `_collect_leaves()` 递归展平，
  正确报告叶子网格与场数组，导出 VTU 支持单叶/多叶两种路径。

### Verified（真实文件实测）

- **G0 陷阱 16（CGNS 字节序）**：F:\GGGG.cgns（Siemens 飞机外流场，1453 点
  19 场）——结构读取正确、数值为垃圾（big-endian 文件），陷阱条目与
  Known limits 均已更新为实测措辞。
- **G0 陷阱 17（d3plot 版本碎片化）**：F:\d3plot（LS-DYNA，32.6 MB）——
  lasso-python 2.0.4 报 `Unknown file type`，G0 正确停止并建议导出替代格式。
- **箱体动臂 G1 零回归**：v0.6 代码重跑 max per-field relL2 = 1.983e-06
  EXACT，与 v0.1 起的历史结果逐位一致。
- **冒烟测试**：Windows 开发机 **37/37 PASS**；容器内最近一次完整运行是
  加硬化补丁前的 29/29，最终补丁仍需在同步后的容器中复测。

### Changed

- `SKILL.md` / `PACKAGE_MANIFEST.json` / 交付脚本版本号统一 0.5 → 0.6；
  交付包目录更名为 `cae-surrogate-advisor-v0.6`。

## v0.5 - 2026-12-14（Skill + MCP 一条龙）

### Added

- **`mcp/cae_advisor_mcp.py`**：五工具执行层，补齐 Skill 判定之后的自动化入口：
  - `env_probe()`：精确检测 A-F 路线依赖，返回可直接执行的
    `pip install ...` 缺失项，并报告 GPU、求解器和 Docker。
  - `g0_audit(path)`：统一调度 OpenFOAM、VTU/VTP、CGNS、TFRecord、d3plot、
    Ansys Twin Builder、Simcenter 和样本目录审计。
  - `g1_linearity(config)`：自动识别固定网格、几何变化和标量表，返回
    verdict、max/mean relL2、基线、秩、条件数和几何匹配距离。
  - `convert_format(...)`：检查格式与输出扩展名后导出 CGNS→VTU 或
    TFRecord/d3plot→NPZ。
  - `plan_training(...)`：从配置/manifest 统计训练与验证样本、输入维度，
    给出路线可行性、损失、验收清单和缺口。只有提供真实训练入口时才生成命令，
    MCP 本身从不启动训练。
- **开源实现主链**：`plan_training` 新增 `open_source_toolchain`，区分 A-F 路线
  的主栈、运行时、替代工具、安装命令和分步实现配方。Route D 不再只用
  `torch` 代表 PhysicsNeMo 可用，而是同时报告 PhysicsNeMo 与 PyTorch 状态。
- **Skill + MCP 路由**：`SKILL.md` 新增 MCP execution companion。MCP 可用时
  按 `env_probe → g0_audit → g1_linearity → plan_training` 执行，不可用时回退
  到同一组随包脚本。
- **Open-source-first 原则**：主 Skill 明确商业 FEA/CFD/ROM 可用于产生或打包
  数据，降阶、代理模型和训练实施默认推荐 EZyRB、SMT、pyMOR、PyDMD、
  OpenTURNS、PhysicsNeMo 等开源工具。
- **`mcp/requirements.txt`**：MCP server 的标准依赖；TensorFlow 和
  `lasso-python` 作为格式可选依赖。
- **`scripts/format_adapters.py`**：三类通用格式的审计/转换适配器：
  - **CGNS**：pyvista/VTK `vtkCGNSReader` 读取，列出 point/cell 数组，
    `--to-vtu` 导出后可直接交给 `linearity_check.py`
  - **tfrecord**：DeepMind MeshGraphNet 风格（`meta.json` + 每字段 raw bytes，
    `tf.io.parse_single_example` 解码），列出 shape/dtype/range，`--to-npz`
    导出首条记录
  - **d3plot**：LS-DYNA 二进制，依赖可选 `lasso-python`；缺依赖时给出安装提示
- 冒烟测试新增 tfrecord 合成用例（2 条记录 × 5 字段：mesh_pos/cells/
  node_type/velocity/pressure）。

### Fixed

- **标量 CSV 自动识别与路径/BOM 修复**：`g0_audit()` 现在识别单文件
  CSV/TSV 表并返回行列清单；`scalar_linearity_check.py` 以配置文件所在目录
  解析相对数据路径，并用 UTF-8 BOM 兼容方式读取表头。冒烟测试新增相对路径、
  UTF-8 BOM CSV 和 MCP CSV G0 回归用例。
- **MCP Dynamic ROM 目录识别**：`g0_audit()` 现在会检查一级场景子目录中成对的
  `*_exc.csv` / `*_out.csv`，不再把 Ansys Dynamic ROM 包误判为 `unknown_dir`；
  冒烟测试增加对应端到端回归用例。
- 补齐 MCP 缺失的 `_run()` 子进程封装；此前 Ansys G0 和格式转换路径会直接
  `NameError`。
- 修正 G1 判定解析：不再硬编码 `1e-3`/`per-field`，可识别
  `0.001`/`per-output`、非线性 verdict 和几何匹配污染标记。
- MCP server 同时兼容 1.x `FastMCP` 与 2.x `MCPServer`，避免新版 SDK
  导入时报 API 重命名错误。
- 标量表 G1 现在同时输出 fit/baseline 的 mean 与 max relL2，MCP 返回字段
  与网格版一致。
- G0 不再把 TFRecord/d3plot 判成 `unknown_file`，`.cgns` 也统一走格式适配器
  的 point/cell 数组与范围审计。
- `plan_training()` 不再把未知样本数写成 0，也不再硬编码输入维度。样本数
  无法确定时返回 `null` 并写入 `gaps`；训练入口不存在时不生成伪命令。
- MCP G1 默认把 basis 写到系统临时文件并返回 `basis_path`，避免静默写进只读
  数据目录；需要持久化时通过 `output` 显式指定。
- 库检测统一使用真实模块名（`ezyrb`、`pymor`、`pydmd`、`openturns`），修复
  跨平台大小写误报。

### Verified

- tfrecord 适配器：合成 2 条记录解码正确，shape/dtype/range 与写入一致；
  Anaconda 基环境（pyvista 0.46.4 / tensorflow 2.20.0 / h5py 3.16.0）
  冒烟测试 **31/31** 通过。
- MCP 直接调用覆盖：标量表 EXACT、固定网格 EXACT、几何变化 NOT linear、
  匹配距离污染、Ansys G0 子进程、TFRecord G0→NPZ 转换、d3plot 缺依赖提示、
  训练样本统计、命令生成保护、路线安装建议，以及 server 注册 5 个工具。
- MCP server 在 stdio 输入 EOF 后正常退出，`mcp 2.3.0` 下列表返回
  `env_probe/g0_audit/g1_linearity/convert_format/plan_training`。
- d3plot：本机未装 `lasso-python`，适配器按设计给出
  `python -m pip install lasso-python` 提示。
- CGNS：已通过 pyvista/VTK 路径实现；本机无真实 CGNS 样本，尚未做
  真实文件验证。

### Known limits

- CGNS 适配器依赖 VTK 的 CGNS reader，结构/场清单可正确读取，但**字节序不匹配
  时数值为垃圾**（G0 陷阱 16，F:\GGGG.cgns 实测）——待用 h5py 或真实
  little-endian 文件补验证；MultiBlock 嵌套 zone 已支持递归展平。
- d3plot 需要 `lasso-python`（可选依赖）；**lasso 不覆盖所有 LS-DYNA 版本变体**
  （G0 陷阱 17，F:\d3plot 实测 `Unknown file type` 报错），G0 正确停止并建议
  导出替代格式。
- 本机完成的是 MCP 函数级、工具注册和 stdio 启动测试；开发机 Docker 容器内
  的真实数据全流程仍需在同步后复测。
- `.rom` / Amesim `.ame` 仍为厂商私有容器，无内置读取器；顾问会在 G0
  停止并要求导出 CSV/VTU。

## v0.4 - 2026-12-11（Ansys Twin Builder 测试轮）

### Added

- **`scripts/ansys_g0_audit.py`**：自动识别并审计 5 类 Ansys Twin Builder
  数据包，无需网格：
  - Static ROM（`Snapshots/*.bin` 8 字节计数头 + float64、`doe.csv`、
    `settings.json`）：报快照矩阵、POD 谱、仿射 LOO、最小范数快照
  - Dynamic ROM（`<scenario>/*_exc.csv` / `*_out.csv`）：报各场景时间栅格、
    通道范围、输入/输出 SVD 降维谱
  - LPV（`dataInfo.txt` + 训练文件）：报调度参数、各文件时间范围、
    63% 上升时间
  - Thermal Model Identification（`Input_PortNames.txt` + `*.out`）：
    报阶跃响应范围、终值、FitErrorInfo
  - Response Surface（`inputs.dat` + `outputs.dat`）：报设计点范围、
    零输出点、1/2/3 阶 LOO
- 冒烟测试新增 Static ROM 与 Dynamic ROM 合成用例，以及零输出标量表用例。

### Changed（来自 9 个 Ansys 案例的增强建议）

- **Route C 细节**：新增 LPV 子路线（固定调度参数局部 LTI + PCHIP 插值、
  初始偏移对齐、单调度参数限制）；输入/输出通道多时先做 SVD 降维并用
  留出场景验证；阶跃响应按各自时间栅格拟合；Conservative pins 保留映射。
- **G0 陷阱表** 新增三条：(12) 5 类 Ansys Twin Builder 数据包布局；
  (13) 动态覆盖是轨迹级而非 min/max 盒级；(14) 零/近零输出用绝对误差。
- **G2 采样纪律**：动态数据要看输入时间轨迹；同一 min/max 下不同轨迹
  可能导致 ROM 失效（Siemens CFD 动态 ROM：4 个场景同范围，单场景 ROM
  在其它场景失败）。
- **G4 事故目录** 新增两条：零/小量级输出的相对误差失效（FEM 非线性
  snapshot 1 绝对误差 6.6e-7 m；Response Surface (0,0) 点）；单场景
  过紧容差导致 over-learned、其它场景发散（Twin Builder WS13.1）。
- **`scalar_linearity_check.py`**：支持 `;` 分隔（含空格）、`//` 表头；
  零/近零验证输出改用绝对误差并从相对统计中排除。

### Verified

- 真实 Ansys 数据包复测：WS12.1 Static ROM（30 快照、秩 1、仿射 LOO
  1.97e-14）；WS13.3 Dynamic ROM（4 场景 × 10,001 点）；WS11.2 LPV
  （12 文件、63% 上升时间 15.2–117 s）；WS11.1 Thermal ID（6 个 `.out`
  阶跃响应 + FitErrorInfo）；WS12.4 Response Surface（12 点、零输出点
  识别、1/2/3 阶 LOO）。

### Known limits（未变）

- **二进制容器（`.rom`、Amesim `.ame`）没有内置读取器。** 这不是说文件
  永远读不了：顾问会在 G0 明确报告"格式不支持"，停止拟合，并请你用原软件
  导出 CSV/VTU，或先补适配器；它不会绕过 G0 猜测解析。
- **tfrecord / CGNS / d3plot 适配器尚未内置。** 三者都有可行的开源读取
  路径（tfrecord: tensorflow；CGNS: pyvista/VTK 或 h5py；d3plot:
  lasso-python），待后续版本补充；在补上之前同样在 G0 停止并要求导出。

## v0.3 - 2026-12-11（测试轮更新：8 个 Simcenter ROM 案例）

### Added

- **`scripts/scalar_linearity_check.py`**：标量响应表 G1 闸门，无需网格。
  读取 Simcenter ROM Builder `.data`（`# Table format: XY` + 每列一行注释）、
  CSV/TSV 表头，或纯空白分隔数值；支持列名或列索选择、T/V 双文件或单文件
  按比例切分；输出与 `linear_predict.py` 兼容的 `scalar_basis.npz`。
  判定沿用标准化仿射拟合 + max relL2 + train-mean 基线 + N/A。
- 冒烟测试新增标量表用例（线性 / 非线性 / 常量输入 / 预测器往返），
  与原有网格用例一起由 `scripts/tests/run_smoke_tests.py` 覆盖。

### Changed（来自测试轮的增强建议）

- **Route E**：明确"先最小尺寸/项选择多项式，再 MLP"。Siemens 官方
  Compare models 的 44 系数高阶 RSM < 45 系数普通二次 RSM、且精度更高，
  作为一手证据写入 `G2_ROUTE_SELECTION.md` 与 `G1_LINEARITY_ROM.md`。
- **Route C**：补 time-domain vector fitting (TVDF) 与频域 Polymax /
  FRF vector fitting；对应 Siemens 电池热 TVDF 与整车 FRF Polymax 案例。
- **Route F**：补 Krylov moment matching (AKSA)、balanced truncation、
  minimal realization；pyMOR 支持情况写入 quick reference。对应
  MotorShaft 186,527→72 阶 Krylov 与 Beam2D BT/MinReal 案例。
- **G0 陷阱表**：新增两条——(10) 2D 场以颜色映射 PNG 导出时须反演
  colormap、取色标范围，否则 8-bit 量化淹没物理场（WakeFraction 案例
  RGB-POD 验证误差 ~52%）；(11) 标量 QOI 表不是网格场，用
  `scalar_linearity_check.py`。
- **G1 文档**：新增"标量 QOI 表（无网格）"小节，含西门子发动机 map
  实测数字与 Route E 的二次/三次多项式基线。

### Verified

- 真实 Simcenter `.data`（engine_mapping_T/V，4 输入 × 3 输出，
  15,102 train / 3,352 validation）：max relL2 1.635e-1 → NOT linear，
  与测试轮手工分析一致；baseline max 2.674e-1；`linear_predict.py`
  可直接消费生成的 `scalar_basis.npz`。
- 8 个 Simcenter ROM 案例的一致性核对全部通过（静态 RSM、Compare
  models、电池 TVDF、NLMassSpring、WakeFraction POD、FRF Polymax、
  MotorShaft Krylov）。详细记录见测试轮的问题清单（未随包分发）。

### Known limits（未变）

- 几何变化版暂不支持 `derived` 派生量。
- tfrecord / CGNS / d3plot / `.ame` / `.red` 内部格式仍无读取器
  （`.data`/CSV 标量表已由新脚本覆盖）。
- CFD/瞬态的架构路由仍依据官方示例，缺少自有实证。

## v0.2 - 2026-12-11

### Fixed（会改变结论正确性）

1. **`geometry_varying_linearity_check.py` 输入维度取错**：无条件读
   `cfg["inputs"]["keys"]`，对 docstring 宣称支持的 `loads_json` /
   `manifest_key`（只有 `key`）直接 KeyError → 改为从实际读到的输入向量取维度。
2. **判定口径：平均 → 最大值**。两个脚本原先用"各场 relL2 的平均"判定，
   1e-6 / 1e-6 / 2e-3 会被平均成 6.7e-4 而误判为 EXACT linear → 改为
   `field_arrays` 上的 **max**，并同时打印 mean。
3. **`linearity_check.py` 的 SVD 段内存爆炸**：float64 `np.stack(Ym)` 堆
   200 × n_out（箱体动臂约 2.8 GB，matmul 里又堆一次），与"memory-safe
   streaming"自相矛盾 → 单次读取 + float32 预分配缓存（`--svd-max`），
   训练集读取次数由 3 遍降为 1 遍。
4. **输入未标准化 / 秩亏无保护**：Re≈1e6 与角度≈25 混用时法方程条件数被
   平方；秩亏时 `np.linalg.solve` 报错或返回垃圾 → TRAIN 统计量标准化，
   改用 `lstsq` 最小范数解，并打印数值秩与条件数。
5. **悬空引用**：`G2_POD_SURROGATE.md` 指向并不存在的 `linear_predict.py`；
   G2/G4/案例集多处指向未随包分发的 `knowledge-map §x` → 前者补上真实脚本，
   后者改为自包含表述（案例集保留为出处说明）。
6. **`linear_predict.py` 负值输入解析失败**：argparse 把 `--mu -40061,...`
   当成选项（载荷数据里负值是常态）→ 入口处改写为 `--mu=...` 形式。

### Added

- **N/A 判定分支**（SKILL.md 的 G0 exit + 两个脚本）：输入为空、输入无变化、
  或 `n_train ≤ 系数个数` → 直接 N/A，不拟合、不推荐训练。案例集 S7 早已
  写明该分支，但流程与脚本此前都没有。
- **train-mean 基线**：每个测试工况同时给出"预测训练集均值场"的 relL2；
  拟合不优于基线时给出 WARNING（先查秩/覆盖，再谈非线性）。
- **匹配距离闸门**（几何版 `--match-tol`，默认 0.05）：归一化匹配距离超限时
  判定标注 `contaminated by matching error`，提示该 relL2 只是非线性的上界。
- **派生量支持**（固定网格版 config `derived`）：von Mises 等非线性泛函，
  单独报告、**不参与判定**，并附说明（预测张量、下游再算）。
- **`scripts/linear_predict.py`**：消费 `affine_basis.npz`（含 `mu_mean` /
  `mu_std` / `meta`）预测新输入的场，可写 VTU 并与真值比对。
- **固定网格版 `--audit`**：不拟合，只输出 G0 报告（splits / 网格 / 场 /
  掩码 / 各 split 输入极值 / 数值秩）；几何版 `--audit` 现在读取**全部**
  工况统计节点数与数组长度一致性（原先只看第一个工况）。
- 基文件自带元数据（`meta` JSON），新增 `--out`、`--thresh`、`--svd-max`。
- **随包冒烟测试** `scripts/tests/`：`make_fixtures.py` 生成 5 份合成数据集
  （线性 / 非线性 / 常量输入 / 欠定 / 几何变化），`run_smoke_tests.py`
  逐个调用脚本并校验判定分支（含派生量不参与判定、带符号输入的预测往返），
  任一检查失败退出码非零；缺少 scipy 时几何用例记为 SKIP 而非 FAIL。

### Changed

- 几何版 `split_cases` 不再只认 `split/{sid}.ext`：支持 `{sid}` 出现在任意
  位置（如 `case_{sid}.vtp`）与无 `{sid}` 的通配模式；空 split 直接报错。
- 缺失输入记录的处理统一为 `filter_missing`，对三种输入类型都生效。
- 几何版不再用 `float(x.split()[-1])` 从打印字符串还原数值。
- `PHYSICSNEMO_EXAMPLES.md`：本地 checkout 已是 physicsnemo **2.4.0a0**，
  v0.1 列出的"本地缺失"示例现已全部存在 → 改写为"以运行环境为准"的提醒；
  补充 2.4 新增示例（unified_external_aero_recipe / aerojepa /
  active_learning_aero / drop_test / openradioss_dataset_gen）与已核实的模型类
  清单；Ahmed RRMSE 0.21 / 0.16 / 0.11 已对照本地 README 复核一致。
- SKILL.md：新增 `metadata.version: 0.2`、G0 exit（N/A）、G1 判定口径
  （max + 基线 + 秩）、工具表、两条硬规则、版本小节。
- INSTALL.md：新增 Codex 安装位置（`~/.codex/skills/`），更新自检分支与清单。

- SKILL.md 的 `description` 由 744 字符压到 453：去掉 12 个库名（skill-creator 规范要求，且已在
  body/references 中），保留数据格式、CAE/FEA/CFD、surrogate、POD/ROM、neural operator 与
  advisor-only 边界；不点名 PhysicsNeMo，避免与 `physicsnemo-discover` 抢触发。

### Verified
- 合成数据端到端冒烟测试（512 节点、3 输入、U3 + S6 + von Mises、含掩码）：
  线性数据 max relL2 1.1e-15 → EXACT；非线性 → NOT linear 且触发基线
  WARNING；常量输入 → N/A；2 个训练样本 vs 4 个系数 → N/A；
  `linear_predict.py` 往返 relL2 2e-8 ~ 4e-8（float32 基的舍入量级，含负值输入）。
- `scripts/tests/run_smoke_tests.py`：8/8 检查通过（本机无 scipy，几何用例 SKIP）。
- 几何版（`loads_json` 输入、每工况节点数不同）跑通 `--audit` 与拟合：
  原先 KeyError 的路径已修复，匹配距离闸门按预期触发（该轮使用 numpy 实现的
  KDTree 桩件，真实 scipy 尚未在本机验证）。
- **2026-12-11 真实数据验证（RTX 3090 + physicsnemo 26.03 容器 + 真实 scipy，
  闭合上一条"桩件未验证"缺口）**：
  - 箱体动臂（固定网格版，112 train / 24 test，含 derived von Mises）：
    U_m / S_Pa 的 max test relL2 = 1.98e-06 → **EXACT**（与 v0.1 结论一致）；
    train-mean 基线 mean 0.214 / max 0.568；von Mises 2.6e-03 ~ 8.1e-03
    单独报告且未参与判定（派生量闸门按设计工作）。
  - Ahmed body（几何版，60 train / 15 test 子集，真实 cKDTree）：设计矩阵
    60×9 数值秩 9、条件数 13.9（输入标准化生效）；match-dist 中位 0.0052 /
    最大 0.2214 > `--match-tol 0.05`，WARNING 正确标注"relL2 为非线性上界"；
    判定 **NOT linear**（max 1.54），与 v0.1 结论一致。
  - PHYSICSNEMO_EXAMPLES 的 2.4 新增示例名已通过官方文档/仓库独立复核
    （unified_external_aero_recipe、aerojepa、active_learning_aero、
    drop_test、openradioss_dataset_gen）。

### Known limits（未变 / 仍开放）

- 几何变化版暂不支持 `derived` 派生量。
- tfrecord / CGNS / d3plot 读取适配器仍是 v0.3 计划项。
- CFD/瞬态的架构路由仍依据官方示例，缺少自有实证。

## v0.1 - 2026-12-09（2026-12-11 更新跨 agent 部署说明）

- 首个版本：五闸门流程（G0 审计 / G1 线性 / G2 路线 / G3 神经架构 /
  G4 训练纪律）+ 10 份参考文档 + 2 个 G1 脚本 + 2 份示例配置。
### Doc-fix 2026-12-11 (post-review)
- CASE_STUDY_BOOM / G1 / S6: 澄清 von Mises 两种口径（张量下游重算 ~1.2e-6 vs 直接线性拟合 2.6e-3~8.1e-3），v0.1 的 1e-6 不是错误，是部署口径；Peak ~0% 同理成立。
- Ahmed 子集(60/15, max 1.54)与全量(408/50/50, mean 0.542)口径标注，不可直接比较。
- 复核清单补 drop_test；SKILL.md G3 断行重排。
- CASE_STUDY_BOOM 开头措辞：原 "All numbers are means" 与表内 max 口径矛盾，
  改为 "除非另有标注为 mean；G1 表为 v0.2 的 max-per-field 复测"。
