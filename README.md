# Bad Apple!! 在 Baihua 超导量子芯片上的逐像素真机测量

在 Quafu 量子计算云平台的 Baihua 超导量子芯片上，逐像素制备叠加态并重复测量，用真机测量统计重建《Bad Apple!!》全片 32×24 画面。视频中的画面不是本地仿真，而是芯片真实测量结果；噪点主要来自真实的读出误差。

- 开源数据与代码仓库：https://github.com/BH3GEI/bad-apple-baihua-quantum
- B 站成片：https://www.bilibili.com/video/BV1NoShzuEMB/

## 1. 怎么把量子比特变成画面（四点）

1. **每个像素对应 1 个量子比特。** 像素亮度记为 p（0 为黑、1 为白）。对该比特施加单比特旋转门 Ry(θ)，θ = 2·arcsin(√p)，制备后测得 1 的概率为 p：黑色保持 |0⟩（θ = 0），白色旋转 π 到 |1⟩（θ = π），灰色制备在 |0⟩ 与 |1⟩ 的叠加态。
2. **在 Baihua 真机上重复测量 1024 次。** 每个任务把 128 个比特各制备一次，同一电路重复执行 1024 次（shots = 1024），每次末尾测量一次。对每个比特，取 1024 次中测得 1 的比例作为该像素的灰度。
3. **读出误差如实呈现，不做校正。** 画面噪点主要来自读出误差：白读成黑（制备 |1⟩ 测得 0）约 8–9%，黑读成白（制备 |0⟩ 测得 1）约 2%（本项目各批次校准实测，工作比特中位数区间分别为 8.1%–9.0% 与 2.0%–2.2%，均为所选批次校准数据实测值）。所有画面数值都是未校正的原始测量统计，未做读出误差校正，也未使用其他误差缓解方法，未做任何时间或空间平滑。
4. **全程只用单比特门，无纠缠门。** 所有电路只包含 Ry 与测量，不含 CZ/CNOT 等双比特（纠缠）门，比特之间没有纠缠。本片不是量子加速算法，也不表示量子计算在该任务上更快。

补充说明：平台的 `correct` 参数固定为 False（见 `src/qf.py`），即平台侧同样不做读出误差校正。

全片实测结果（全部 9858 个任务已完成并核对）：

- 9858 个像素编码任务全部成功取回，无失败任务。北京时间 2026-12-13 07:43 首次提交，2026-12-25 00:28 提交最后一批，按北京时间提交日期计共 13 个提交日；测量结果于 2026-12-13 至 2026-12-25 全部返回（最后一批返回时间为北京时间 2026-12-25 05:38，从首次提交到最后一批返回共跨越 13 个自然日，含首尾日）。
- 全部 1643 个采样帧（共 1643×768 个像素）的实测灰度与理论亮度的整体 Pearson 相关系数 r = 0.9953；逐帧 r 中位数为 0.9937（10% 分位 0.9732）。
- 12 个校准批次（每批 2 个读出校准任务）工作比特的实测校准中位数区间：白读成黑 P(0|1) 为 8.105%–8.984%，黑读成白 P(1|0) 为 1.953%–2.246%。

## 2. 电路与数据解析

每个任务为 128 个比特的电路（逻辑比特 i 编码 1 个像素）：

```
OPENQASM 2.0;
include "qelib1.inc";
qreg q[128];
creg c[128];
ry(θ_0) q[0];   // θ = 0 的比特不加门，等价于恒等
...
measure q[0] -> c[0];
...
```

- Baihua 不支持中途测量与中途复位（编译器报 Mid-circuit measurement detected），因此每个任务每个比特只编码 1 个像素，靠多任务累加完成整帧。
- 像素流顺序：从原片第 0 帧起，每 4 帧取 1 帧（原片 6570 帧，共 1643 个采样帧），每帧按行优先展开为 768 个亮度值 p ∈ [0,1]，依次拼接成全局像素流，每 128 个像素一个任务，共 9858 个任务。
- 一帧 768 像素正好 6 个任务；其中 6 个采样帧（采样帧序号 64、397、563、588、921、1087）的前半与后半任务分属不同提交批次。
- 比特映射：平台编译器会在 `target_qubits` 内自行布局，真实物理比特映射从返回结果的 `transpiled` 字段中 `measure q[i] -> c[j]` 行解析，逐任务保存在 `t_<k>.npz` 的 `phys` 数组（`phys[j]` 为逻辑比特 j 对应的物理比特编号）。
- 计数字符串：`count` 的键为 128 位二进制字符串，最右字符为经典位 c[0] 的结果，`s[::-1][i]` 即经典位 `c[i]` 的结果，对应第 i 个像素；该像素所在的物理比特为 `phys[i]`（`transpiled` 中 `measure q[...] -> c[i]` 的 q 下标，注意 q 下标是物理比特号，与经典位序号不一定相同）。单比特测得 1 的次数 `ones[j] = Σ_s count[s] × bit_j(s)`，像素灰度为 `ones[j] / 1024`。

## 3. 读出校准与选比特

- 每日（按北京时间）首批任务前先提交 2 个读出校准任务：`cal0` 对全部候选比特不加旋转（制备 |0⟩）测量 1024 次，`cal1` 加 `ry(π)`（制备 |1⟩）测量 1024 次。
- 候选比特为当日 `chipinfo` 中单比特门保真度 ≥ 0.99 的比特，共 146 个；按实测误差 `P(1|0) + P(0|1)` 升序选出 128 个工作比特（`src/qf_full.py`）。
- 配额与提交节奏：平台免费配额为每北京时间自然日 1000 个任务。任务编号（Quafu tid）在提交当日确定，但平台的返回时间取决于平台排队，部分批次在提交次日或更晚才返回。
- 特殊情况（数据中的实际记录）：
  - 2026-12-14 批次跨零点继续提交：12-14 当日提交 773 个像素任务，12-15 零点后又提交 225 个，共 998 个，这 225 个任务的 `session` 字段记为 `2026-12-14`（沿用 12-14 的校准与选比特）。
  - 2026-12-18 批次只提交 150 个像素任务后平台暂停接收，剩余额度在后续日期补交。
  - 12-19、12-20、12-21、12-22 批次：当日校准任务在提交前 10 分钟内未返回，故先沿用最近一次已完成校准选出的 128 个工作比特提交；当日校准返回后，代码补记了当日校准实测的读出误差数值（`median_p1_given0_chosen` 等字段与 `p1_given0` / `p0_given1` 字典），但当日工作比特清单未更换（`sessions.<日期>.qubits_from` 记录了该批次直接沿用的比特清单来源批次）。
  - 2026-12-15 没有独立的 `session` 条目（当日的提交都属于 12-14 批次）。
  - 2026-12-25 批次（最后 338 个任务）：当日校准在提交前 10 分钟内未返回，先沿用 2026-12-24 校准选出的比特提交（`qubits_from` 为 `2026-12-24`）；当日校准返回后已补记实测误差并清除挂起标记（`median_p1_given0_chosen` 2.05%、`median_p0_given1_chosen` 8.20%）。

## 4. 仓库与 Release 文件说明

仓库内（`data/`）：

| 文件 | 内容 |
|---|---|
| `meta.json` | 采样参数（分辨率 32×24、step 4、shots 1024、每任务比特数 nq=128、任务总数 K=9858）与逐任务记录（tid、提交时间 t_submit、完成时间 t_done、批次 session、状态）及逐批校准结果 |
| `chipinfo_<日期>.json` | 各批次提交时获取的芯片信息：比特坐标、单比特门保真度、T1/T2、耦合器、平台校准时间与全局统计 |
| `cal_<日期>_cal0.json.gz`、`cal_<日期>_cal1.json.gz` | 各批次读出校准任务的原始返回（含 `count` 与 `transpiled`） |
| `res.npz` | 组装结果：`ones[F,24,32]`（各像素 1024 次中测得 1 的次数）、`sample[F,24,32]`（从 1024 次结果中按计数加权随机抽取的 1 次测量，0/1）、`phys[F,24,32]`（该像素映射到的物理比特号）、`tid[F]`（每帧第一个任务的编号）、`have[F]`（该采样帧是否已取齐）、`session[F]`（该帧第一个任务所属批次日期） |
| `task_table.csv` | 每个任务一行：task_index、quafu_tid、session_date_bj、pixel_start_global、sample_idx_first、status |
| `phys_map.npz` | shape (9858, 128) int16：第 k 行第 j 列是任务 k 第 j 个逻辑比特对应的物理比特编号 |

Release v1.0（已发布）：https://github.com/BH3GEI/bad-apple-baihua-quantum/releases/tag/v1.0

- `quafu-baihua-raw.tar.gz`（约 145.6 MB，19716 个文件）：全部 9858 个任务的原始返回 `raw_<k>.json.gz`（含平台返回的 `count`、`transpiled`、`tid` 等字段）与逐任务整理结果 `t_<k>.npz`（`ones`、`sample`、`phys`）。解压到 `work/qf_full/` 目录。
  - SHA256：`f32af85e13fd7c8ba7faa92005501e6edecb837bce4eaa0dcde4e7da3e992ea4`
- `frames_32x24.npy`（也在仓库 `data/` 中）：理论亮度矩阵，shape (6570, 24, 32) float16，值为 [0,1] 的亮度 p，由原作 6570 帧剪影图经 BOX 降采样得到，供对照使用。

帧与任务的对应关系：第 s 个采样帧（对应原片第 `4s` 帧）的像素 i（行优先，`i = r*32 + c`）来自任务 `k = 6s + i//128` 的第 `j = i%128` 个逻辑比特，映射到的物理比特为 `phys_map[k][j]`，该像素的实测灰度为 `ones[s, i//32, i%32] / 1024`（`ones` 形状为 (1643, 24, 32)）。

## 5. 复现

环境：Python ≥ 3.10，`pip install -r requirements.txt`（依赖 numpy、pillow、quafusqc）。需要 Quafu 平台账号与 Token：设置环境变量 `QUAFU_TOKEN`，或在仓库根目录创建 `private/quafu.json`（`{"api_token": "..."}`，已被 `.gitignore` 忽略，请勿提交）。如需代理访问平台，自行设置标准环境变量 `HTTPS_PROXY`。

```bash
# 1) 亮度矩阵：自备原作剪影帧目录（s_0000.png .. s_6569.png），或者使用仓库 data/frames_32x24.npy
python src/prep_frames.py --src-dir <剪影目录> --out-dir work --res 32x24

# 2) 采样与取回（按配额分批；可加 --quota 控制当日提交数）
python src/qf_full.py --root . --quota 1000

# 3) 组装为 res.npz（写入 work/qf_full/res.npz）
python src/qf_assemble.py full .

# 4) 生成任务表与映射表（写入 data/）
python src/make_task_table.py --root . --out-dir data

# 5) 独立核对：用原始计数重算并与 res.npz、task_table 对照，计算与理论亮度的相关系数
python src/verify_data.py --data-dir data --raw-dir work/qf_full --theory data/frames_32x24.npy
```

作者已对全部 9858 个任务运行上述全量核对，结果为 `ERRORS: 0`（`task_table.csv`、`phys_map.npz` 与 `meta.json`/逐任务 `phys` 一致；9858 个任务的原始计数重算与 `t_<k>.npz`、以及 1643 个采样帧与 `res.npz` 完全一致）。

`verify_data.py` 只加 `--data-dir`（不加 `--raw-dir`）时也能做轻量核对：检查 `res.npz` 的维度与完整帧标记、每帧首任务编号与 `meta.json` 是否一致、任务表与 `meta.json` 是否一致。

### 4K 渲染（`src/render_full.py`）

```bash
# 准备目录：work/qf_full/{meta.json,res.npz,chipinfo_<日期>.json}，work/frames_32x24.npy，fonts/ 字体
mkdir -p work/qf_full
cp data/meta.json data/res.npz data/chipinfo_*.json work/qf_full/
cp data/frames_32x24.npy work/
# fonts/ 需自备 NotoSansSC-Regular.ttf 与 NotoSansMono-Regular.ttf（或用 --fonts-dir 指定目录），也可用 --audio-file 指定音轨
python src/render_full.py out.mp4 --data-root . --audio
```

- 渲染器会拒绝渲染范围内尚未取齐的采样帧（报「尚未取齐，拒绝渲染正式片」），测试旧数据时须显式加 `--allow-incomplete`。
- 片头为 5 页说明页（共 38 秒），正片 219 秒（6570 帧，30 fps，每个采样帧保持显示 4 帧），总长 257 秒；音轨在片头静音段之后与正片第 0 帧对齐。
- 编码参数：libx264，preset medium，CRF 14，yuv420p，BT.709（limited range，color_primaries/color_trc/colorspace 均标记为 bt709），AAC 48 kHz 立体声 320 kbps，响度归一化 loudnorm I=-14 LUFS、TP=-1 dBTP、LRA=11。
- `--audit` 可对片头各页与代表性正片帧做文字边界与重叠检查；`--stills` 可导出说明页与指定帧的 PNG。

## 6. 查询限制与版权

- 原始返回中的任务编号（Job ID / tid）只有平台账号所有者可登录 Quafu 平台查询状态与详情；所有原始返回数据（`count` 等）已随本仓库与 Release 公开，任何人无需登录平台即可核对每个像素。
- 代码以 MIT 许可提供（见 LICENSE）。由本项目产生的测量统计数据与映射表可自由使用、注明出处。
- 《Bad Apple!!》原曲及画面版权归原作者（上海爱丽丝幻乐团 / ZUN，以及该曲各版本的相关创作者）所有。本片仅把它作为测试图样使用，仓库不分发原作完整帧图像与音频；如需重建音画同步成片，请自备音频。
