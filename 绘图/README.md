# 绘图（D 题：山区洪涝灾害下无人机运输与通信协同优化）

论文插图专用目录。所有图都由这里的脚本直接从数据文件计算生成，不写死结果数值；数据更新后重新运行即可全部重画。只读取数据，不修改任何原结果。

## 目录

| 位置 | 内容 |
|---|---|
| `config.py` | 全部数据路径（数据位置变化时只改这里；原始数据可用环境变量 `RAW_DATA` 覆盖） |
| `common/io.py` | 数据读取：受限反序列化 PKL、按后缀读表格、稳定缓存键、音频解码与取帧；项目读取函数写在末尾 |
| `common/plot.py` | 建图（`figure`、`fixed_figure`）、统一导出与自动检查（`save`）、常用图元（图例、色条、热图、小提琴、三元图）、分组自助法 |
| `style/theme.py` | 字体、字号、尺寸与全局样式；`ACTIVE_SCHEME` 选定配色 |
| `style/palettes.py` | 配色方案注册（填充色 + 同色相深色描边、顺序与发散色图） |
| `style/design_board.py` | 配色样张（讨论用），`python -m style.design_board [方案名]` |
| `q1/`、`q2/`…… | 各问绘图源码；每个模块有 `FIGS = [(编号, 函数), ...]`，`run.py` 为该问入口 |
| `scene3d/` | 三维组（3D-01 ~ 05）：`core.py` 为三维公共层（地形块、光照、相机、投影与文字叠加），依赖可选组 viz（pyvista） |
| `make_all.py` | 一键重画 |
| `output/q1/`……、`output/3d/` | 成图：PNG（300 dpi）与 PDF（嵌入字体），以及记录关键数值的 `stats.json` |
| `cache/` | 新增计算的中间结果（栅格场、ALNS 重跑轨迹、选址重建等，文件名带版本号），不入库，可随时删除，重画时自动重算 |

## 运行

本项目用 uv 管理环境，绘图脚本通过 `uavr` 包读取与求解代码同一口径的数据（场景、航段、结果）：

```bash
cd 绘图
uv run --project .. python make_all.py              # 重画全部
uv run --project .. python make_all.py q1           # 只重画问题一
uv run --project .. python -m q1.run Q1-05 Q1-13    # 只重画指定编号
uv run --project .. python -m style.design_board    # 配色样张
uv run --extra viz --project .. python -m scene3d.run          # 三维组（需可选组 viz）
```

`make_all.py` 不带参数时也会画三维组；环境里没有 pyvista 时打印提示后跳过（`uv run --extra viz --project .. python make_all.py` 可一次画全）。

数据来源：`results/q1/` ~ `results/q4/`（各问正式结果，git 标签 q1-v1.0 ~ q4-v1.0，其中问题三含通信预处理 `results/q3/comm/`）、`data/processed/`（规范化数据与地理图层），以及 `uavr` 包（与求解同一实现的内核、通信库、问题四子集表）。

依赖：matplotlib ≥ 3.6、numpy、pandas、scipy；三维组另需 pyvista（可选组 viz，含 VTK）；按需：cmcrameri（科学色图）、squarify（矩形树图）、librosa（语谱图）、opencv-python（视频帧）、ffmpeg。

## 约定

- **字体**：中文宋体，英文和数字 Times New Roman，公式 STIX。中文不能与 `$...$` 写在同一字符串中，否则显示成方框。
- **字号**：按印刷尺寸，坐标轴标签 9 pt，刻度与图例 8 pt。
- **尺寸**：通栏宽 160 mm，三分之二栏 107 mm，半栏 78 mm。
- **一图一文件**：不拼子图，便于手动拼版。需要上下拼接的组件用 `P.fixed_figure` 固定左右边距，并以 `P.save(..., tight=False)` 导出，时间轴严格对齐。
- **图内**：不放标题和说明文字，说明写进论文图注。每种颜色、标记、线型、纹理、参考线都要有图例或直接标注；色条要写量名和单位。
- **配色**：
  - 同一类别全篇固定颜色；
  - 浅色只作填充，线条与描边用同色相深色；
  - 有符号量用发散色图，白色居中；
  - 灰色只给基线与中性类。
- **自动检查**：
  - `P.save` 在导出前检查文字重叠、越界、缺字和自动布局失效，并做图例审查：图例遮挡数据、文字压数据点、多色编码却无图例；
  - 结果在终端逐图打印，`OK` 表示通过；
  - 自动检查只是辅助，每张图仍需人工看图确认。

## 编号与命名

- 文件名格式为 `Q{问}-{两位编号}{可选字母}_{中文短名}`，例如 `Q1-05_时长口径BlandAltman图`。
- 同一图型的多个组件加字母（`Q1-06a～i`），按样本出的变体加后缀（`Q3-09_11`）。
