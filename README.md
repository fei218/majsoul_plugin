# MajSoul Decision2 Plugin（雀魂实时切牌决策辅助插件）

基于 **Google Gemini Decisions API (`gemini-decision-2`)** 的 **Windows Steam 版雀魂麻将（四人麻将）** 实时视觉识别与透明悬浮层决策辅助插件。

专为理性打牌场景设计：当你面对两张切牌收益接近、难以在 5+20 秒内人脑算清的局面时，插件通过视觉识别还原自家手牌（含副露）、宝牌指示牌与四家牌河，调用 `gemini-decision-2` 的 `choice` 概率接口（零输出 Token、亚秒级延迟），将每张手牌的**切牌推荐概率**实时覆盖显示在对应牌正上方。

> **免责声明**：本项目采用纯视觉截屏 + 透明覆盖层方案，**不注入游戏进程、不读写内存、不自动代打、不修改任何客户端文件**。请仅用于学习、复盘或人机/友人房练习，遵守雀魂官方用户协议。

---

## 核心特性

- **极速切牌概率决策 (`gemini-decision-2`)**：
  - 使用 Google Decisions API `choice` 模式，零输出 Token 损耗，热连接响应约 `320~480 ms`；
  - 默认专注**切牌决策概率**（避免鸣牌弹窗干扰与冗余请求），进张/换牌瞬间清空旧标签并经双帧防抖过滤过场动画。
- **全手牌形态与默认皮肤 37/37 完整覆盖**：
  - 默认牌面模板库已补齐 **全部 37 张牌**（`1m-9m / 1p-9p / 1s-9s / 1z-7z` 及红宝牌 `0m / 0p / 0s`）；
  - 动态扫描连续立牌与摸牌间隙，完整支持门前清及 **0/1/2/3/4 副露** 后的进张手牌（`13+1 / 10+1 / 7+1 / 4+1 / 1+1`）及鼠标悬停抬起牌；
  - 采用两阶段模板匹配（灰度初筛 + Top 3 彩色复核），单帧手牌识别约 `37 ms`。
- **透明鼠标穿透悬浮层 (`PySide6`)**：
  - 按进程名自动锁定 Steam `Jantama_MahjongSoul.exe` 窗口客户区，完整适配 **Windows 高 DPI 缩放（100% / 125% / 150%+）**、窗口化与全屏模式；
  - 启用 Windows `WDA_EXCLUDEFROMCAPTURE`，悬浮标签**肉眼清晰可见但对截屏隐身**，永不自遮挡；
  - 切离雀魂窗口自动隐藏并暂停抓帧，切回自动恢复；
  - Top 1 推荐切牌绿色外框 + `切 XX%` 高亮，若次优解与首选概率差 ≤ 12% 自动琥珀色高亮提醒“接近选择”，右上角状态栏同步显示首选牌与延迟。

---

## 工作流程

```text
Steam 雀魂窗口 (Jantama_MahjongSoul.exe)
  │  Win32 进程锁定 + 前台感知 + Per-Monitor DPI + mss 抓帧
  ▼
16:9 视口提取 & 视觉识别 (src/vision/)
  │  立牌与摸牌(支持 0~4 副露 / 悬停检测) · 自家副露 · 宝牌指示牌 · 四家牌河
  │  通过 skins/<skin>/ 皮肤库映射为标准麻将编码
  ▼
Gemini Decision 2 决策引擎 (src/decision_engine.py)
  │  v1beta/decisions (choice 模式 · 0 output tokens)
  ▼
透明鼠标穿透悬浮层 (src/overlay.py)
     在每张手牌正上方实时渲染切牌推荐概率
```

---

## 项目结构

```text
majsoul_plugin/
├── main.py                      # 实时悬浮层插件主入口（默认纯切牌决策模式）
├── requirements.txt             # Python 依赖清单
├── .env.example                 # 环境变量配置模板
├── LICENSE                      # MIT License
├── src/
│   ├── config.py                # 配置加载（API Key、代理、皮肤、防抖与轮询间隔）
│   ├── models.py                # 牌局状态与决策结果数据结构
│   ├── capture.py               # Steam 进程窗口定位、前台检测与 mss 截屏
│   ├── decision_engine.py       # Gemini Decisions API (gemini-decision-2) 客户端
│   ├── overlay.py               # PySide6 透明鼠标穿透覆盖层（DPI 适配 + 防自截屏）
│   └── vision/
│       ├── layout.py            # 16:9 归一化布局（手牌 / 副露摸牌间隙 / 牌河 / 宝牌）
│       ├── skin_mapper.py       # 皮肤模板库加载与两阶段/多尺度匹配（含红宝牌区分）
│       └── recognizer.py        # 手牌、副露、牌河、宝牌识别与可选未知牌收集
├── skins/
│   └── default/
│       ├── manifest.json        # 默认牌面皮肤配置与别名映射
│       ├── tiles/               # 默认牌面模板（37/37 全牌面已齐备，含红宝牌）
│       └── actions/             # 操作按钮模板（保留供扩展）
└── tools/
    ├── test_decision_api.py     # Gemini Decision 2 接口连通性与延迟测试
    ├── extract_templates.py     # 从截图批量提取/扩展皮肤模板工具
    └── test_offline.py          # 使用本地截图离线验证识别与覆盖层渲染
```

---

## 快速开始

### 1. 环境要求
- Windows 10 / 11
- Python 3.10+（推荐 3.12）
- Steam 版雀魂麻将（`Jantama_MahjongSoul.exe`）
- Google AI Studio 的 Gemini API Key（需支持 `gemini-decision-2`）

### 2. 安装依赖
```powershell
pip install -r requirements.txt
```

### 3. 配置 API Key
复制 `.env.example` 为 `.env` 并填入你的 API Key：
```env
GEMINI_API_KEY=your_api_key_here
# 如需代理访问 Google API，取消下面注释
# HTTPS_PROXY=http://127.0.0.1:7890
MAJSOUL_SKIN=default
# 适配新皮肤时可设为 1 开启未知牌自动收集，默认 0 关闭
MAJSOUL_COLLECT_UNLABELED=0
```

### 4. 测试 API 连通性
```powershell
python tools/test_decision_api.py
```

### 5. 启动实时辅助悬浮层
打开 Steam 版雀魂进入四人麻将对局，然后运行：
```powershell
python main.py
```

---

## 扩展自定义皮肤

如需适配非默认牌面皮肤，只需在 `skins/<你的皮肤名>/` 下建立对应目录：
1. 在 `.env` 中设置 `MAJSOUL_SKIN=<你的皮肤名>` 与 `MAJSOUL_COLLECT_UNLABELED=1`，对局中自动将未知牌裁切至 `skins/<你的皮肤名>/unlabeled/`，核对后重命名为标准编码（如 `1m.png`、`0p.png`）移入 `tiles/`；
2. 或直接从截图批量提取：
   ```powershell
   python tools/extract_templates.py --image shot.png --hand 1m,2m,3m,_,_,6m,7m,8m,9m,0m,_,_,_,_ --skin my_skin
   ```

---

## 已完成里程碑 (v1.0)

- [x] `gemini-decision-2` 实时切牌概率引擎接入（零输出 Token，亚秒级响应）
- [x] Steam `Jantama_MahjongSoul.exe` 进程窗口锁定、前台感知与高 DPI（100%/125%/150%+）精准适配
- [x] PySide6 透明鼠标穿透悬浮层（含 `WDA_EXCLUDEFROMCAPTURE` 防自截屏、Top 1 绿色与接近选项琥珀色高亮）
- [x] 默认牌面皮肤库 **37/37 全牌面覆盖**（含红宝牌 `0m/0p/0s`）与两阶段快速匹配（~37 ms/帧）
- [x] 完整支持门前清与 **0~4 副露** 手牌定位（`13+1 / 10+1 / 7+1 / 4+1 / 1+1`）及双帧动画防抖
- [x] 默认启用专注**切牌决策概率**模式，界面简洁稳定

## License

[MIT](LICENSE)
