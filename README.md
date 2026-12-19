# MajSoul Decision2 Plugin（雀魂实时决策辅助插件）

基于 **Google Gemini Decisions API (`gemini-decision-2`)** 的 **Windows Steam 版雀魂麻将（四人麻将）** 实时视觉识别与透明悬浮层决策辅助插件。

专为理性打牌场景设计：当你面对两张切牌收益接近、难以在 5+20 秒内人脑算清的局面时，插件通过视觉识别还原手牌与场况，调用 `gemini-decision-2` 的 `choice` 概率接口（零输出 Token、亚秒级延迟），将每张牌的**切牌推荐概率**与**吃/碰/杠/立直/和/跳过**操作概率实时覆盖显示在游戏画面对应位置上。

> **免责声明**：本项目采用纯视觉截屏 + 透明覆盖层方案，**不注入游戏进程、不读写内存、不自动代打、不修改任何客户端文件**。请仅用于学习、复盘或人机/友人房练习，遵守雀魂官方用户协议。

---

## 核心特性

- **极速概率决策 (`gemini-decision-2`)**：直接获取校准后的多选概率分布，零输出 Token 损耗，热连接响应约 `350~500 ms`。
- **透明鼠标穿透悬浮层 (`PySide6`)**：
  - 自动锁定 Steam `Jantama_MahjongSoul.exe` 窗口客户区，完整适配 **Windows 高 DPI 缩放（100% / 125% / 150%+）**、窗口化与全屏模式；
  - 启用 Windows `WDA_EXCLUDEFROMCAPTURE`，悬浮标签**肉眼清晰可见但对截屏隐身**，永不自遮挡；
  - 切离雀魂窗口自动隐藏并暂停抓帧，切回自动恢复；
  - Top 1 推荐切牌绿色高亮（标注 `切 XX%`），若次优解与首选概率差 ≤ 12% 自动琥珀色高亮提醒“接近选择”。
- **皮肤库映射机制 (`skins/<skin>/`)**：
  - 采用两阶段模板匹配（灰度初筛 + Top 3 彩色复核，单帧手牌识别 ~37 ms），将不同皮肤的牌面统一映射为标准日麻编码（`1m-9m / 1p-9p / 1s-9s / 1z-7z / 0m/0p/0s`）；
  - 内置**对局自动收集未知牌**机制（`skins/<skin>/unlabeled/`），便于快速补齐新皮肤模板。

---

## 工作流程

```text
Steam 雀魂窗口 (Jantama_MahjongSoul.exe)
  │  Win32 进程锁定 + Per-Monitor DPI + mss 抓帧
  ▼
16:9 视口提取 & 视觉识别 (src/vision/)
  │  手牌(13+1 / 悬停检测) · 四家牌河 · 宝牌指示牌 · 鸣牌按钮
  │  通过 skins/<skin>/ 皮肤库映射为标准麻将编码
  ▼
Gemini Decision 2 决策引擎 (src/decision_engine.py)
  │  v1beta/decisions (choice 模式 · 0 output tokens)
  ▼
透明鼠标穿透悬浮层 (src/overlay.py)
     在手牌与操作按钮正上方实时渲染推荐概率
```

---

## 项目结构

```text
majsoul_plugin/
├── main.py                      # 实时悬浮层插件主入口
├── requirements.txt             # Python 依赖清单
├── .env.example                 # 环境变量配置模板
├── src/
│   ├── config.py                # 配置加载（API Key、代理、皮肤、轮询间隔）
│   ├── models.py                # 牌局状态与决策结果数据结构
│   ├── capture.py               # Steam 进程窗口定位、前台检测与 mss 截屏
│   ├── decision_engine.py       # Gemini Decisions API (gemini-decision-2) 客户端
│   ├── overlay.py               # PySide6 透明鼠标穿透覆盖层（DPI 适配 + 防自截屏）
│   └── vision/
│       ├── layout.py            # 16:9 归一化布局（手牌 / 四家牌河 / 宝牌 / 按钮）
│       ├── skin_mapper.py       # 皮肤模板库加载与两阶段匹配（含红宝牌区分）
│       └── recognizer.py        # 牌面、牌河、宝牌、鸣牌按钮识别与未知牌自动收集
├── skins/
│   └── default/
│       ├── manifest.json        # 默认牌面皮肤配置与别名映射
│       ├── tiles/               # 默认牌面模板（37/37 全牌面已齐备，含红宝牌）
│       └── actions/             # 操作按钮模板（吃 / 碰 / 杠 / 立直 / 和 / 跳过）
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
# 设为 0 可关闭未知牌自动收集
MAJSOUL_COLLECT_UNLABELED=1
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

## 扩展与补全皮肤模板

当需要补齐剩余牌面或适配新牌面皮肤时，有两种方式：

1. **自动收集（推荐）**：保持 `MAJSOUL_COLLECT_UNLABELED=1`，正常对局中遇到的未知牌会自动去重保存到 `skins/<skin>/unlabeled/`，核对后重命名为标准编码（如 `1m.png`、`0p.png`）移入 `skins/<skin>/tiles/` 即可。
2. **从截图批量提取**：
   ```powershell
   python tools/extract_templates.py --image shot.png --hand 1m,2m,3m,_,_,6m,7m,8m,9m,0m,_,_,_,_ --skin default
   ```

---

## 开发进度与后续计划

- [x] `gemini-decision-2` 切牌与鸣牌概率引擎接入
- [x] Steam `Jantama_MahjongSoul.exe` 进程窗口锁定、前台感知与高 DPI 适配
- [x] PySide6 透明鼠标穿透悬浮层（含 `WDA_EXCLUDEFROMCAPTURE` 防自截屏）
- [x] 默认牌面皮肤映射与两阶段快速匹配（**37/37 全牌面已补齐**，含红宝牌 `0m/0p/0s`）
- [x] `吃 / 碰 / 杠 / 立直 / 荣和 / 跳过` 操作按钮识别（支持 3~4 按钮同时弹出）与鸣牌概率显示
- [x] 适配吃/碰/杠副露后的手牌进张分离定位（完整支持 13+1 / 10+1 / 7+1 / 4+1 / 1+1）
- [ ] 补齐 `自摸 (tsumo)` 按钮模板
- [ ] 补全场风/自风/余牌数/点数 OCR 识别以进一步提升残局与防守决策准确度
- [ ] 支持更多自定义牌面皮肤库切换与快捷键/托盘控制
