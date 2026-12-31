# A 股多因子量化选股模型（事件驱动 + 波动率 + 涨速/板块）

一个从零构建、可运行、可复现的 A 股多因子量化研究工程（Python）。覆盖三类因子——**事件驱动**、**股价波动分析**、**涨速与行业/板块/概念动量**——并提供完整的因子检验（IC / RankIC / ICIR / 五分位分层）、多因子合成（线性权重或等权）、T+1 交易回测（含手续费、印花税、滑点、涨跌停与停牌约束）以及 Markdown/HTML 报告。

> 线上数据源以 **akshare（免 token）** 为主（东财/新浪行情 + 同花顺行业与概念板块指数 + 东财事件接口），**baostock（免 token）** 做行业分类与行情兜底；同时附带**离线合成数据生成器**，无网络也能跑通全流程与 CI。
> 本项目仅用于研究与教学，不构成任何投资建议，也不包含实盘交易/券商对接。

---

## 1. 快速开始

```bash
# 1) 安装依赖（Python >= 3.9；本机验证环境 Python 3.10.10）
pip install -r requirements.txt

# 2) 离线 smoke test（不联网，生成合成数据并跑完整流水线）
python -m ashare_quant pipeline --config configs/synthetic.yaml --out reports/synthetic_smoke

# 3) 线上数据：拉取 / 刷新缓存（首次约 12~15 分钟，后续走缓存秒级）
python -m ashare_quant fetch --config configs/default.yaml

# 4) 因子检验（IC / 分层）→ reports/ic_report.md|html、ic_table.csv
python -m ashare_quant factor --config configs/default.yaml --out reports

# 5) 近 3 年回测 → 净值/交易/候选股/报告
python -m ashare_quant backtest --config configs/default.yaml --out reports

# 6) 仅根据已有运行结果重写报告（或 --force 重算）
python -m ashare_quant report --config configs/default.yaml --out reports

# 7) 一键全流程（fetch 缓存存在时等价于 factor + backtest + report）
python -m ashare_quant pipeline --config configs/default.yaml --out reports

# 8) 单元测试
python -m pytest -q

# 9) 神经网络选股模型（PyTorch MLP + walk-forward + 主板/ST/立案调查 PIT 股票池 + 低换手因果风控）
python -m ashare_quant fetch-investigation --config configs/nn.yaml   # 抓取立案/处罚公告（可选，缓存已存在时自动读取）
python -m ashare_quant nn --config configs/nn.yaml --out reports       # 约 40 分钟（CPU，6 模型×13 fold），产出 reports/nn_report.md|html
```

命令行入口：`python -m ashare_quant fetch|factor|backtest|report|pipeline`，配置用 YAML（`configs/default.yaml`），所有参数（日期、权重、Top-N、调仓周期、成本、股票池过滤）均可在 YAML 中修改。

---

## 2. 因子体系

### 2.1 事件驱动因子
- **事件来源**（全部按**公开可得时点**入库，绝不用报告期代替公告日期）：
  - 业绩预告（`stock_yjyg_em`）：预增 / 略增 / 扭亏 / 续盈（正向）、预减 / 略减 / 首亏 / 续亏（负向），强度 = 类型基础分与业绩变动幅度结合；
  - 业绩快报（`stock_yjkb_em`）：净利润同比增减方向与幅度；
  - 回购（`stock_repurchase_em`）：按回购占总股本比例给强度；
  - 龙虎榜（`stock_lhb_detail_em`）：按净买额占成交比定方向与强度；
  - 限售解禁（`stock_restricted_release_detail_em`）：负向供给冲击，按解禁比例定强度；
  - 分红送转（`stock_fhps_em`）：按股息率与送转比例定强度（按预案公告日）；
  - 高管增减持（`stock_hold_management_detail_em`）：归一化代码已实现，全量拉取耗时较长，默认关闭（`data.include_management_change: true` 开启）。
- **打分**：事件表 → 方向(+1/-1) × 强度(0~1) × 时间衰减 `0.5^(距今天数/半衰期)`（默认半衰期 10 个交易日，可配）→ 每日个股事件冲击分 `event_score`。
- **分子分**：`event_earnings`（业绩类）、`event_capital`（回购/解禁）、`event_attention`（龙虎榜）、`event_dividend`，便于归因。
- 事件在公告日 **T 日收盘**即可用（`date <= T`），在 **T+1 开盘**成交；未公告事件绝不进入打分（`tests/test_events.py`、`tests/test_no_lookahead.py` 覆盖）。

### 2.2 股价波动分析因子
历史波动率（20/60 日）、下行波动率、波动率异常（20 日 / 250 日）、Parkinson 波动率、Garman-Klass 波动率、ATR14/Close、收益偏度与峰度、60 日最大回撤、20 日振幅、量价相关性（20 日）、20 日平均换手率、换手率异动、成交额放量倍数、60 日 Beta（相对全市场等权收益）。

### 2.3 涨速与板块/概念因子
- **涨速**：1/3/5/10/20 日涨速、涨速加速度（近 5 日收益 − 前 5 日收益）、5 日收盘位置（区间位置）、5 日日内强度均值 `(close/open-1)`、收盘位置均值 `(close-low)/(high-low)`、5 日 VWAP 偏离度。日频数据用日内 OHLC 近似；接口层已预留分钟线替换入口。
- **行业/板块**：行业 5/20 日动量（行业内成分股等权收益聚合）、相对行业强度（个股 20 日收益 − 行业 20 日收益）、行业资金流（行业内成交额 5 日均值 / 20 日均值 − 1）、行业换手率；
- **市场情绪/宽度**：涨跌家数、上涨占比、涨停家数占比、全市场成交额（仅用于情绪仪表盘与报告，不参与打分）；
- **同花顺板块指数**：行业 90 个板块与配置固定的 10 个概念板块（人工智能、芯片概念、新能源汽车等）的日线，用于报告里的板块动量/资金流快照（固定名单避免“按最新热度挑板块”的事后偏差）。

### 2.4 因子预处理
逐日横截面处理：`MAD 去极值(k=5)` → `z-score(±5 截断)` → `行业哑变量 + log(20 日平均成交额) 中性化`（OLS 残差）→ 再标准化。
市值代理用 **log(20 日平均成交额)**（纯历史行情可得），而不是用最新总股本倒推历史市值，避免前视偏差。
纯行业粒子（`ind_mom_*`、`ind_amount_growth`、`ind_turnover_20`）不做行业中性化，否则会被行业哑变量完全吸收。

### 2.5 多因子合成
默认线性加权：`composite = Σ w_i · z_i`，权重符号即因子方向（正 = 因子越大越好，负 = 越小越好），权重配置在 `configs/default.yaml` 的 `factors.weights`。某因子缺失时自动从分母扣除其权重；有效权重覆盖度 < 60% 的个股不参与打分。
每日输出综合得分最高的 Top-N 候选股清单（`reports/top_candidates.csv`）。

**因子方向（如实披露：属于样本内方向选择）**：当前方向为——短期涨速/涨速加速度/收盘位置/日内强度取**反转**方向（权重为负）、行业 20 日动量与相对行业强度同取反转方向、波动率类因子取**低波动**方向（权重为负）、最大回撤取“回撤越浅越好”（权重为正）、事件冲击分取正向。需要明确说明：这些方向是在本样本上观察到初版动量追涨方向年化约 −53% 后翻定的，**不是事先冻结的先验**，因此样本内绩效存在方向选择偏差，不能当作样本外表现。报告第 6 节给出前后半段 RankIC 稳健性检查（当前综合分与四个因子族前后半段方向均一致），但这不能替代真正的样本外验证。如需改为动量方向，只需在 YAML 中把 `speed_*` / `ind_mom_20` / `rel_strength_20` 的权重符号翻正即可。

---

## 3. 回测设置与口径

| 项目 | 默认设置 |
| --- | --- |
| 回测区间 | 2023-12-25 ~ 2026-12-25（以最新交易日往前推 3 个自然年，可在 YAML 修改） |
| 预热期（不计入净值） | 2022-12-01 ~ 2023-12-24；数据拉取起点 2022-09-01，比回测起点多留 >1 年用于 250 日滚动指标与标准化 |
| 股票池 | **point-in-time**：区间内曾上市交易的全部沪深 A 股（含样本期内退市股，按退市日自然退出；含 ST 股，ST 当日剔除）；剔除北交所、上市不足 60 日、20 日均成交额 < 2000 万、价格 < 1 元。ST 状态按 baostock 每日 `isST` 判断，涨跌停阈值同步按当日 ST 状态取 5%/10%/20% |
| 复权口径 | **前复权（qfq）**，信号计算与成交价统一使用前复权价 |
| 调仓 | 每 5 个交易日调仓，等权持有综合打分 Top 30 |
| 执行 | T 日收盘后计算信号，**T+1 开盘价成交** |
| 交易约束 | 涨停开盘不买、跌停开盘不卖（顺延到下一个调仓日）、停牌不可交易、100 股整数手 |
| 成本 | 佣金万 2.5 双边（最低 5 元）、印花税万 5 卖出、滑点千 1 单边 |
| 基准 | 沪深300（sh000300）、中证500（sh000905）、中证1000（sh000852）价格指数；**基准不含股息**，而策略前复权收益近似含分红再投资，故相对价格指数的超额被高估约 1.5~2.5%/年（沪深300 股息率约 2%），报告中已明确提示 |
| 绩效 | 年化收益、最大回撤、夏普、Calmar、超额年化、信息比率、日胜率、逐笔交易胜率、年度收益 |

报告中的表格均注明：回测区间起止日期、预热期、股票池、样本数量、复权口径、参数。示例输出见 `reports/`（`backtest_report.md/html`、`ic_report.md/html`、`equity_curve.csv`、`trades.csv`、`top_candidates.csv`、`run_summary.json`）。

---

## 4. 未来函数（Point-in-Time）约束

为方便独立审查线程逐条核对，这里列出实现层面的约束（报告第 8 节也有同样清单）：

1. **行情/技术指标**：所有 `rolling` 窗口右端为 T，仅用 T 日及之前的开高低收、成交额、换手率；筛选/计算中不使用 `bfill`；面板中 T 日值不依赖 T 日之后的任何数据。
2. **事件日期**：事件当日取**公告日期 / 上榜日 / 解禁日期 / 变动日期**，不使用报告期；T 日收盘信号只汇总 `date <= T` 的事件；公告日次日起计分并按半衰期衰减。
3. **信号与成交**：T 日收盘后算信号 → T+1 开盘成交；涨跌停或停牌则拒绝成交（涨停不买、跌停不卖、停牌不动）。
4. **股票池过滤**：停牌与否用当日是否有 bar 判断；上市天数用截至 T 日的 bar 累计计数；流动性用至 T 日的 20 日均成交额；价格用 T 日收盘价。
5. **预处理**：MAD 去极值、z-score、中性化都是**逐日横截面**操作，不跨日期；市值代理为 log(20 日均成交额)。
6. **自动测试**：`tests/test_no_lookahead.py` 会把数据截断到 T 日重算全部因子并逐值比对，同时把 T 日之后的价格随机扰动 ±2 倍，验证 T 日及以前的因子值完全不变。
7. **已修复的审查项（独立审查 HOME-3/HOME-4）**：
   - T+1 开盘调仓估值改用开盘价（不再使用 T+1 当日收盘价计算下单预算）；
   - 股票池改为 point-in-time（纳入区间内退市股与 ST 股，按退市日和每日 `isST` 状态动态剔除）；ST 阈值按当日状态取 5%；
   - 因子的方向选择属于**样本内选择**：初版动量方向在样本期年化 −53%，随后把涨速/行业动量改为反转方向、波动率改为低波动，这是在样本内做出的决定，不是事先冻结的先验；报告与 README 都如实披露，并给出前后半段 RankIC 稳健性检查（见报告第 6 节），但不能替代真正的样本外验证；
   - 基准为价格指数（不含股息），超额需下调约 1.5~2.5%/年理解。
8. **残余局限（需审查关注）**：
   - 股票 → 行业映射仍为**最新快照**口径（东财/同花顺历史成分接口在本机不可得，详见 `docs/data_sources.md`）；
   - 行业分类来自 baostock 证监会行业，而非概念成分股；“概念板块”只做市场级/报告级快照；
   - 涨速用日频 OHLC 近似（未接入分钟线；接口预留）；
   - 事件类数据以公告日期为准；同日多行事件（如多指标预告）会叠加计分，未按报告期做覆盖去重；
   - 涨跌停判定用前复权涨跌幅 + 0.5% buffer 近似，未使用交易所精确涨跌停价；
   - 默认配置现已拉取全市场每日 isST（`data.universe.st_all_codes: true`，5379 只，含曾 ST 后摘帽的股票）；早期版本仅覆盖候选集合，已补齐；
   - 神经网络版新增：立案调查/处罚公告来自巨潮资讯全文检索（标题关键词匹配），未命中措辞变体可能漏检；行政处罚默认不纳入黑名单（可配置）；
   - 创业板/科创板 ST 股涨跌停阈值按 20%/30%（与交易所规则一致），主板 ST 为 5%。

---

## 5. 数据层

### 5.1 数据源与申请方式
- **akshare**：免费、免 token，`pip install akshare` 即可。本项目用到：东财/新浪个股日线、新浪指数日线、同花顺行业/概念板块指数、东财业绩预告/快报/回购/龙虎榜/解禁/分红。
- **baostock**：免费、免 token，`pip install baostock`，用于证监会行业分类（一次调用拿到全市场）与行情兜底（含 `isST`、`tradestatus` 字段）。
- **pywencai（问财）**：可选，默认关闭（`ashare_quant/data/wencai.py`），需要 `pip install pywencai`，接口稳定性一般。
- **Tushare**：可选，需要 token（本项目未默认启用）；如自行接入，请用环境变量 `TUSHARE_TOKEN` 注入，**不要把任何真实账号/token 写入代码或配置**。

### 5.2 数据源可用性（本机探测，2026-12-29）
完整探测表见 [`docs/data_sources.md`](docs/data_sources.md)。要点：
- 可用且稳定：新浪个股日线（`stock_zh_a_daily`，批量拉取主用）、新浪指数日线、同花顺行业/概念板块指数、东财事件接口、baostock 行业分类。
- 东财 `push2his`（`stock_zh_a_hist`）首次很快，但高并发触发限流（`RemoteDisconnected`/SSL），因此实现为 `bar_source: auto`：东财 → 新浪 → 腾讯自动降级并重试（`max_retries: 3`，指数退避）。
- 不可用：东财 `push2` 实时列表/板块成分/ST 名单接口（`stock_zh_a_spot_em`、`stock_board_industry_cons_em`、`stock_zh_a_st_em`、`index_zh_a_hist` 等），同花顺板块成分页（401 需要 cookie）。

### 5.3 缓存与断网复现
- 所有线上数据都缓存到 `data/cache/`（parquet，按标的/类别分片）：`bars/qfq/{code}.parquet`、`index/*.parquet`、`meta/*.parquet`、`events/*.parquet`、`ths/*.parquet`、`prepared/bars_*.parquet`。
- 再次运行时优先读缓存，断网也可复现已拉取区间的回测；`fetch --refresh` 强制刷新。
- 想**替换成自己的数据**：把符合字段要求的 parquet 放到 `data/cache/bars/qfq/{code}.parquet`（列：`date, code, open, high, low, close, volume, amount, amplitude, pct_chg, turnover`），或用 `data.source: synthetic` 走合成数据。

---

## 6. 目录结构

```
ashare_quant/
  cli.py                  # 命令行入口 fetch|factor|backtest|report|pipeline
  config.py               # 默认配置与 YAML 合并
  utils.py                # 重试、代码规范化
  synth.py                # 离线合成数据生成器
  data/
    cache.py              # akshare 适配器（行情源自动降级、指数、行业、THS 板块）、缓存读写
    events.py             # 事件抓取与归一化（PIT 口径）
    pipeline.py           # Dataset 装配
    wencai.py             # 可选问财适配器（默认关闭）
  factors/
    panels.py             # 长表 → date × code 面板
    volatility.py         # 波动率类因子
    speed.py              # 涨速类因子
    sector.py             # 行业/板块动量、相对强度、资金流、市场宽度
    event_factor.py       # 事件冲击分（方向×强度×衰减）
    preprocess.py         # MAD 去极值 / z-score / 行业+市值中性化
    registry.py           # 因子注册、预处理、综合打分、股票池
  ml/
    dataset.py            # NN 特征面板与未来 h 日 rank 标签（含标签可得日）
    walkforward.py        # 严格 walk-forward MLP 训练/预测 + 岭回归对照
  data/
    universe.py           # 主板板块规则
    investigation.py      # 立案/处罚公告抓取与 PIT 黑名单
  model/
    ic.py                 # IC/RankIC/ICIR、五分位分层
    composite.py          # Top-N 候选股
    backtest.py           # T+1 回测引擎
    portfolio.py          # 低换手组合引擎（buffer / 趋势过滤 / 波动率目标）
    report.py             # Markdown / HTML 报告
    nn_report.py          # 神经网络报告
configs/default.yaml
configs/nn.yaml           # 神经网络选股配置（主板、ST/立案调查、风控）
docs/data_sources.md      # 数据源可用性探测表
reports/                  # 端到端运行产出的示例报告、净值、交易、候选股清单
tests/                    # 单元测试（含未来函数检查与离线端到端 smoke test）
```

---

## 7. 示例报告与交付物

**最近一次线上运行结果（2023-12-25 ~ 2026-12-25，728 个交易日，预热期 2022-12-01 ~ 2023-12-22；point-in-time 股票池共 5379 只（含区间内 154 只退市股与 ST 股），532 万条前复权日线，13.1 万条事件；前复权 qfq；Top30、5 日调仓）**：
年化收益 **−6.63%**、累计 −17.96%、年化波动 28.85%、夏普 −0.094、最大回撤 −43.54%；相对沪深300 超额年化 −12.10%（IR −0.468），相对中证500 超额年化 −12.80%（IR −0.652），相对中证1000 超额年化 −7.80%（IR −0.479）（基准为不含股息的价格指数，超额被高估约 1.5~2.5%/年）。
综合打分 5 日 RankIC 均值 0.0613、ICIR 0.553（t=14.9），五分位 Q5−Q1 多空年化 23.2%；因子族前后半段 RankIC 方向均一致（综合 0.0689 / 0.0537）。**因子有正 IC，但 Top30 集中持股 + 每 5 日调仓（年化换手约 85 倍）下的组合收益为负**，交易成本与集中度噪声是主要拖累。
**审查修复前后对比（同区间、同参数）**：

| 版本 | 年化收益 | 最大回撤 | 夏普 | 超额 vs 沪深300 | 超额 vs 中证500 | 超额 vs 中证1000 | 综合 RankIC / ICIR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 初版（PR 第一个提交，ST 快照剔除 + T+1 收盘估值） | 5.09% | −38.26% | 0.314 | −0.38% | −1.08% | +3.93% | 0.0576 / 0.555 |
| 修复下单估值/事件衰减/回撤窗口等（未修 PIT 股票池） | −3.49% | −40.89% | 0.021 | −8.96% | −9.66% | −4.65% | 0.0610 / 0.549 |
| **最终：PIT 股票池 + 每日 ST + 全部修复** | **−6.63%** | **−43.54%** | **−0.094** | **−12.10%** | **−12.80%** | **−7.80%** | **0.0613 / 0.553** |

说明：初版的 5.09% 包含 T+1 开盘用当日收盘价决定下单预算的轻微前视（约 +0.10%/年）和 ST 快照/退市股缺失带来的幸存者偏差（约 +3~5%/年），修复后结论改变为跑输基准；这一对比已如实记录在报告中。

- `reports/backtest_report.md` / `reports/backtest_report.html`：近 3 年回测报告（含参数口径、绩效、年度收益、因子 IC、五分位分层、最新 Top-N 候选股、板块动量与市场宽度快照、未来函数约束、数据源可用性）
- `reports/ic_report.md` / `reports/ic_report.html`、`reports/ic_table.csv`、`reports/quintile_returns.csv`
- `reports/equity_curve.csv`、`reports/trades.csv`、`reports/holdings.csv`、`reports/top_candidates.csv`、`reports/run_summary.json`
- `reports/board_industry_snapshot.csv`、`reports/board_concept_snapshot.csv`
- `docs/data_sources.md`：数据源可用性探测
- `reports/synthetic_smoke/`：离线合成数据端到端 smoke test 产出

---

## 7.5 神经网络选股模型（`configs/nn.yaml`）

在原有因子面板上新增神经网络打分与低换手风控组合，严格按 walk-forward 样本外验证：

- **数据与历史**：2017-06 ~ 2026-12（长历史），训练起始日 2018-07；回测仍为 2023-12-25 ~ 2026-12-25（728 交易日，预热/训练期不进净值）。
- **模型**：PyTorch MLP（`[128, 64]`，LayerNorm + ReLU + Dropout 0.15，MSE，AdamW，验证集 RankIC 早停）；
  输入 107 维：36 个已有因子（逐日横截面 MAD/z-score/中性化）+ 36 个同源横截面 rank 特征 + 11 个市场状态特征（沪深300 趋势/波动、市场宽度、离散度、成交额增长）+ 行业哑变量；
  标签为未来 5/10/20 日（T+1 开盘买入 → T+1+h 开盘卖出）收益的横截面 rank；**多尺度 × 2 个随机种子（42/7）共 6 个模型**逐日横截面分位等权集成。
- **walk-forward**：每季度重训（扩展窗口，13 个 fold）；任一训练日标签的可得日必须早于测试期起点，拟合段与验证段之间留 h+1 日 embargo；
  标准化参数只用训练段拟合；测试期只前向预测。对应实现：`ashare_quant/ml/dataset.py`、`ashare_quant/ml/walkforward.py`。
- **股票池（逐日 PIT）**：沪深主板（`60xxxx/000xxx/001xxx`，含 2021 年并入深主板的 `002/003`，配置 `main_board_include_002`），
  排除创业板 300/301、科创板 688/689、北交所；逐日剔除 ST/*ST（交易所“风险警示”实施/撤销公告按公告日 PIT 重建，叠加 580 只 baostock 真实 isST 缓存；
  与 580 只真实 isST 样本在正常交易日上校验：公告重建 precision 93.1% / recall 95.1% / accuracy 98.1%，叠加后 100%，详见 `docs/data_sources.md`）；
  逐日剔除立案调查/被证监会调查股票（巨潮资讯标题检索“立案/调查通知书/涉嫌违法违规/行政处罚/事先告知书”，默认只剔除上市公司本体，公告日当日起 24 个月冷却期，只使用公告日 ≤ T 的公告）。
- **组合与因果风控**：Top60 等权、15 日调仓、持仓缓冲（仍在 Top90 内保留）、单行业权重上限 25%、沪深300 MA120 趋势过滤（跌破时仓位系数 0.5）、
  20% 目标波动率缩放（只用 ≤T 的历史净值）；T 日收盘信号 T+1 开盘成交，涨停不买/跌停不卖/停牌不动，佣金+印花税+滑点，前复权。
  实现在 `ashare_quant/model/portfolio.py`。

**样本外结果（2023-12-25 ~ 2026-12-25，728 交易日，未在测试集上调参）**：

| 模型 | 5日 RankIC | ICIR | 年化收益 | 最大回撤 | 夏普 | 年换手 | 超额 vs 沪深300 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **nn_ensemble（主模型）** | 0.0841 | 0.572 | **9.16%** | **−22.03%** | 0.601 | 19.6 | +3.70% |
| nn_h5（仅 5 日标签对照） | 0.0788 | 0.569 | 6.33% | −24.38% | 0.454 | 20.9 | +0.86% |
| ridge_ensemble（同特征线性） | 0.0831 | 0.586 | 3.45% | −16.45% | 0.311 | 16.0 | −2.01% |
| linear_composite（原线性合成） | 0.0579 | 0.526 | −0.42% | −26.53% | 0.067 | 20.3 | −5.88% |

- **目标达成情况**：年化 9.16% **达标（>8%）**，最大回撤 −22.03% **达标（<25%）**。
  分年：2024 +23.70%、2025 +14.36%、2026 −10.61%（2023 含 4 个交易日 +1.84%）；平均仓位 0.78，年换手 19.6 倍。
- **成本敏感性**（同一份样本外打分）：0x 年化 11.90% / 0.5x 10.69% / 1x 9.16% / 1.5x 7.71% / 2x 6.15%（回撤 −21.2% ~ −22.9%）。
- **报告与产物**：`reports/nn_report.md` / `nn_report.html`（口径、fold 切分、消融、风控、指标、成本敏感性、残余风险）、
  `nn_summary.json`、`nn_equity.csv`、`nn_trades.csv`、`nn_holdings.csv`、`nn_folds.csv`、`nn_ic_table.csv`、`nn_ablation.csv`、`nn_cost_sensitivity.csv`、`nn_exposures.csv`、`nn_top_candidates.csv`。
- **数据缓存**：`data/cache/st_events/events.parquet`（ST 实施/撤销公告）、`data/cache/st/`（580 只有效 baostock isST 叠加样本）、
  `data/cache/investigation/events.parquet`（立案/处罚公告，含 scope 本体/关联方）、`data/cache/nn/`（最新 walk-forward 预测）。

---

## 8. 测试

```bash
python -m pytest -q
```
- `tests/test_preprocess.py`：MAD 缩尾、标准化、行业+市值中性化
- `tests/test_events.py`：事件归一化与公告日 PIT 约束
- `tests/test_ic_backtest.py`：IC/分层计算、涨跌停阈值、T+1 执行、交易成本影响
- `tests/test_no_lookahead.py`：截断数据重算因子逐值比对、未来价格扰动不影响历史因子、事件因子只用已公告事件
- `tests/test_e2e_synthetic.py`：离线合成数据端到端流水线（不联网）
- `tests/test_nn_pit.py`：主板股票池规则、ST/立案调查 PIT 剔除（公告日前不剔除、冷却期、行政处罚开关）、
  未来价格扰动不影响历史标签、walk-forward fold embargo、修改测试期未来标签不改变测试期预测、
  组合 T+1 执行、因果暴露、buffer 降换手
