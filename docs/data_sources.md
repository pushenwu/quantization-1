数据源可用性探测（2026-12-29，本机 Windows 笔记本，Python 3.10，akshare 1.18.88 / baostock 0.9.4）

| 接口/数据源 | 用途 | 探测结果 | 本项目的处理 |
| --- | --- | --- | --- |
| `akshare.tool_trade_date_hist_sina` | 交易日历 | 可用（1.3s） | 主源，带缓存 |
| `akshare.stock_info_a_code_name` | 全 A 股票列表（5585 只） | 可用（12s） | 主源，带缓存 |
| `akshare.stock_zh_a_hist`（东财 push2his） | 个股前复权日线（开高低收/成交额/换手率/涨跌幅） | 首次 0.2s/只；并发批量拉取触发东财限流后出现 `RemoteDisconnected` / SSL 错误 | 主源；失败后自动降级到新浪，再降级到腾讯 |
| `akshare.stock_zh_a_daily`（新浪） | 个股前复权日线（含流通股本/换手率） | 可用且稳定，约 0.5–1.0s/只（8 线程并发约 5–7 只/秒） | 实际批量拉取主用（`bar_source: auto` 自动降级）；换手率口径已统一为百分数 |
| `akshare.stock_zh_a_hist_tx`（腾讯） | 个股日线 | 可用（约 4.8s/只） | 第三顺位兜底 |
| `akshare.stock_zh_index_daily`（新浪） | 沪深300 / 中证500 / 中证1000 指数日线 | 可用（1.3s） | 主源 |
| `akshare.stock_board_industry_name_ths` / `stock_board_industry_index_ths` | 同花顺行业板块名单与指数日线（90 个） | 可用（单板块约 1–5s） | 板块动量/资金流报告快照（并发拉取） |
| `akshare.stock_board_concept_name_ths` / `stock_board_concept_index_ths` | 同花顺概念板块名单与指数日线 | 可用（名单 375 个，单板块约 1.5s） | 配置中固定 10 个概念板块做动量快照，避免按热度事后选样 |
| `akshare.stock_yjyg_em` | 业绩预告 | 可用（约 5s/报告期） | 事件因子，按公告日期入库 |
| `akshare.stock_yjkb_em` | 业绩快报 | 可用（约 1s/报告期） | 事件因子，按公告日期入库 |
| `akshare.stock_fhps_em` | 分红送转 | 可用（约 5s/报告期） | 事件因子，按预案公告日入库 |
| `akshare.stock_repurchase_em` | 回购 | 可用（约 17s） | 事件因子，按最新公告日期入库 |
| `akshare.stock_lhb_detail_em` | 龙虎榜 | 可用（约 2.4s/季度） | 事件因子，按上榜日入库 |
| `akshare.stock_restricted_release_detail_em` | 限售解禁 | 可用（按年拉取） | 事件因子（负向），按解禁日期入库 |
| `akshare.stock_hold_management_detail_em` | 高管增减持 | 全量拉取耗时过长，默认关闭（`data.include_management_change`） | 可选，归一化代码已保留 |
| `baostock.query_stock_basic` | 全市场证券基础信息（含 1228 只已退市证券的 `outDate`） | 可用（约 17–30s） | PIT 股票池母版（含区间内退市股） |
| `baostock.query_history_k_data_plus`（仅 `date,isST,tradestatus`） | 每日 ST 状态 | 可用（约 0.1s/只，按代码缓存断点续传） | PIT ST 判断与涨跌停阈值 |
| `baostock.query_stock_industry` | 股票 → 证监会行业分类（5567 只，一次调用） | 可用（约 24s） | 行业映射主源（当前快照口径） |
| `baostock.query_history_k_data_plus` | 日线 + `isST`/`tradestatus` 字段 | 可用，但约 0.9s/只（全市场约 80 分钟），不作批量主源 | 行情兜底 / 可选的 ST 日度数据源 |
| `akshare.stock_zh_a_spot_em`、`stock_board_industry_name_em`、`stock_board_industry_cons_em`、`stock_board_concept_name_em`、`stock_zh_a_st_em`、`index_zh_a_hist` | 东财 push2 实时列表 / 板块成分 / ST 名单 / 指数 | 探测时均失败（SSL/Proxy 错误、连接被重置；东财 push2 域名限流） | 不用作主源；行业成分改用 baostock 分类，指数改用新浪，ST 用股票名称快照 |
| 同花顺板块成分页 `q.10jqka.com.cn/thshy/detail/...` | 股票 → 同花顺行业成分 | 直连返回 401（需要 hexin-v cookie），ajax 接口同样 401 | 不采用；改为自算行业动量（baostock 分类 + 行情聚合） |
| `pywencai`（问财） | 自然语言选股/事件查询 | 需额外依赖，接口稳定性一般 | 可选适配器 `ashare_quant/data/wencai.py`，默认关闭（`data.wencai_enabled: false`） |

说明：
- akshare 与 baostock 均为免费、免 token 数据源；本项目代码内不含任何账号或 token。
- 所有拉取到的数据都落盘到 `data/cache/`（parquet，按标的/类别分片），断网可复现。
- 若需 Tushare，可在 `ashare_quant/data/` 下新增适配器并通过环境变量 `TUSHARE_TOKEN` 注入，当前未默认启用。

## 神经网络版新增数据源（2026-12-31）

| 接口/数据源 | 用途 | 探测结果 | 本项目的处理 |
| --- | --- | --- | --- |
| 巨潮资讯全文检索 `http://www.cninfo.com.cn/new/fulltextSearch/full` | 立案调查 / 行政处罚公告 | 可用（关键词“立案”“行政处罚”“事先告知书”，每页 30 条，约 1s/页） | `python -m ashare_quant fetch-investigation` 拉取 2019-09 ~ 2026-12，按公告发布日（北京时间）作为事件日，筛选标题命中“立案/被调查/调查通知书/涉嫌违法违规”的记录；缓存 `data/cache/investigation/events.parquet` |
| `baostock.query_history_k_data_plus`（`isST`） | 每日 ST 状态（全市场） | 可用（约 0.2s/只） | 神经网络版默认 `st_all_codes: true`，覆盖全部 5379 只面板股票（含历史上曾 ST 后摘帽的股票），缓存 `data/cache/st/{code}.parquet` |

说明：
- 立案调查黑名单是 **PIT** 的：只从公告发布日当天起生效，冷却期默认 24 个月（`data.universe.investigation_cooldown_months`）。
- 公告标题措辞变体可能造成漏检（残余风险）；`exclude_penalty: true` 可把行政处罚/事先告知书也纳入冷却期。

## ST 状态数据源与口径（迭代二，2026-12-31）

- **baostock 每日 isST**：原本是首选来源。本次补拉全市场长历史时，baostock 因并发登录过多返回错误码 10001011（黑名单用户）无法登录。
- **替代口径（PIT 公告重建）**：使用巨潮资讯全文检索关键词「风险警示」，筛选实施/撤销风险警示的公告标题（剔除“申请/可能/进展/预计/问询/回复”等非生效公告），按公告披露日重建每日 ST 状态：
  - 实施（含“实施/实行/被实施”+“退市风险警示/其他风险警示”）：公告日起视为 ST（保守）；
  - 撤销：公告日后第 3 个交易日起解除（保守延迟），若“撤销一种并继续实施另一种”则仍为 ST。
- **与 baostock 真实 isST 的重叠校验**（HOME-2 留下的 580 只 ST/退市股票样本，2022-09~2026-12，仅在正常交易日比较）：
  - 公告重建：precision 86.7%、recall 95.2%、accuracy 96.2%（ST 股票日占比 19.26% vs baostock 18.86%）；
  - 对 580 只样本叠加真实 baostock isST 缓存后（`announcements_PIT+baostock_overlay`）：precision/recall/accuracy 均为 100%。
- 当前 `configs/nn.yaml` 使用 `st_source: announcements`（带 580 只 baostock 叠加）；`pipeline` 的 `meta.st_mode` 如实记录实际使用的口径与覆盖统计。
- **修复缓存陷阱**：`fetch_st_history` 不再把失败/空查询写成空 parquet + 覆盖 meta；`daily_bar` 增加了 sidecar 覆盖区间，支持上市晚于数据起点的股票且避免每次运行重复拉取。

## 立案调查/处罚公告口径（迭代二）

- 检索关键词：`立案`、`调查通知书`、`涉嫌违法违规`、`行政处罚`、`事先告知书`（巨潮资讯标题检索）。
- 范围区分：`classify_scope` 区分「上市公司本体」（默认纳入黑名单）与「控股股东/实控人/董监高/子公司等关联方」（默认不纳入，`investigation_include_related: true` 可开启）。
- 读取区间：`build_dataset` 从数据起点往前多看整个冷却期（至少回测起点前 24 个月），避免丢失数据起点前公告但冷却期仍覆盖回测早期的记录。
- 缓存覆盖检查基于 `events.meta.json` 的 coverage 区间，而非“表非空即复用”；`fetch_investigation` 默认开启，干净环境会自动补齐。
