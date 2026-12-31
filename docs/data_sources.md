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
