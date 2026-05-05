#!/usr/bin/env python3
"""
中国A股社交媒体情绪分析
数据源: 东方财富(AkShare情绪指标 + 股吧帖子爬取)
"""

import re
from datetime import datetime
from typing import Dict, List, Optional

import requests

from tradingagents.utils.logging_init import get_logger

logger = get_logger("agents")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ticker_to_akshare_symbol(ticker: str) -> str:
    """Convert 6-digit A-share code to AkShare symbol format.

    6xxxxx -> SH600519,  0xxxxx/3xxxxx -> SZ000001,  8xxxxx/4xxxxx -> BJ430047
    """
    ticker = str(ticker).strip().zfill(6)
    if ticker.startswith('6'):
        return f"SH{ticker}"
    if ticker.startswith(('0', '3')):
        return f"SZ{ticker}"
    if ticker.startswith(('8', '4')):
        return f"BJ{ticker}"
    return ticker


def _try_get_stock_name(ticker: str) -> Optional[str]:
    """Best-effort stock name lookup."""
    try:
        from tradingagents.dataflows.data_source_manager import get_data_source_manager
        manager = get_data_source_manager()
        info = manager._get_akshare_stock_info(ticker)
        return info.get('name') if info else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# AkShare sentiment (East Money structured metrics)
# ---------------------------------------------------------------------------

def _fetch_akshare_sentiment(ticker: str, curr_date: str) -> Optional[dict]:
    """Fetch structured sentiment metrics from AkShare East Money APIs."""
    try:
        import akshare as ak
    except ImportError:
        logger.warning("[AkShare情绪] akshare 未安装，跳过")
        return None

    symbol = _ticker_to_akshare_symbol(ticker)
    result: dict = {'ticker': ticker, 'symbol': symbol, 'sources': []}

    # 1. Stock comment overview (market-wide, filter for our ticker)
    #    Returns: 综合得分, 机构参与度, 关注指数, 主力成本, etc.
    try:
        df = ak.stock_comment_em()
        if df is not None and not df.empty:
            code_col = [c for c in df.columns if '代码' in c]
            if code_col:
                matched = df[df[code_col[0]].astype(str).str.contains(ticker)]
                if not matched.empty:
                    result['comment'] = matched
                    result['sources'].append('comment')
                    logger.info(f"[AkShare情绪] 股吧点评: OK")
    except Exception as e:
        logger.debug(f"[AkShare情绪] 股吧点评: {e}")

    # 2. Hot rank (market-wide ranking)
    #    Returns: 当前排名, 最新价, 涨跌幅, etc.
    try:
        df = ak.stock_hot_rank_em()
        if df is not None and not df.empty:
            code_col = [c for c in df.columns if '代码' in c]
            if code_col:
                matched = df[df[code_col[0]].astype(str).str.contains(ticker)]
                if not matched.empty:
                    result['hot_rank'] = matched
                    result['sources'].append('hot_rank')
                    logger.info(f"[AkShare情绪] 热门排名: OK")
    except Exception as e:
        logger.debug(f"[AkShare情绪] 热门排名: {e}")

    # 3. Hot rank detail (per-stock historical rank + fan composition)
    #    Returns: 时间, 排名, 新晋粉丝, 铁杆粉丝
    try:
        df = ak.stock_hot_rank_detail_em(symbol=symbol)
        if df is not None and not df.empty:
            result['hot_rank_detail'] = df.tail(5)
            result['sources'].append('hot_rank_detail')
            logger.info(f"[AkShare情绪] 热门排名详情: OK ({len(df)} rows)")
    except Exception as e:
        logger.debug(f"[AkShare情绪] 热门排名详情: {e}")

    # 4. Individual stock fund flow (个股资金流向)
    #    Returns: 主力净流入, 超大单净流入, 大单/中单/小单 etc.
    try:
        market = 'sh' if ticker.startswith('6') else ('sz' if ticker.startswith(('0', '3')) else 'bj')
        df = ak.stock_individual_fund_flow(stock=ticker, market=market)
        if df is not None and not df.empty:
            result['fund_flow'] = df.tail(5)
            result['sources'].append('fund_flow')
            logger.info(f"[AkShare情绪] 个股资金流: OK ({len(df)} rows)")
    except Exception as e:
        logger.debug(f"[AkShare情绪] 个股资金流: {e}")

    # 5. Northbound holding (北向持股)
    #    Returns: 今日持股数量/市值/占比, 增持估计 etc.
    try:
        df = ak.stock_hsgt_hold_stock_em(market='北向', indicator='今日排行')
        if df is not None and not df.empty:
            code_col = [c for c in df.columns if '代码' in c]
            if code_col:
                matched = df[df[code_col[0]].astype(str).str.contains(ticker)]
                if not matched.empty:
                    result['northbound'] = matched
                    result['sources'].append('northbound')
                    logger.info(f"[AkShare情绪] 北向持股: OK")
    except Exception as e:
        logger.debug(f"[AkShare情绪] 北向持股: {e}")

    # 6. Fund flow ranking (个股资金流排名 - 今日快照)
    #    Returns: 流入资金, 流出资金, 净额, 成交额
    try:
        df = ak.stock_fund_flow_individual()
        if df is not None and not df.empty:
            code_col = [c for c in df.columns if '股票代码' in c or '代码' in c]
            if code_col:
                matched = df[df[code_col[0]].astype(str).str.contains(ticker)]
                if not matched.empty:
                    result['fund_flow_rank'] = matched
                    result['sources'].append('fund_flow_rank')
                    logger.info(f"[AkShare情绪] 资金流排名: OK")
    except Exception as e:
        logger.debug(f"[AkShare情绪] 资金流排名: {e}")

    return result if result['sources'] else None


# ---------------------------------------------------------------------------
# East Money Guba (stock forum posts via HTML scraping)
# ---------------------------------------------------------------------------

_GUBA_POST_RE = re.compile(
    r'data-postid="(\d+)"[^>]*href="[^"]*">'
    r'([^<]+)</a>'
)
_GUBA_READS_RE = re.compile(r'class="read">([\d,]+)<')
_GUBA_REPLIES_RE = re.compile(r'class="reply">([\d,]+)<')
_GUBA_DATE_RE = re.compile(r'class="update">([\d-]+\s[\d:]+)<')


def _fetch_guba_posts(ticker: str, page: int = 1, max_posts: int = 15) -> Optional[List[dict]]:
    """Fetch recent posts from East Money Guba (stock forum) via HTML scraping."""
    try:
        url = f'https://guba.eastmoney.com/list,{ticker},1,f_{page}.html'
        headers = {
            'User-Agent': ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                           'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'),
        }
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code != 200 or len(resp.text) < 100:
            return None

        posts_raw = _GUBA_POST_RE.findall(resp.text)
        reads_raw = _GUBA_READS_RE.findall(resp.text)
        replies_raw = _GUBA_REPLIES_RE.findall(resp.text)
        dates_raw = _GUBA_DATE_RE.findall(resp.text)

        posts: List[dict] = []
        for i, (post_id, title) in enumerate(posts_raw[:max_posts]):
            posts.append({
                'post_id': post_id,
                'title': title.strip(),
                'reads': reads_raw[i] if i < len(reads_raw) else '0',
                'replies': replies_raw[i] if i < len(replies_raw) else '0',
                'date': dates_raw[i] if i < len(dates_raw) else '',
            })

        if posts:
            logger.info(f"[股吧] 帖子: {len(posts)} posts")
            return posts

    except Exception as e:
        logger.debug(f"[股吧] 帖子获取失败: {e}")

    return None


# ---------------------------------------------------------------------------
# Report formatter
# ---------------------------------------------------------------------------

def _format_sentiment_report(
    akshare_data: Optional[dict],
    guba_posts: Optional[List[dict]],
    ticker: str,
    curr_date: str,
) -> str:
    """Build a unified markdown sentiment report for the LLM agent."""
    sections: List[str] = []

    # --- AkShare structured metrics ---
    if akshare_data:
        lines = ["## 东方财富投资者情绪\n"]

        # Stock comment overview
        comment = akshare_data.get('comment')
        if comment is not None:
            try:
                row = comment.iloc[0]
                lines.append("**个股综合评价**:")
                for col in comment.columns:
                    lines.append(f"- {col}: {row[col]}")
            except Exception:
                lines.append("- (数据解析失败)")
            lines.append("")

        # Hot rank
        hot_rank = akshare_data.get('hot_rank')
        if hot_rank is not None:
            try:
                row = hot_rank.iloc[0]
                lines.append("**热度排名**:")
                for col in hot_rank.columns:
                    lines.append(f"- {col}: {row[col]}")
            except Exception:
                lines.append("- (排名解析失败)")
            lines.append("")

        # Hot rank detail (recent 5 days)
        hot_rank_detail = akshare_data.get('hot_rank_detail')
        if hot_rank_detail is not None:
            try:
                lines.append("**热度变化趋势** (近5日):")
                for _, row in hot_rank_detail.iterrows():
                    parts = [f"{col}:{row[col]}" for col in hot_rank_detail.columns]
                    lines.append(f"- {' | '.join(parts)}")
            except Exception:
                lines.append("- (趋势解析失败)")
            lines.append("")

        # Fund flow (个股资金流 - 近5日)
        fund_flow = akshare_data.get('fund_flow')
        if fund_flow is not None:
            try:
                lines.append("**主力资金动向** (近5日):")
                for _, row in fund_flow.iterrows():
                    date = row.get('日期', '')
                    main_net = row.get('主力净流入-净额', 0)
                    main_pct = row.get('主力净流入-净占比', 0)
                    big_net = row.get('超大单净流入-净额', 0)
                    big_pct = row.get('超大单净流入-净占比', 0)
                    lines.append(
                        f"- {date}: 主力净流入 {main_net/1e8:.2f}亿({main_pct:+.2f}%) | "
                        f"超大单 {big_net/1e8:.2f}亿({big_pct:+.2f}%)"
                    )
            except Exception:
                lines.append("- (资金流解析失败)")
            lines.append("")

        # Fund flow rank (今日资金流排名)
        fund_flow_rank = akshare_data.get('fund_flow_rank')
        if fund_flow_rank is not None:
            try:
                row = fund_flow_rank.iloc[0]
                lines.append("**今日资金流排名**:")
                for col in fund_flow_rank.columns:
                    lines.append(f"- {col}: {row[col]}")
            except Exception:
                lines.append("- (排名解析失败)")
            lines.append("")

        # Northbound holding (北向持股)
        northbound = akshare_data.get('northbound')
        if northbound is not None:
            try:
                row = northbound.iloc[0]
                lines.append("**北向资金持仓**:")
                for col in northbound.columns:
                    lines.append(f"- {col}: {row[col]}")
            except Exception:
                lines.append("- (北向持股解析失败)")
            lines.append("")

        sections.append('\n'.join(lines))

    # --- Guba posts ---
    if guba_posts:
        lines = [f"## 东方财富股吧讨论 (共{len(guba_posts)}条)\n"]
        for p in guba_posts[:15]:
            date_str = f" ({p['date']})" if p['date'] else ''
            lines.append(
                f"- **{p['title']}**{date_str}  "
                f"阅读{p['reads']} 评论{p['replies']}"
            )
        lines.append("")

        # Simple sentiment keyword analysis from post titles
        positive_words = [
            '利好', '上涨', '增长', '盈利', '突破', '创新高', '买入', '推荐',
            '看好', '乐观', '强势', '大涨', '飙升', '暴涨', '涨停', '涨幅',
            '超预期', '获批', '中标', '签约', '合作', '并购', '分红', '回购',
        ]
        negative_words = [
            '利空', '下跌', '亏损', '风险', '暴跌', '卖出', '警告', '下调',
            '看空', '悲观', '弱势', '大跌', '跳水', '跌停', '跌幅',
            '低于预期', '被查', '违规', '处罚', '诉讼', '退市', '停牌',
            '下滑', '下降', '减少', '缩水', '最冷',
        ]
        pos_count = sum(
            1 for p in guba_posts
            for w in positive_words if w in p['title']
        )
        neg_count = sum(
            1 for p in guba_posts
            for w in negative_words if w in p['title']
        )
        total_replies = sum(int(p['replies'].replace(',', '')) for p in guba_posts)
        total_reads = sum(int(p['reads'].replace(',', '')) for p in guba_posts)

        lines.append("**股吧情绪关键词分析**:")
        lines.append(f"- 正面关键词命中: {pos_count}次 | 负面关键词命中: {neg_count}次")
        if pos_count + neg_count > 0:
            ratio = pos_count / (pos_count + neg_count)
            lines.append(f"- 看涨比例: {ratio:.0%} | 看跌比例: {1-ratio:.0%}")
            if ratio > 0.7:
                lines.append("- ⚠️ 看涨比例>70%，可能短期过热")
            elif ratio < 0.3:
                lines.append("- ⚠️ 看涨比例<30%，可能过度悲观")
        lines.append(f"- 总阅读量: {total_reads:,} | 总评论量: {total_replies:,}")
        lines.append("")

        sections.append('\n'.join(lines))

    # --- Combine ---
    ak_sources = akshare_data['sources'] if akshare_data else []
    source_parts = []
    if ak_sources:
        source_parts.append(f"东方财富指标({'/'.join(ak_sources)})")
    if guba_posts:
        source_parts.append(f"股吧帖子({len(guba_posts)}条)")

    header = (
        f"# {ticker} 社交媒体情绪分析\n\n"
        f"**分析日期**: {curr_date}\n"
        f"**数据源**: {', '.join(source_parts)}\n"
    )

    monitoring_tips = (
        "\n## 关键监测指标\n\n"
        "基于以上数据，建议重点关注以下信号：\n\n"
        "### 东方财富股吧情绪\n"
        "- 看涨比例>70%可能短期过热，<30%可能过度悲观\n"
        "- 若连续3天讨论量激增50%以上，可能预示情绪拐点\n"
        "- 关注热门帖评论中的情绪变化趋势\n\n"
        "### 资金面监测\n"
        "- **主力资金**: 连续3日净流出超5%需警惕；连续净流入可能预示上涨\n"
        "- **超大单动向**: 机构资金风向标，净流入占比>5%为积极信号\n"
        "- **北向资金**: 北向持股比例持续上升代表外资看好，下降需关注\n\n"
    )

    footer = (
        f"\n---\n*数据获取时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"
    )

    return header + '\n'.join(sections) + monitoring_tips + footer


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def get_chinese_social_sentiment(ticker: str, curr_date: str) -> str:
    """
    获取中国A股社交媒体情绪分析报告。
    数据源: 东方财富(AkShare指标 + 股吧帖子)
    降级策略: AkShare指标 -> 股吧帖子 -> 基础提示
    """
    logger.info(f"[中文情绪分析] 开始: {ticker}")

    akshare_data = _fetch_akshare_sentiment(ticker, curr_date)
    guba_posts = _fetch_guba_posts(ticker)

    if akshare_data or guba_posts:
        return _format_sentiment_report(akshare_data, guba_posts, ticker, curr_date)

    return (
        f"## {ticker} 中文市场情绪分析\n\n"
        f"**分析日期**: {curr_date}\n\n"
        f"### 数据获取状态\n"
        f"- 东方财富情绪数据: 暂不可用\n"
        f"- 股吧帖子: 暂不可用\n\n"
        f"### 建议\n"
        f"1. 关注东方财富股吧和同花顺的实时讨论\n"
        f"2. 参考券商研报和机构评级\n"
        f"3. 结合基本面和技术面进行综合判断\n\n"
        f"*注: 社交媒体情绪数据源暂时不可用，建议稍后重试*\n"
    )
