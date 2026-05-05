#!/usr/bin/env python3
"""
最近财报获取与摘要生成模块
从同花顺获取最新一期财报数据，生成 LLM 可读的文字摘要

使用 akshare 1.18.60 实际可用接口:
- stock_financial_abstract_ths — 主要财务指标
- stock_financial_benefit_ths — 利润表
- stock_financial_debt_ths — 资产负债表
"""

from datetime import datetime
from typing import Optional

import pandas as pd

from tradingagents.utils.logging_init import get_logger

logger = get_logger("agents")


class FinancialReportFetcher:
    """获取最近一期财报并生成摘要"""

    _REPORT_PRIORITY = {
        '12-31': 4,  # 年报
        '09-30': 3,  # 三季报
        '06-30': 2,  # 中报
        '03-31': 1,  # 一季报
    }

    def get_latest_financial_report(self, symbol: str) -> str:
        """
        获取最近一期财报并生成 Markdown 摘要

        Args:
            symbol: 6位A股代码

        Returns:
            格式化的财报摘要文本，失败返回空字符串
        """
        symbol = str(symbol).strip().zfill(6)
        logger.info(f"[财报摘要] 开始获取 {symbol} 的最近财报")

        # 主要指标接口返回最全面的摘要数据，优先使用
        report = self._fetch_abstract_report(symbol)

        if not report:
            # 降级：分别获取利润表和资产负债表
            parts = []
            profit = self._fetch_benefit_summary(symbol)
            if profit:
                parts.append(profit)
            debt = self._fetch_debt_summary(symbol)
            if debt:
                parts.append(debt)

            if not parts:
                logger.warning(f"[财报摘要] {symbol} 未获取到任何财报数据")
                return ""

            header = (
                f"## 最近财报摘要\n\n"
                f"> 数据来源：同花顺 | 获取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            )
            report = header + "\n".join(parts)

        logger.info(f"[财报摘要] {symbol} 财报摘要生成完成，长度: {len(report)} 字符")
        return report

    def _get_latest_period(self, df: pd.DataFrame, date_col: str = '报告期') -> Optional[str]:
        """从 DataFrame 中找出最近一个年报/季报期"""
        if df is None or df.empty or date_col not in df.columns:
            return None

        best_period = None
        best_score = (0, 0)

        for p in df[date_col].astype(str):
            p = p.strip()
            normalized = p.replace('/', '-').replace('年', '-').replace('月', '-').replace('日', '')
            parts = normalized.split('-')
            if len(parts) < 3:
                continue
            year_str, month_str, day_str = parts[0], parts[1].zfill(2), parts[2]
            month_day = f"{month_str}-{day_str}"

            priority = self._REPORT_PRIORITY.get(month_day, 0)
            if priority == 0:
                continue

            try:
                year = int(year_str)
            except ValueError:
                continue

            score = (year, priority)
            if score > best_score:
                best_score = score
                best_period = p

        return best_period

    def _safe_str(self, val) -> str:
        """安全转换为字符串，处理 False/None/nan"""
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return ""
        if isinstance(val, bool) and not val:
            return ""
        return str(val).strip()

    def _fetch_abstract_report(self, symbol: str) -> str:
        """从 stock_financial_abstract_ths 获取综合财报摘要"""
        try:
            import akshare as ak
            df = ak.stock_financial_abstract_ths(symbol=symbol, indicator="按报告期")
            if df is None or df.empty:
                return ""

            latest_period = self._get_latest_period(df, '报告期')
            if not latest_period:
                return ""

            row = df[df['报告期'].astype(str) == latest_period].iloc[0]

            lines = [
                f"## 最近财报摘要\n",
                f"> 数据来源：同花顺 | 报告期：{latest_period} | 获取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n",
                f"### 核心盈利指标\n",
            ]

            # 营收与利润
            for label, col in [
                ('营业总收入', '营业总收入'),
                ('营业总收入同比增速', '营业总收入同比增长率'),
                ('净利润', '净利润'),
                ('净利润同比增速', '净利润同比增长率'),
                ('扣非净利润', '扣非净利润'),
                ('扣非净利润同比增速', '扣非净利润同比增长率'),
            ]:
                val = self._safe_str(row.get(col))
                if val:
                    lines.append(f"- **{label}**: {val}")

            lines.append(f"\n### 每股指标\n")

            for label, col in [
                ('基本每股收益', '基本每股收益'),
                ('每股净资产', '每股净资产'),
                ('每股经营现金流', '每股经营现金流'),
                ('每股未分配利润', '每股未分配利润'),
            ]:
                val = self._safe_str(row.get(col))
                if val:
                    lines.append(f"- **{label}**: {val}")

            lines.append(f"\n### 盈利能力\n")

            for label, col in [
                ('销售净利率', '销售净利率'),
                ('销售毛利率', '销售毛利率'),
                ('净资产收益率(ROE)', '净资产收益率'),
            ]:
                val = self._safe_str(row.get(col))
                if val:
                    lines.append(f"- **{label}**: {val}")

            lines.append(f"\n### 偿债能力\n")

            for label, col in [
                ('资产负债率', '资产负债率'),
                ('流动比率', '流动比率'),
                ('速动比率', '速动比率'),
            ]:
                val = self._safe_str(row.get(col))
                if val:
                    lines.append(f"- **{label}**: {val}")

            lines.append(f"\n### 运营能力\n")

            for label, col in [
                ('营业周期', '营业周期'),
                ('存货周转率', '存货周转率'),
            ]:
                val = self._safe_str(row.get(col))
                if val:
                    lines.append(f"- **{label}**: {val}")

            lines.append("")
            return "\n".join(lines)

        except Exception as e:
            logger.debug(f"[财报摘要] 主要指标获取失败: {e}")
            return ""

    def _fetch_benefit_summary(self, symbol: str) -> str:
        """从 stock_financial_benefit_ths 获取利润表摘要"""
        try:
            import akshare as ak
            df = ak.stock_financial_benefit_ths(symbol=symbol, indicator="按报告期")
            if df is None or df.empty:
                return ""

            latest_period = self._get_latest_period(df, '报告期')
            if not latest_period:
                return ""

            row = df[df['报告期'].astype(str) == latest_period].iloc[0]

            lines = [f"### 利润表（{latest_period}）\n"]

            # 使用同花顺利润表的核心指标列（带*前缀的汇总列）
            for label, col in [
                ('营业总收入', '*营业总收入'),
                ('营业总成本', '*营业总成本'),
                ('净利润', '*净利润'),
                ('归母净利润', '*归属于母公司所有者的净利润'),
                ('扣非净利润', '*扣除非经常性损益后的净利润'),
                ('营业收入', '其中：营业收入'),
                ('营业成本', '其中：营业成本'),
                ('基本每股收益', '（一）基本每股收益'),
            ]:
                val = self._safe_str(row.get(col))
                if val:
                    lines.append(f"- **{label}**: {val}")

            lines.append("")
            return "\n".join(lines)

        except Exception as e:
            logger.debug(f"[财报摘要] 利润表获取失败: {e}")
            return ""

    def _fetch_debt_summary(self, symbol: str) -> str:
        """从 stock_financial_debt_ths 获取资产负债表摘要"""
        try:
            import akshare as ak
            df = ak.stock_financial_debt_ths(symbol=symbol, indicator="按报告期")
            if df is None or df.empty:
                return ""

            latest_period = self._get_latest_period(df, '报告期')
            if not latest_period:
                return ""

            row = df[df['报告期'].astype(str) == latest_period].iloc[0]

            lines = [f"### 资产负债表（{latest_period}）\n"]

            for label, col in [
                ('总资产', '*资产合计'),
                ('总负债', '*负债合计'),
                ('归母净资产', '*归属于母公司所有者权益合计'),
                ('净资产', '*所有者权益（或股东权益）合计'),
                ('货币资金', '货币资金'),
                ('流动资产合计', '流动资产合计'),
                ('流动负债合计', '流动负债合计'),
            ]:
                val = self._safe_str(row.get(col))
                if val:
                    lines.append(f"- **{label}**: {val}")

            lines.append("")
            return "\n".join(lines)

        except Exception as e:
            logger.debug(f"[财报摘要] 资产负债表获取失败: {e}")
            return ""
