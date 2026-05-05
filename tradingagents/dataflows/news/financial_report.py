#!/usr/bin/env python3
"""
深度财报分析模块
从同花顺获取三大报表数据（利润表、资产负债表、现金流量表）+ 主要指标，
结合专业财报分析框架生成结构化数据，供 LLM 进行深度洞察。

使用 akshare 1.18.60 实际可用接口:
- stock_financial_abstract_ths  — 主要财务指标（含ROE/周转率/偿债能力）
- stock_financial_benefit_ths   — 利润表（营收/成本/费用/利润明细）
- stock_financial_debt_ths      — 资产负债表（资产/负债/权益结构）
- stock_financial_cash_ths      — 现金流量表（经营/投资/筹资三大活动）
"""

from datetime import datetime
from typing import Optional, Dict, List, Tuple

import pandas as pd

from tradingagents.utils.logging_init import get_logger

logger = get_logger("agents")


class FinancialReportFetcher:
    """获取最近财报数据并生成结构化分析材料"""

    _ANALYSIS_PROMPT = """

---

## 📋 财报深度分析指引（分析师必读）

> 请基于以上四大报表数据，运用以下专业分析框架进行深度洞察。不要简单罗列数据变化，
> 而是要透过数据揭示公司的经营实质、财务质量和未来趋势。

### 一、杜邦分析体系（ROE拆解）
- 将ROE拆解为：**净利率 × 资产周转率 × 权益乘数**
- 判断ROE提升/下降的驱动因素：是盈利能力改善、运营效率提升还是杠杆加大？
- 警惕「杠杆驱动型」ROE：若权益乘数持续上升而净利率/周转率下降，表面ROE好看但质量在恶化

### 二、盈利质量分析
1. **收入质量**：营收增长是否由主营业务驱动？是否存在「增收不增利」？
2. **利润结构**：扣非净利润 vs 净利润的差距 → 非经常性损益占比过高说明盈利不可持续
3. **毛利率趋势**：连续下滑可能意味着竞争加剧、成本失控或产品定价权丧失
4. **费用率变化**：销售费用率/管理费用率/研发费用率的变化趋势，判断管理效率
5. **经营现金流 vs 净利润**：若经营现金流持续低于净利润（比率<0.7），说明利润含金量不足，可能存在应收账款回收困难或收入确认激进

### 三、资产质量与结构分析
1. **资产结构健康度**：货币资金占比、应收账款占比、存货占比是否合理
2. **应收账款**：增速是否远超营收增速？若是，说明回款压力增大，可能存在坏账风险
3. **存货**：存货周转天数是否恶化？存货增速是否远超营收？警惕存货积压/减值风险
4. **商誉**：商誉占总资产比例 > 20% 为高风险信号，关注并购标的业绩是否达标
5. **在建工程**：持续增长的在建工程是否合理推进？长期未转固可能存在虚增资产嫌疑

### 四、负债与偿债能力分析
1. **有息负债率**：（短期借款+长期借款+应付债券）/ 总资产，判断真实杠杆水平
2. **短期偿债压力**：货币资金 / 短期借款 → <1 则存在流动性风险
3. **经营性负债 vs 金融性负债**：应付账款/预收款多为良性经营负债，而银行借款激增需警惕
4. **合同负债趋势**：持续增长说明下游需求旺盛、预收款充足（正面信号）

### 五、现金流分析（最关键维度）
1. **经营活动现金流**：持续为正是底线。结合营收判断现金回款能力
2. **自由现金流** = 经营现金流净额 - 购建固定资产等支付的现金。持续为正说明公司内生造血能力强
3. **投资活动**：大额资本开支方向是否与战略一致？对外投资是否产生回报？
4. **筹资活动**：频繁借款/发债 → 资金紧张；持续分红/回购 → 现金充裕、股东友好
5. **现金流画像判断**：
   - 「+ - -」(经营+ 投资- 筹资-)：成熟现金牛，最健康
   - 「+ - +」(经营+ 投资- 筹资+)：成长扩张期，需关注投资回报
   - 「- - +」(经营- 投资- 筹资+)：烧钱扩张，高风险
   - 「- + +」(经营- 投资+ 筹资+)：变卖资产+借钱度日，最危险

### 六、关键预警信号（红旗检测）
请在分析中主动识别以下风险信号：
- ⚠️ **存贷双高**：货币资金和有息负债同时高企 → 可能存在资金挪用或受限
- ⚠️ **应收/存货增速 >> 营收增速**：连续2期以上需高度警惕
- ⚠️ **经营现金流持续为负**：即便净利润为正，也说明盈利质量极差
- ⚠️ **其他应收款异常增大**：可能存在大股东占款或关联交易
- ⚠️ **毛利率与同行显著偏离**：异常高 → 可能有虚增利润；异常低 → 竞争力丧失
- ⚠️ **频繁变更会计政策/会计估计**：可能是利润调节手段

### 七、综合研判要点
- 本期 vs 上期的核心变化是什么？变化背后的经营逻辑是什么？
- 公司当前处于生命周期哪个阶段（导入期/成长期/成熟期/衰退期）？
- 财务数据是否支撑公司的战略方向和市场叙事？
- 给出你对公司财务健康度的总体评价（优/良/中/差），并说明核心依据
"""

    _REPORT_PRIORITY = {
        '12-31': 4,  # 年报
        '09-30': 3,  # 三季报
        '06-30': 2,  # 中报
        '03-31': 1,  # 一季报
    }

    def get_latest_financial_report(self, symbol: str) -> str:
        """
        获取最近两期财报的完整数据，生成供 LLM 深度分析的结构化材料。
        包含：主要指标趋势、利润表、资产负债表、现金流量表。

        Args:
            symbol: 6位A股代码

        Returns:
            结构化的财报分析材料文本
        """
        symbol = str(symbol).strip().zfill(6)
        logger.info(f"[深度财报] 开始获取 {symbol} 的财报数据")

        sections: List[str] = []
        periods: List[str] = []  # 最近两期报告期

        # ---- 1. 主要指标（含同比趋势） ----
        abstract_data, abstract_periods = self._fetch_table(
            symbol, 'stock_financial_abstract_ths', '按报告期'
        )
        if abstract_data is not None and not abstract_data.empty:
            periods = abstract_periods[:2]
            sections.append(self._format_abstract(abstract_data, periods))

        # ---- 2. 利润表 ----
        benefit_data, _ = self._fetch_table(
            symbol, 'stock_financial_benefit_ths', '按报告期'
        )
        if benefit_data is not None and not benefit_data.empty:
            if not periods:
                periods = self._get_top_periods(benefit_data, '报告期')[:2]
            sections.append(self._format_benefit(benefit_data, periods))

        # ---- 3. 资产负债表 ----
        debt_data, _ = self._fetch_table(
            symbol, 'stock_financial_debt_ths', '按报告期'
        )
        if debt_data is not None and not debt_data.empty:
            sections.append(self._format_debt(debt_data, periods))

        # ---- 4. 现金流量表 ----
        cash_data, _ = self._fetch_table(
            symbol, 'stock_financial_cash_ths', '按报告期'
        )
        if cash_data is not None and not cash_data.empty:
            sections.append(self._format_cash(cash_data, periods))

        if not sections:
            logger.warning(f"[深度财报] {symbol} 未获取到任何财报数据")
            return ""

        header = (
            f"## 深度财报分析数据\n\n"
            f"> 数据来源：同花顺(10jqka) | 获取时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"> 报告期：{periods[0] if periods else '未知'}"
            f"{f'（对比 {periods[1]}' if len(periods) > 1 else ''}）\n"
        )
        result = header + "\n".join(sections) + self._ANALYSIS_PROMPT
        logger.info(f"[深度财报] {symbol} 财报数据生成完成，长度: {len(result)} 字符")
        return result

    # ================================================================
    #  数据获取层
    # ================================================================

    def _fetch_table(self, symbol: str, func_name: str, indicator: str) -> Tuple[Optional[pd.DataFrame], List[str]]:
        """通用获取同花顺财报表，返回 (DataFrame, 最近两期报告期列表)"""
        try:
            import akshare as ak
            func = getattr(ak, func_name)
            df = func(symbol=symbol, indicator=indicator)
            if df is None or df.empty:
                return None, []
            periods = self._get_top_periods(df, '报告期')[:2]
            return df, periods
        except Exception as e:
            logger.debug(f"[深度财报] {func_name} 获取失败: {e}")
            return None, []

    def _get_top_periods(self, df: pd.DataFrame, date_col: str = '报告期') -> List[str]:
        """按报告期优先级排序，返回从新到旧列表"""
        if df is None or df.empty or date_col not in df.columns:
            return []

        scored = []
        for p in df[date_col].astype(str):
            p = p.strip()
            normalized = p.replace('/', '-').replace('年', '-').replace('月', '-').replace('日', '')
            parts = normalized.split('-')
            if len(parts) < 3:
                continue
            month_day = f"{parts[1].zfill(2)}-{parts[2]}"
            priority = self._REPORT_PRIORITY.get(month_day, 0)
            if priority == 0:
                continue
            try:
                score = (int(parts[0]), priority)
            except ValueError:
                continue
            scored.append((score, p))

        scored.sort(reverse=True)
        seen = set()
        result = []
        for _, p in scored:
            if p not in seen:
                seen.add(p)
                result.append(p)
        return result

    def _get_row(self, df: pd.DataFrame, period: str) -> Optional[pd.Series]:
        """获取指定报告期的一行数据"""
        if df is None or df.empty:
            return None
        matched = df[df['报告期'].astype(str) == period]
        if matched.empty:
            return None
        return matched.iloc[0]

    def _s(self, val) -> str:
        """安全转字符串，过滤 False/None/nan"""
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return ""
        if isinstance(val, bool) and not val:
            return ""
        return str(val).strip()

    def _kv(self, row: pd.Series, label: str, col: str) -> str:
        """格式化单行 key-value，值为空则跳过"""
        val = self._s(row.get(col))
        return f"- **{label}**: {val}" if val else ""

    def _kv_compare(self, rows: Dict[str, pd.Series], label: str, col: str) -> str:
        """格式化对比行：本期 / 上期"""
        vals = []
        for period_label, row in rows.items():
            val = self._s(row.get(col)) if row is not None else ""
            if val:
                vals.append(f"{period_label} {val}")
        return f"- **{label}**: {' | '.join(vals)}" if vals else ""

    # ================================================================
    #  格式化层 —— 四大报表
    # ================================================================

    def _format_abstract(self, df: pd.DataFrame, periods: List[str]) -> str:
        """主要财务指标 —— 含同比趋势"""
        rows = {}
        for i, p in enumerate(periods):
            rows[f"{'本期' if i == 0 else '上期'}"] = self._get_row(df, p)

        cur = rows.get('本期')
        if cur is None:
            return ""

        lines = [
            f"### 一、主要财务指标（{periods[0]}）\n",
            "#### 盈利能力与成长性\n",
        ]

        fields = [
            ('营业总收入', '营业总收入'),
            ('营业总收入同比', '营业总收入同比增长率'),
            ('净利润', '净利润'),
            ('净利润同比', '净利润同比增长率'),
            ('扣非净利润', '扣非净利润'),
            ('扣非净利润同比', '扣非净利润同比增长率'),
            ('基本每股收益', '基本每股收益'),
            ('销售净利率', '销售净利率'),
            ('销售毛利率', '销售毛利率'),
            ('净资产收益率(ROE)', '净资产收益率'),
            ('ROE-摊薄', '净资产收益率-摊薄'),
        ]
        for label, col in fields:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines += [
            "\n#### 每股指标\n",
        ]
        for label, col in [
            ('每股净资产', '每股净资产'),
            ('每股经营现金流', '每股经营现金流'),
            ('每股未分配利润', '每股未分配利润'),
            ('每股资本公积金', '每股资本公积金'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines += [
            "\n#### 偿债与运营效率\n",
        ]
        for label, col in [
            ('资产负债率', '资产负债率'),
            ('流动比率', '流动比率'),
            ('速动比率', '速动比率'),
            ('产权比率', '产权比率'),
            ('营业周期(天)', '营业周期'),
            ('存货周转率', '存货周转率'),
            ('存货周转天数', '存货周转天数'),
            ('应收账款周转天数', '应收账款周转天数'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines.append("\n")
        return "\n".join(lines)

    def _format_benefit(self, df: pd.DataFrame, periods: List[str]) -> str:
        """利润表 —— 收入成本费用结构分析"""
        rows = {}
        for i, p in enumerate(periods):
            rows[f"{'本期' if i == 0 else '上期'}"] = self._get_row(df, p)

        cur = rows.get('本期')
        if cur is None:
            return ""

        lines = [
            f"### 二、利润表（{periods[0]}）\n",
            "#### 收入与成本结构\n",
        ]

        # 核心汇总列（带*前缀）
        for label, col in [
            ('营业总收入', '*营业总收入'),
            ('营业总成本', '*营业总成本'),
            ('营业利润', '三、营业利润'),
            ('利润总额', '四、利润总额'),
            ('所得税费用', '减：所得税费用'),
            ('净利润', '*净利润'),
            ('归母净利润', '*归属于母公司所有者的净利润'),
            ('少数股东损益', '少数股东损益'),
            ('扣非净利润', '*扣除非经常性损益后的净利润'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines += ["\n#### 成本费用明细\n"]

        for label, col in [
            ('营业收入', '其中：营业收入'),
            ('营业成本', '其中：营业成本'),
            ('税金及附加', '营业税金及附加'),
            ('销售费用', '销售费用'),
            ('管理费用', '管理费用'),
            ('研发费用', '研发费用'),
            ('财务费用', '财务费用'),
            ('利息费用', '其中：利息费用'),
            ('利息收入', '利息收入'),
            ('资产减值损失', '资产减值损失'),
            ('信用减值损失', '信用减值损失'),
            ('投资收益', '投资收益'),
            ('其他收益', '其他收益'),
            ('基本每股收益', '（一）基本每股收益'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines.append("\n")
        return "\n".join(lines)

    def _format_debt(self, df: pd.DataFrame, periods: List[str]) -> str:
        """资产负债表 —— 资产/负债/权益结构"""
        rows = {}
        for i, p in enumerate(periods):
            rows[f"{'本期' if i == 0 else '上期'}"] = self._get_row(df, p)

        cur = rows.get('本期')
        if cur is None:
            return ""

        lines = [
            f"### 三、资产负债表（{periods[0]}）\n",
            "#### 资产结构\n",
        ]

        for label, col in [
            ('总资产', '*资产合计'),
            ('流动资产合计', '流动资产合计'),
            ('非流动资产合计', '非流动资产合计'),
            ('货币资金', '货币资金'),
            ('交易性金融资产', '交易性金融资产'),
            ('应收票据及应收账款', '应收票据及应收账款'),
            ('预付款项', '预付款项'),
            ('存货', '存货'),
            ('长期股权投资', '长期股权投资'),
            ('固定资产合计', '固定资产合计'),
            ('在建工程合计', '在建工程合计'),
            ('无形资产', '无形资产'),
            ('商誉', '递延所得税资产'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines += ["\n#### 负债结构\n"]

        for label, col in [
            ('总负债', '*负债合计'),
            ('流动负债合计', '流动负债合计'),
            ('非流动负债合计', '非流动负债合计'),
            ('短期借款', '短期借款'),
            ('应付票据及应付账款', '应付票据及应付账款'),
            ('合同负债', '合同负债'),
            ('应付职工薪酬', '应付职工薪酬'),
            ('应交税费', '应交税费'),
            ('长期借款', '长期借款'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines += ["\n#### 所有者权益\n"]

        for label, col in [
            ('归母净资产', '*归属于母公司所有者权益合计'),
            ('少数股东权益', '少数股东权益'),
            ('净资产合计', '*所有者权益（或股东权益）合计'),
            ('实收资本(股本)', '实收资本（或股本）'),
            ('资本公积', '资本公积'),
            ('盈余公积', '盈余公积'),
            ('未分配利润', '未分配利润'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines.append("\n")
        return "\n".join(lines)

    def _format_cash(self, df: pd.DataFrame, periods: List[str]) -> str:
        """现金流量表 —— 三大活动现金流"""
        rows = {}
        for i, p in enumerate(periods):
            rows[f"{'本期' if i == 0 else '上期'}"] = self._get_row(df, p)

        cur = rows.get('本期')
        if cur is None:
            return ""

        lines = [
            f"### 四、现金流量表（{periods[0]}）\n",
            "#### 经营活动现金流\n",
        ]

        for label, col in [
            ('销售商品收到现金', '销售商品、提供劳务收到的现金'),
            ('经营活动现金流入小计', '经营活动现金流入小计'),
            ('购买商品支付现金', '购买商品、接受劳务支付的现金'),
            ('支付职工薪酬', '支付给职工以及为职工支付的现金'),
            ('支付各项税费', '支付的各项税费'),
            ('经营活动现金流出小计', '经营活动现金流出小计'),
            ('经营活动现金流量净额', '*经营活动产生的现金流量净额'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines += ["\n#### 投资活动现金流\n"]

        for label, col in [
            ('购建固定资产等支付', '购建固定资产、无形资产和其他长期资产支付的现金'),
            ('投资支付现金', '投资支付的现金'),
            ('投资活动现金流量净额', '*投资活动产生的现金流量净额'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines += ["\n#### 筹资活动现金流\n"]

        for label, col in [
            ('取得借款收到现金', '取得借款收到的现金'),
            ('偿还债务支付现金', '偿还债务支付的现金'),
            ('分配股利/偿付利息', '分配股利、利润或偿付利息支付的现金'),
            ('筹资活动现金流量净额', '*筹资活动产生的现金流量净额'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines += ["\n#### 现金余额\n"]

        for label, col in [
            ('期初现金余额', '加：期初现金及现金等价物余额'),
            ('期末现金余额', '*期末现金及现金等价物余额'),
            ('现金净增加额', '*现金及现金等价物净增加额'),
        ]:
            line = self._kv_compare(rows, label, col)
            if line:
                lines.append(line)

        lines.append("\n")
        return "\n".join(lines)
