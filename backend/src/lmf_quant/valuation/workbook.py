"""Spreadsheet of the three-statement model (v2.0): the platform's own template, read back and exported with results.

Template (``template``), one workbook, Portuguese labels, column A always holds the technical key:
  * ``Leia-me``    how to use it;
  * ``Base``       year-0 values (reported, editable) and the scalar assumptions (discount rate, terminal growth,
                   minorities, shares): columns  A key | B label | C value | D note;
  * ``Premissas``  one row per yearly assumption, one column per projected year (C = year 1, D = year 2, ...);
  * ``Historico``  the reported years, for reference only (never read back).
Rates are stored as fractions with a percent number format (the cell shows 10%, holds 0.10).

``read`` returns the model inputs or raises ``WorkbookError`` naming the sheet and cell. A projected year is a column of
``Premissas`` with at least one value; every assumption of that column must then be filled (no silent default).
``with_results`` returns the uploaded workbook plus result sheets (values, not formulas).
"""

from __future__ import annotations

import io
import math
from datetime import date

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from lmf_quant.valuation import three_statement as ts

MAX_BYTES = 2 * 1024 * 1024
PCT, MONEY, TIMES = "0.0%", "#,##0", '0.00"x"'
BASE_LABELS = {
    "revenue": ("Receita líquida (ano base)", MONEY, "Receita do último período publicado."),
    "cash": ("Caixa e aplicações", MONEY, ""),
    "nwc": ("Capital de giro (sem caixa e sem dívida)", MONEY,
            "Ativo circulante menos caixa, menos passivo circulante sem a dívida de curto prazo."),
    "fixed_assets": ("Ativo não circulante", MONEY, "Imobilizado, intangível e demais ativos de longo prazo."),
    "debt": ("Dívida bruta", MONEY, "Empréstimos, financiamentos e debêntures (sem arrendamentos)."),
    "equity": ("Patrimônio líquido", MONEY, ""),
    "wacc": ("Taxa de desconto (WACC)", PCT, "Sua premissa. A plataforma não sugere."),
    "terminal_growth": ("Crescimento na perpetuidade", PCT, "Sua premissa. Precisa ser menor que a taxa de desconto."),
    "minority_interest": ("Participação de minoritários", MONEY, "Descontada do valor da empresa."),
    "shares": ("Quantidade de ações", MONEY, "Opcional: em branco, o resultado sai como valor total do acionista."),
}
YEAR_LABELS = {
    "growth": ("Crescimento da receita", PCT), "ebitda_margin": ("Margem EBITDA", PCT),
    "da_pct": ("Depreciação e amortização / receita", PCT), "capex_pct": ("Investimento (capex) / receita", PCT),
    "nwc_pct": ("Capital de giro / receita", PCT), "interest_rate": ("Juros sobre a dívida do início do ano", PCT),
    "cash_yield": ("Rendimento do caixa do início do ano", PCT),
    "tax_rate": ("Alíquota de imposto sobre o lucro", PCT),
    "net_borrowing": ("Captação líquida de dívida (negativo = amortização)", MONEY),
    "payout": ("Dividendos / lucro líquido", PCT),
}
RESULT_SHEETS = {
    "DRE": [("revenue", "Receita líquida", MONEY), ("ebitda", "EBITDA", MONEY),
            ("da", "Depreciação e amortização", MONEY), ("ebit", "EBIT", MONEY),
            ("interest", "Despesa de juros", MONEY),
            ("fin_income", "Receita financeira", MONEY), ("pretax", "Lucro antes do imposto", MONEY),
            ("tax", "Imposto", MONEY), ("net_income", "Lucro líquido", MONEY)],
    "Fluxo de caixa": [("net_income", "Lucro líquido", MONEY), ("da", "Depreciação e amortização", MONEY),
                       ("delta_nwc", "Aumento do capital de giro", MONEY), ("cfo", "Caixa das operações", MONEY),
                       ("capex", "Investimento (capex)", MONEY), ("cfi", "Caixa dos investimentos", MONEY),
                       ("net_borrowing", "Captação líquida de dívida", MONEY), ("dividends", "Dividendos", MONEY),
                       ("cff", "Caixa dos financiamentos", MONEY), ("delta_cash", "Variação do caixa", MONEY)],
    "Balanço": [("cash", "Caixa e aplicações", MONEY), ("nwc", "Capital de giro", MONEY),
                ("fixed_assets", "Ativo não circulante", MONEY), ("debt", "Dívida bruta", MONEY),
                ("other", "Outros passivos líquidos (constante)", MONEY), ("equity", "Patrimônio líquido", MONEY),
                ("balance_check", "Conferência (deve ser zero)", MONEY)],
    "Crédito": [("net_debt", "Dívida líquida", MONEY), ("net_debt_to_ebitda", "Dívida líquida / EBITDA", TIMES),
                ("interest_coverage", "EBITDA / despesa de juros", TIMES)],
}
README = [
    "Modelo de três demonstrativos — LMF Quant",
    "",
    "1. A aba Base traz os valores do último período publicado da empresa. Confira e ajuste se quiser.",
    "2. Na aba Base, preencha a taxa de desconto (WACC) e o crescimento na perpetuidade. São decisões suas.",
    "3. Na aba Premissas, cada coluna é um ano projetado. Preencha todas as linhas de cada ano que usar.",
    "   Os valores iniciais vêm do que a empresa publicou (o passado, não uma previsão).",
    "   Células em branco não têm base nos demonstrativos: são decisão sua e precisam ser preenchidas.",
    "   Para projetar menos anos, apague as colunas finais; para mais anos, copie a última coluna (máximo 15).",
    "4. Não altere a coluna A (chaves) nem os nomes das abas.",
    "5. Envie o arquivo na plataforma: ela calcula DRE, fluxo de caixa, balanço e o valuation, e devolve tudo.",
    "",
    "O que o modelo faz: receita, EBITDA, depreciação, juros sobre a dívida inicial, imposto, lucro; capital de giro e",
    "capex como fração da receita; dívida muda só pela captação que você digitar; dividendos como fração do lucro.",
    "O caixa é o resultado. Se ficar negativo, o modelo avisa que falta financiamento — ele não inventa dívida.",
    "A aba Historico é só referência e não é lida de volta.",
    "",
    "É uma calculadora das suas premissas. Não é previsão nem recomendação de investimento.",
]
HEAD = Font(bold=True)
FILL = PatternFill("solid", fgColor="EDE9FE")


class WorkbookError(ValueError):
    """A problem in the uploaded workbook (user-facing, in Portuguese, naming sheet and cell)."""


def _header(ws, row: int, values: list) -> None:
    for i, v in enumerate(values, 1):
        c = ws.cell(row=row, column=i, value=v)
        c.font, c.fill = HEAD, FILL


def template(base: dict, years: int, yearly: dict[str, float | None], history: list[dict] | None = None,
             company: str = "", as_of: date | None = None, currency: str | None = None) -> bytes:
    """Workbook pre-filled with ``base`` (year-0 values; missing ones stay blank) and ``yearly`` (the same starting
    value in every projected year; ``None`` stays blank)."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Leia-me"
    for i, line in enumerate([*README, "", f"Empresa: {company}" if company else "",
                              f"Demonstrativos como conhecidos em {as_of}" if as_of else "",
                              f"Valores em {currency} (unidades, não milhares)" if currency else ""], 1):
        ws.cell(row=i, column=1, value=line).font = Font(bold=i == 1)
    ws.column_dimensions["A"].width = 110

    b = wb.create_sheet("Base")
    _header(b, 1, ["chave", "Item", "Valor", "Observação"])
    for r, key in enumerate((*ts.BASE_KEYS, *ts.SCALAR_KEYS), 2):
        label, fmt, note = BASE_LABELS[key]
        b.cell(row=r, column=1, value=key)
        b.cell(row=r, column=2, value=label)
        c = b.cell(row=r, column=3, value=base.get(key))
        c.number_format = fmt
        b.cell(row=r, column=4, value=note)
    for col, w in (("A", 18), ("B", 44), ("C", 22), ("D", 90)):
        b.column_dimensions[col].width = w

    p = wb.create_sheet("Premissas")
    _header(p, 1, ["chave", "Premissa", *[f"Ano {i}" for i in range(1, years + 1)]])
    for r, key in enumerate(ts.YEAR_KEYS, 2):
        label, fmt = YEAR_LABELS[key]
        p.cell(row=r, column=1, value=key)
        p.cell(row=r, column=2, value=label)
        for y in range(years):
            c = p.cell(row=r, column=3 + y, value=yearly.get(key))
            c.number_format = fmt
    p.column_dimensions["A"].width, p.column_dimensions["B"].width = 18, 54
    for y in range(years):
        p.column_dimensions[get_column_letter(3 + y)].width = 16

    h = wb.create_sheet("Historico")
    cols = history or []
    _header(h, 1, ["Publicado (referência, não é lido de volta)", *[str(c["label"]) for c in cols]])
    names = list(dict.fromkeys(k for c in cols for k in c["values"]))
    for r, name in enumerate(names, 2):
        h.cell(row=r, column=1, value=name)
        for j, c in enumerate(cols):
            v = c["values"].get(name)
            h.cell(row=r, column=2 + j, value=v).number_format = MONEY
    h.column_dimensions["A"].width = 46
    for j in range(len(cols)):
        h.column_dimensions[get_column_letter(2 + j)].width = 20
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _number(ws, cell, label: str, required: bool = True) -> float | None:
    v = cell.value
    where = f"aba {ws.title}, célula {cell.coordinate} ({label})"
    if v is None or (isinstance(v, str) and not v.strip()):
        if required:
            raise WorkbookError(f"Falta preencher: {where}.")
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise WorkbookError(f"Valor não numérico em {where}: {str(v)[:40]!r}. Digite um número (ex.: 10% ou 0,1).")
    if not math.isfinite(v):
        raise WorkbookError(f"Valor inválido em {where}.")
    return float(v)


def _rows(ws, keys) -> dict[str, int]:
    found = {}
    for r in range(1, min(ws.max_row, 200) + 1):
        k = ws.cell(row=r, column=1).value
        if isinstance(k, str) and k.strip() in keys:
            found[k.strip()] = r
    missing = [k for k in keys if k not in found]
    if missing:
        raise WorkbookError(f"Na aba {ws.title} faltam as linhas {missing} (a coluna A guarda as chaves e não deve "
                            "ser alterada). Baixe o modelo de novo.")
    return found


def read(content: bytes) -> ts.Inputs:
    if len(content) > MAX_BYTES:
        raise WorkbookError("Arquivo grande demais para uma planilha do modelo (limite de 2 MB).")
    try:
        wb = load_workbook(io.BytesIO(content), data_only=True, read_only=False)
    except Exception:
        raise WorkbookError("Não consegui abrir o arquivo como planilha .xlsx. Use o modelo baixado da plataforma.") \
            from None
    for name in ("Base", "Premissas"):
        if name not in wb.sheetnames:
            raise WorkbookError(f"A planilha não tem a aba {name}. Use o modelo baixado da plataforma.")
    b, p = wb["Base"], wb["Premissas"]
    rows = _rows(b, (*ts.BASE_KEYS, *ts.SCALAR_KEYS))
    val = {k: _number(b, b.cell(row=r, column=3), BASE_LABELS[k][0], required=k != "shares") for k, r in rows.items()}
    prow = _rows(p, ts.YEAR_KEYS)
    years = []
    for col in range(3, 3 + ts.MAX_YEARS + 1):
        cells = {k: p.cell(row=r, column=col) for k, r in prow.items()}
        if all(c.value is None or (isinstance(c.value, str) and not c.value.strip()) for c in cells.values()):
            break
        if col - 2 > ts.MAX_YEARS:
            raise WorkbookError(f"A aba Premissas tem mais de {ts.MAX_YEARS} anos preenchidos.")
        years.append({k: _number(p, c, f"{YEAR_LABELS[k][0]}, ano {col - 2}") for k, c in cells.items()})
    if not years:
        raise WorkbookError("A aba Premissas não tem nenhum ano preenchido (a coluna C é o ano 1).")
    return ts.Inputs(base={k: val[k] for k in ts.BASE_KEYS}, years=years, wacc=val["wacc"],
                     terminal_growth=val["terminal_growth"], minority_interest=val["minority_interest"],
                     shares=val["shares"])


def with_results(content: bytes, result: dict) -> bytes:
    """The uploaded workbook with the result sheets added (replaced when they already exist)."""
    wb = load_workbook(io.BytesIO(content))
    rows = result["years"]
    for name, lines in RESULT_SHEETS.items():
        if name in wb.sheetnames:
            del wb[name]
        ws = wb.create_sheet(name)
        base_col = name == "Balanço"
        _header(ws, 1, ["", *(["Ano base"] if base_col else []), *[f"Ano {r['year']}" for r in rows]])
        for i, (key, label, fmt) in enumerate(lines, 2):
            ws.cell(row=i, column=1, value=label)
            values = ([result["base"].get(key, 0.0)] if base_col else []) + [r[key] for r in rows]
            for j, v in enumerate(values, 2):
                ws.cell(row=i, column=j, value=v).number_format = fmt
        ws.column_dimensions["A"].width = 40
        for j in range(2, len(rows) + 3):
            ws.column_dimensions[get_column_letter(j)].width = 20
    if "Valuation" in wb.sheetnames:
        del wb["Valuation"]
    ws = wb.create_sheet("Valuation")
    v = result["valuation"]
    _header(ws, 1, ["", *[f"Ano {r['year']}" for r in rows]])
    for i, (key, label, fmt) in enumerate((("fcff", "Fluxo de caixa livre da firma", MONEY),
                                           ("discount_factor", "Fator de desconto", "0.0000"),
                                           ("pv", "Valor presente", MONEY)), 2):
        ws.cell(row=i, column=1, value=label)
        for j, r in enumerate(rows, 2):
            ws.cell(row=i, column=j, value=r[key]).number_format = fmt
    summary = [("Taxa de desconto (WACC)", v["wacc"], PCT), ("Crescimento na perpetuidade", v["terminal_growth"], PCT),
               ("Valor presente dos fluxos projetados", v["pv_explicit"], MONEY),
               ("Valor terminal", v["terminal_value"], MONEY),
               ("Valor presente do valor terminal", v["pv_terminal"], MONEY),
               ("Valor da empresa (EV)", v["enterprise_value"], MONEY),
               ("(-) Dívida líquida do ano base", v["net_debt_base"], MONEY),
               ("(-) Minoritários", v["minority_interest"], MONEY),
               ("Valor para o acionista", v["equity_value"], MONEY), ("Quantidade de ações", v["shares"], MONEY),
               ("Valor por ação", v["value_per_share"], "#,##0.00"),
               ("Parcela do valor que vem da perpetuidade", v["terminal_share"], PCT)]
    for i, (label, value, fmt) in enumerate(summary, 7):
        ws.cell(row=i, column=1, value=label).font = HEAD
        ws.cell(row=i, column=2, value=value).number_format = fmt
    if v["status"] != "ok":
        ws.cell(row=20, column=1, value=f"Sem valor: {v['reason']}").alignment = Alignment(wrap_text=True)
    ws.cell(row=22, column=1, value="Calculadora das premissas digitadas. Não é previsão nem recomendação. "
                                    "Valores calculados pela plataforma (não são fórmulas).")
    ws.column_dimensions["A"].width = 46
    for j in range(2, len(rows) + 2):
        ws.column_dimensions[get_column_letter(j)].width = 20
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
