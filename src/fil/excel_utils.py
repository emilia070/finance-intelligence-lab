"""Small helpers for writing formatted Excel workbooks with live formulas."""
from __future__ import annotations

import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", fgColor="0E3D7E")
HEADER_FONT = Font(color="FFFFFF", bold=True)
INPUT_FILL = PatternFill("solid", fgColor="FFF4D6")   # yellow = editable input


def write_df(ws, df: pd.DataFrame, start_row: int = 1, start_col: int = 1, index: bool = True,
             number_format: str | None = None) -> None:
    data = df.reset_index() if index else df
    for j, col in enumerate(data.columns, start=start_col):
        c = ws.cell(row=start_row, column=j, value=str(col))
        c.fill, c.font = HEADER_FILL, HEADER_FONT
    for i, row in enumerate(data.itertuples(index=False), start=start_row + 1):
        for j, v in enumerate(row, start=start_col):
            if hasattr(v, "item"):
                v = v.item()
            cell = ws.cell(row=i, column=j, value=v)
            if number_format and isinstance(v, float):
                cell.number_format = number_format
    autosize(ws)


def autosize(ws, min_width: int = 8, max_width: int = 45) -> None:
    for col in ws.columns:
        length = max((len(str(c.value)) for c in col if c.value is not None), default=0)
        ws.column_dimensions[get_column_letter(col[0].column)].width = max(min_width, min(max_width, length + 2))
