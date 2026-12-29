#!/usr/bin/env python3
"""Rebuild Supplementary_Tables_S1_to_S9.xlsx with XlsxWriter for 100% Excel 2007-365 compatibility.

Preserves all 28 sheets, cell values, formulas + LibreOffice-verified cached values,
styling, column widths, row heights, merged ranges, freeze panes, print setup,
and the Overview BarChart—without LibreOffice's Excel-2007-incompatible XML tags.
"""

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile
import openpyxl
import pypdfium2 as pdfium
import xlsxwriter

SRC_XLSX = pathlib.Path(
    "manuscript/Supplementary_Tables_S1_to_S9.xlsx"
)
INTERMEDIATE_DIR = pathlib.Path("intermediate")
BACKUP_XLSX = INTERMEDIATE_DIR / "Supplementary_Tables_S1_to_S9_lo_backup.xlsx"
NEW_XLSX = INTERMEDIATE_DIR / "Supplementary_Tables_S1_to_S9_excel_compat.xlsx"

BORDER_STYLE_MAP = {
    None: 0,
    "thin": 1,
    "medium": 2,
    "dashed": 3,
    "dotted": 4,
    "thick": 5,
    "double": 6,
    "hair": 7,
    "mediumDashed": 8,
    "dashDot": 9,
    "mediumDashDot": 10,
    "dashDotDot": 11,
    "mediumDashDotDot": 12,
    "slantDashDot": 13,
}

VALIGN_MAP = {
    "top": "top",
    "center": "vcenter",
    "bottom": "bottom",
    "justify": "vjustify",
    "distributed": "vdistributed",
}


def _extract_rgb(color_obj):
  """Returns '#RRGGBB' from an openpyxl Color object, or None."""
  if color_obj is None:
    return None
  if getattr(color_obj, "type", None) == "rgb":
    rgb = color_obj.rgb
    if isinstance(rgb, str) and len(rgb) == 8 and rgb != "00000000":
      return "#" + rgb[2:].upper()
    if isinstance(rgb, str) and len(rgb) == 6:
      return "#" + rgb.upper()
  return None


def _style_key(cell):
  """Builds a hashable style dict tuple for deduplicating XlsxWriter formats."""
  props = {}
  f = cell.font
  if f:
    if f.name:
      props["font_name"] = f.name
    if f.size:
      props["font_size"] = float(f.size)
    if f.bold:
      props["bold"] = True
    if f.italic:
      props["italic"] = True
    if f.underline and f.underline != "none":
      props["underline"] = True
    fc = _extract_rgb(f.color)
    if fc:
      props["font_color"] = fc

  fl = cell.fill
  if fl and fl.fill_type == "solid":
    bg = _extract_rgb(fl.fgColor) or _extract_rgb(fl.start_color)
    if bg:
      props["pattern"] = 1
      props["bg_color"] = bg

  b = cell.border
  if b:
    for side_name in ("top", "bottom", "left", "right"):
      side = getattr(b, side_name, None)
      if side and side.style:
        code = BORDER_STYLE_MAP.get(side.style, 1)
        if code:
          props[side_name] = code
          bc = _extract_rgb(side.color)
          if bc:
            props[f"{side_name}_color"] = bc

  a = cell.alignment
  if a:
    if a.horizontal and a.horizontal != "general":
      props["align"] = a.horizontal
    if a.vertical and a.vertical in VALIGN_MAP:
      props["valign"] = VALIGN_MAP[a.vertical]
    if a.wrap_text:
      props["text_wrap"] = True

  nf = cell.number_format
  if nf and nf not in ("General", "@"):
    props["num_format"] = nf
  elif nf == "@":
    props["num_format"] = "@"

  return tuple(sorted(props.items()))


def rebuild():
  INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
  if not BACKUP_XLSX.exists():
    shutil.copy2(SRC_XLSX, BACKUP_XLSX)

  wb_f = openpyxl.load_workbook(str(BACKUP_XLSX), data_only=False)
  wb_v = openpyxl.load_workbook(str(BACKUP_XLSX), data_only=True)

  out_wb = xlsxwriter.Workbook(
      str(NEW_XLSX),
      {
          "strings_to_numbers": False,
          "strings_to_urls": False,
          "strings_to_formulas": False,
          "nan_inf_to_errors": True,
      },
  )

  fmt_cache = {}

  def get_fmt(cell):
    key = _style_key(cell)
    if not key:
      return None
    if key not in fmt_cache:
      fmt_cache[key] = out_wb.add_format(dict(key))
    return fmt_cache[key]

  total_formulas = 0

  for sname in wb_f.sheetnames:
    ws_f = wb_f[sname]
    ws_v = wb_v[sname]
    out_ws = out_wb.add_worksheet(sname)

    # Gridlines & print setup
    out_ws.hide_gridlines(0)  # Show screen & print gridlines cleanly
    out_ws.set_landscape()
    out_ws.fit_to_pages(1, 0)

    # Freeze panes
    if ws_f.freeze_panes:
      r_fp, c_fp = openpyxl.utils.cell.coordinate_to_tuple(ws_f.freeze_panes)
      out_ws.freeze_panes(r_fp - 1, c_fp - 1)

    # Column widths
    for col_letter, col_dim in ws_f.column_dimensions.items():
      if col_dim.width is not None:
        c_idx = openpyxl.utils.column_index_from_string(col_letter) - 1
        out_ws.set_column(c_idx, c_idx, float(col_dim.width))

    # Row heights
    for row_idx, row_dim in ws_f.row_dimensions.items():
      if row_dim.height is not None:
        out_ws.set_row(row_idx - 1, float(row_dim.height))

    # Track merged cells
    merged_top_left = {}
    merged_skip = set()
    for rng in ws_f.merged_cells.ranges:
      merged_top_left[(rng.min_row, rng.min_col)] = (
          rng.min_row - 1,
          rng.min_col - 1,
          rng.max_row - 1,
          rng.max_col - 1,
      )
      for rr in range(rng.min_row, rng.max_row + 1):
        for cc in range(rng.min_col, rng.max_col + 1):
          if (rr, cc) != (rng.min_row, rng.min_col):
            merged_skip.add((rr, cc))

    max_r = ws_f.max_row or 0
    max_c = ws_f.max_column or 0

    for r in range(1, max_r + 1):
      for c in range(1, max_c + 1):
        if (r, c) in merged_skip:
          continue
        cell_f = ws_f.cell(r, c)
        cell_v = ws_v.cell(r, c)
        val_f = cell_f.value
        val_v = cell_v.value
        fmt = get_fmt(cell_f)

        is_formula = isinstance(val_f, str) and val_f.startswith("=")

        if (r, c) in merged_top_left:
          r1, c1, r2, c2 = merged_top_left[(r, c)]
          if is_formula:
            total_formulas += 1
            out_ws.merge_range(r1, c1, r2, c2, "", fmt)
            out_ws.write_formula(r1, c1, val_f, fmt, val_v)
          elif val_f is None:
            out_ws.merge_range(r1, c1, r2, c2, "", fmt)
          else:
            out_ws.merge_range(r1, c1, r2, c2, val_f, fmt)
          continue

        if is_formula:
          total_formulas += 1
          out_ws.write_formula(r - 1, c - 1, val_f, fmt, val_v)
        elif val_f is None:
          if fmt is not None:
            out_ws.write_blank(r - 1, c - 1, None, fmt)
        elif isinstance(val_f, bool):
          out_ws.write_boolean(r - 1, c - 1, val_f, fmt)
        elif isinstance(val_f, (int, float)):
          out_ws.write_number(r - 1, c - 1, val_f, fmt)
        else:
          out_ws.write_string(r - 1, c - 1, str(val_f), fmt)

    # Recreate Overview native BarChart cleanly in Excel 2007+ format
    if sname == "Overview":
      # Exact row range of the 14 Mammalian Orders (rows 11..24, excluding Row 25 summary)
      last_order_row = 24

      chart = out_wb.add_chart({"type": "column"})
      chart.add_series({
          "name": "=Overview!$E$10",
          "categories": f"=Overview!$A$11:$A${last_order_row}",
          "values": f"=Overview!$E$11:$E${last_order_row}",
          "fill": {"color": "#1B365D"},
          "border": {"color": "#1B365D"},
      })
      chart.set_title({
          "name": (
              "Median Linear DCJ Rearrangement Distance (k_min = 5) Across All"
              " 14 Mammalian Orders (n ≥ 2)"
          ),
          "name_font": {"name": "Calibri", "size": 11, "bold": True},
      })
      chart.set_x_axis({
          "name": "Mammalian Order",
          "name_font": {"name": "Calibri", "size": 9, "bold": True},
          "num_font": {"name": "Calibri", "size": 8, "rotation": -35},
      })
      chart.set_y_axis({
          "name": "Median d_DCJ (k = 5)",
          "name_font": {"name": "Calibri", "size": 9, "bold": True},
          "num_font": {"name": "Calibri", "size": 8},
          "major_gridlines": {"visible": True, "line": {"color": "#D9D9D9"}},
      })
      chart.set_legend({"none": True})
      chart.set_size({"width": 760, "height": 340})
      out_ws.insert_chart("A27", chart)

  out_wb.close()
  wb_f.close()
  wb_v.close()
  print(f"Built Excel-compatible workbook: {NEW_XLSX} ({total_formulas} formulas)")

  # 1. Verify XML compatibility (no LibreOffice loext, dateCompatibility, id=0, etc.)
  with zipfile.ZipFile(NEW_XLSX, "r") as z:
    assert z.testzip() is None, "Zip integrity check failed!"
    for fn in z.namelist():
      if fn.endswith(".xml"):
        txt = z.read(fn).decode("utf-8", errors="ignore")
        assert "loext" not in txt, f"Found loext in {fn}"
        assert "dateCompatibility" not in txt, f"Found dateCompatibility in {fn}"
        assert 'id="0"' not in txt or "chart" not in fn, f"Found id=0 in {fn}"
  print("XML Excel 2007-365 compatibility check: PASSED (0 LibreOffice quirks)")

  # 2. Cell-by-cell verification against original backup
  orig_f = openpyxl.load_workbook(str(BACKUP_XLSX), data_only=False)
  orig_v = openpyxl.load_workbook(str(BACKUP_XLSX), data_only=True)
  new_f = openpyxl.load_workbook(str(NEW_XLSX), data_only=False)
  new_v = openpyxl.load_workbook(str(NEW_XLSX), data_only=True)

  assert orig_f.sheetnames == new_f.sheetnames, "Sheet names mismatch!"
  checked_cells = 0
  checked_formulas = 0
  for sname in orig_f.sheetnames:
    ws_of, ws_ov = orig_f[sname], orig_v[sname]
    ws_nf, ws_nv = new_f[sname], new_v[sname]
    for r in range(1, (ws_of.max_row or 0) + 1):
      for c in range(1, (ws_of.max_column or 0) + 1):
        vf1, vf2 = ws_of.cell(r, c).value, ws_nf.cell(r, c).value
        vv1, vv2 = ws_ov.cell(r, c).value, ws_nv.cell(r, c).value
        if vf1 is None and (vf2 is None or vf2 == ""):
          continue
        checked_cells += 1
        if isinstance(vf1, str) and vf1.startswith("="):
          checked_formulas += 1
          assert vf1 == vf2, f"Formula mismatch at {sname}!R{r}C{c}: {vf1} vs {vf2}"
          if isinstance(vv1, float) and isinstance(vv2, float):
            assert abs(vv1 - vv2) < 1e-9, f"Cached val mismatch at {sname}!R{r}C{c}: {vv1} vs {vv2}"
          else:
            assert vv1 == vv2, f"Cached val mismatch at {sname}!R{r}C{c}: {vv1!r} vs {vv2!r}"
        elif isinstance(vf1, float) and isinstance(vf2, float):
          assert abs(vf1 - vf2) < 1e-9, f"Val mismatch at {sname}!R{r}C{c}: {vf1} vs {vf2}"
        else:
          assert vf1 == vf2, f"Val mismatch at {sname}!R{r}C{c}: {vf1!r} vs {vf2!r}"

  orig_f.close()
  orig_v.close()
  new_f.close()
  new_v.close()
  print(f"Cell-by-cell audit: {checked_cells} cells, {checked_formulas} formulas — 0 mismatches!")

  # 3. Replace output file
  shutil.copy2(NEW_XLSX, SRC_XLSX)
  print(f"Updated output: {SRC_XLSX} ({SRC_XLSX.stat().st_size} bytes)")

  # 4. Run validate_excel.py
  subprocess.run(
      ["python3", "scripts/verify_all_results.py", "--skip-sha"],
      check=True,
  )

  # 5. Render Page 1 (Overview) preview via LibreOffice PDF (read-only, never modifies xlsx)
  with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
    subprocess.run(
        [
            "libreoffice",
            f"-env:UserInstallation=file://{lo_profile}",
            "--headless",
            "--nologo",
            "--nolockcheck",
            "--norestore",
            "--calc",
            "--convert-to",
            "pdf",
            "--outdir",
            str(INTERMEDIATE_DIR),
            str(SRC_XLSX),
        ],
        env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
        timeout=60,
        check=True,
    )
  pdf_path = INTERMEDIATE_DIR / f"{SRC_XLSX.stem}.pdf"
  doc = pdfium.PdfDocument(str(pdf_path))
  try:
    im = doc[0].render(scale=2.0).to_pil().convert("RGB")
    img_path = (INTERMEDIATE_DIR / "overview_excel_compat_page1.png").resolve()
    im.save(str(img_path))
    print(f"Rendered Overview preview: {img_path} (total PDF pages: {len(doc)})")
  finally:
    doc.close()


if __name__ == "__main__":
  rebuild()
