#!/usr/bin/env python3
"""复核 ATK 显存对比报告：逐用例计算 候选/标杆 分配内存比值并按 1.05 判定。

用法：
    python verify_memory.py <report.xlsx | atk_output_dir>
不传参数时，自动在 interfaces/*/atk_output 下找最新的报告 xlsx。

退出码：0 = 全部通过；1 = 存在 ratio>1.05 或运行失败；2 = 找不到报告/表头。
"""

import glob
import os
import sys

from openpyxl import load_workbook

MEMORY_STANDARD = 1.05


def _find_report(arg):
    if arg and os.path.isfile(arg):
        return arg
    roots = [arg] if arg else [os.path.join(os.path.dirname(os.path.abspath(__file__)), "interfaces")]
    patterns = [
        os.path.join(root, "**", "report", "*_reports_*.xlsx") if os.path.isdir(root) else root
        for root in roots
    ]
    found = []
    for pattern in patterns:
        found.extend(glob.glob(pattern, recursive=True))
    if not found:
        return None
    return max(found, key=os.path.getmtime)


def _header_index(header):
    """返回 (candidate_col, bm_col, pass_col, result_col)。"""
    candidate = bm = pass_col = result_col = None
    for index, name in enumerate(header):
        text = "" if name is None else str(name)
        if "分配内存" in text and "candidate" in text:
            candidate = index
        elif "分配内存" in text and "fia_cann" in text:
            bm = index
        elif "内存通过" in text:
            pass_col = index
        elif text == "运行结果":
            result_col = index
    return candidate, bm, pass_col, result_col


def main(argv):
    report = _find_report(argv[1] if len(argv) > 1 else None)
    if report is None:
        print("[error] 找不到报告 xlsx，请显式传入报告路径", file=sys.stderr)
        return 2
    print(f"[report] {report}")

    sheet = load_workbook(report, read_only=True)["statistic"]
    rows = list(sheet.iter_rows(values_only=True))
    header_row = next((i for i, row in enumerate(rows) if row and "运行结果" in [str(v) for v in row]), None)
    if header_row is None:
        print("[error] 表头缺少『运行结果』列", file=sys.stderr)
        return 2
    candidate_col, bm_col, pass_col, result_col = _header_index(rows[header_row])
    if candidate_col is None or bm_col is None:
        print("[error] 表头缺少分配内存列", file=sys.stderr)
        return 2

    total = failed = 0
    bad = []
    max_ratio = None
    for row in rows[header_row + 1:]:
        if not row or row[0] is None:
            continue
        total += 1
        case_id = row[0]
        result = str(row[result_col]) if result_col is not None else "SUCCESS"
        cand = row[candidate_col]
        bm = row[bm_col]
        if result != "SUCCESS" or not isinstance(cand, (int, float)) or not isinstance(bm, (int, float)) or bm <= 0:
            failed += 1
            reason = row[result_col + 1] if result_col is not None and result_col + 1 < len(row) else ""
            bad.append((case_id, "FAILED", None, result, reason))
            continue
        ratio = cand / bm
        if max_ratio is None or ratio > max_ratio:
            max_ratio = ratio
        passed = ratio <= MEMORY_STANDARD
        if pass_col is not None and row[pass_col] is not None:
            passed = passed and bool(row[pass_col])
        if not passed:
            bad.append((case_id, "OVER", ratio, cand, bm))

    print(f"[summary] cases={total} failed={failed} max_ratio={max_ratio}")
    for item in bad:
        print(f"  [FAIL] case={item[0]} kind={item[1]} ratio={item[2]} detail={item[3:]}")
    print("[result]", "PASS" if not bad else "FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
