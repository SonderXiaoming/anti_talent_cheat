
"""命令行入口：
支持以非交互模式一次性生成可视化或运行异常检测，或使用 --interactive 进入交互式命令行（保留交互逻辑）。
示例：
  python mian.py --target pk_total_exp --show-type scatter --x-log --db-path ./20251101.db
  python mian.py --detect --target fire_talent --anomaly-threshold 3.5
"""

import argparse
import asyncio
import sys
import traceback

from common import ShowType, VisualizationType, DEFAULT_DB_PATH, DEFAULT_VISUALIZATION_TARGET, DEFAULT_SHOW_TYPE
from database.dal import SQLA
from util import fetch_to_df, visualization, anomaly_analysis


HELP_MSG = f"""支持的指令：
    可视化 <target> <show_type> <x_log> <y_log>
    异常 <target> <method> <threshold> [direction]

说明：
    - <target> 可为：{', '.join([f'{e.value}' for e in VisualizationType])}
    - <method> 可为：zscore, iqr, knn, lof, residual, isolation_forest
    - <threshold> 为阈值（浮点数），某些方法可能不使用该参数
    - [direction] 可选：high（默认）、low、both
输入 'exit' 退出程序
"""




async def interactive_loop(db_path: str):
    sqla = SQLA(db_path)
    print(f"已连接数据库: {db_path}，初始化数据中...")
    df = await fetch_to_df(sqla)
    while True:
        cmd = input("输入帮助获取支持的指令，或输入 exit 退出：\n")
        if cmd.strip() == "exit":
            break
        if cmd.strip() == "帮助":
            print(HELP_MSG)
            continue
        try:
            inputs = cmd.split()
            if len(inputs) == 0:
                continue
            command = inputs[0]
            args = inputs[1:]
            if command == "可视化":
                # 如果参数不足，使用默认值（支持传入 enum name 或 value）
                # 参数格式： 可视化 <target> <show_type> <x_log> <y_log>
                # 其中 x_log/y_log 可为 'y' 表示 True，其它视为 False
                target_str = args[0] if len(args) > 0 else DEFAULT_VISUALIZATION_TARGET
                show_type_str = args[1] if len(args) > 1 else DEFAULT_SHOW_TYPE
                x_log = args[2].lower() == 'y' if len(args) > 2 else False
                y_log = args[3].lower() == 'y' if len(args) > 3 else False
                try:
                    vis_target = VisualizationType.get(target_str)
                    show_type = ShowType.get(show_type_str)
                except ValueError as ve:
                    print(f"参数解析错误：{ve}")
                    continue
                # 提示使用的参数（便于交互）
                print(f"执行：可视化 target={vis_target.name}, show_type={show_type.name}, x_log={x_log}, y_log={y_log}")
                await visualization(df, vis_target, show_type, x_log, y_log)
            elif command == "异常":
                # 参数格式： 异常 <target> <method> <threshold>
                target_str = args[0] if len(args) > 0 else DEFAULT_VISUALIZATION_TARGET
                methods_str = args[1] if len(args) > 1 else "zscore"
                try:
                    th = float(args[2]) if len(args) > 2 else 3.0
                except Exception:
                    print("阈值解析失败，使用默认 3.0")
                    th = 3.0
                try:
                    target = VisualizationType.get(target_str)
                except ValueError as ve:
                    print(f"参数解析错误：{ve}")
                    continue
                # map target enum to actual dataframe column name for display
                if target == VisualizationType.pk_total_exp:
                    ycol = "pk_total_exp"
                elif target == VisualizationType.fire_talent:
                    ycol = "fire_talent"
                elif target == VisualizationType.water_talent:
                    ycol = "water_talent"
                elif target == VisualizationType.wind_talent:
                    ycol = "wind_talent"
                elif target == VisualizationType.light_talent:
                    ycol = "light_talent"
                elif target == VisualizationType.dark_talent:
                    ycol = "dark_talent"
                else:
                    ycol = None
                methods = [m.strip() for m in methods_str.split(",") if m.strip()]
                # 可选方向参数（high/low/both），位于第四个参数位置（可选），交互默认 high
                direction = args[3] if len(args) > 3 else "high"
                results = await anomaly_analysis(df, target, methods=methods, threshold_std=th, out_dir="output", direction=direction)
                print("异常检测已完成（按方法）：")
                for method, anom_df in results.items():
                    print(f"  {method}: {len(anom_df)} anomalies")
                    if len(anom_df) > 0:
                        base_cols = ["viewer_id", "total_power"]
                        if ycol:
                            base_cols.append(ycol)
                        cols = [c for c in base_cols + ["residual", "zscore", "knn_distance", "lof_score"] if c in anom_df.columns]
                        print(anom_df[cols].head(10).to_string(index=False))
            else:
                print("未知指令，请重新输入")
        except Exception as e:
            traceback.print_exc()
            print(f"指令解析出错：{e}，请重新输入")


def build_parser() -> argparse.ArgumentParser:
    """构建简化的命令行解析器，仅保留实际使用的选项。

    说明：之前存在许多未接入主流程的选项（例如 --methods、--detect 等），
    为避免误导与冗余，这里先移除它们。未来若实现非交互流程，可在此处扩展。
    """
    p = argparse.ArgumentParser(description="可视化工具 CLI（简化）")
    p.add_argument("--db-path", default=DEFAULT_DB_PATH, help=f"sqlite db path (default: {DEFAULT_DB_PATH})")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
            asyncio.run(interactive_loop(args.db_path))
    except Exception as e:
        print(f"运行出错：{e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


