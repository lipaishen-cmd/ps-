"""PCB 钻孔车间工时与顺序相关换型时间计算模型。"""

from __future__ import annotations

import math
from typing import Optional

from data_models import Machine, Order


def processing_time(order: Order, machine: Machine) -> float:
    """
    计算订单 i 在机器 m 上的单趟批次加工时间（规范 5.2 节唯一工时公式）。

    公式：P(i, m) = t_aux(m) + N_i / v(i, m) + ceil(N_i / H_i) * t_tool(m)

    参数
    ----
    order   : Order  — 订单对象（提供 N_i, H_i, efficiency）
    machine : Machine — 机器对象（提供 t_aux, t_tool）

    返回
    ----
    加工时间（分钟，float），与批次叠板单元数无关。

    注意
    ----
    - 效率 v(i, m) 使用订单对象中的 efficiency 字段（来自 Excel），
      不使用机器默认效率，以支持未来数据扩展（规范 3.4 节）。
    - 若订单效率与机型预期效率不一致，data_loader 已发出警告，
      本模块以订单实际值为准。
    """
    # 纯钻削时间（孔数 / 效率）
    t_drill = order.N / order.efficiency

    # 平均换刀时间：ceil(孔数 / 换刀孔限) * 单次换刀工时
    n_tool_changes = math.ceil(order.N / order.H)
    t_tool_total = n_tool_changes * machine.t_tool

    return machine.t_aux + t_drill + t_tool_total


def setup_time(
    machine: Machine,
    prev_order_id: Optional[str],
    curr_order_id: str,
    is_first_batch: bool,
) -> float:
    """
    计算当前批次的换型时间（规范 5.6 节）。

    规则（优先级从高到低）：
      1. 机器首批次（is_first_batch=True）：必须计入初始换型时间 s_setup(m)。
      2. 非首批次、跨订单（prev_order_id != curr_order_id）：计入 s_setup(m)。
      3. 非首批次、同订单（prev_order_id == curr_order_id）：换型时间 = 0。

    参数
    ----
    machine        : Machine — 机器对象（提供 s_setup）
    prev_order_id  : Optional[str] — 前一个批次的订单 ID，首批次时传 None
    curr_order_id  : str — 当前批次的订单 ID
    is_first_batch : bool — 是否为该机器的第一个批次

    返回
    ----
    换型时间（分钟，float）
    """
    if is_first_batch:
        # 首批次强制计入初始换型（规范假设 2 & 10）
        return machine.s_setup

    if prev_order_id is None:
        # 防御性处理：非首批次但前驱为 None，等价于首批次
        return machine.s_setup

    if prev_order_id == curr_order_id:
        # 同订单继承，换型为 0（规范假设 11）
        return 0.0
    else:
        # 跨订单换型（规范假设 12）
        return machine.s_setup


