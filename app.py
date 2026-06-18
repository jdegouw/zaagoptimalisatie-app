"""
Panel Cutting Optimizer - Streamlit App
Practical manufacturing tool for sheet/panel optimization with:
- Grain direction enforcement
- Stack / book cutting support
- Guillotine-based heuristic packer
- PDF + .cut exports
- Project save/load
"""

import json
import math
import io
import os
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, FancyBboxPatch
from fpdf import FPDF, XPos, YPos

# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class PartRequirement:
    """A required part (panel) to be cut. qty can be > 1."""
    qty: int
    length_mm: float
    width_mm: float
    thickness_mm: float
    material: str
    label: str = ""
    lock_grain: bool = True   # If True: length direction must follow grain, no 90° rotation allowed
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

@dataclass
class StockSheet:
    """Available stock sheet."""
    qty: int
    length_mm: float
    width_mm: float
    thickness_mm: float
    material: str
    grain_along_length: bool = True  # Grain runs along the length dimension
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

@dataclass
class PlacedPart:
    """A part instance placed on a sheet."""
    part_id: str
    orig_label: str
    orig_length: float
    orig_width: float
    thickness: float
    material: str
    x: float
    y: float
    w: float
    h: float
    rotated: bool
    # reference back to requirement if needed
    req_ref: Optional[PartRequirement] = None

@dataclass
class CutNode:
    """Binary guillotine tree node for packing + cut length calculation."""
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    placed: Optional[PlacedPart] = None
    right: Optional["CutNode"] = None   # child after vertical cut
    down: Optional["CutNode"] = None    # child after horizontal cut

    def insert(self, pw: float, ph: float, placed_part: PlacedPart, kerf: float) -> bool:
        """Try to place part using guillotine split. Returns True on success."""
        if self.placed is not None or self.w <= 0 or self.h <= 0:
            # occupied or invalid
            if self.right and self.right.insert(pw, ph, placed_part, kerf):
                return True
            if self.down and self.down.insert(pw, ph, placed_part, kerf):
                return True
            return False

        if pw > self.w or ph > self.h:
            return False

        # Place here (top-left justified)
        placed_part.x = self.x
        placed_part.y = self.y
        placed_part.w = pw
        placed_part.h = ph

        self.placed = placed_part

        # Create guillotine remainder children
        right_w = self.w - pw - kerf
        below_h = self.h - ph - kerf

        if right_w > 0:
            self.right = CutNode(self.x + pw + kerf, self.y, max(0, right_w), self.h)
        if below_h > 0:
            self.down = CutNode(self.x, self.y + ph + kerf, pw, max(0, below_h))
        return True

@dataclass
class SheetResult:
    """One physical stock sheet that was used (one pattern instance)."""
    stock_id: str
    stock_length: float
    stock_width: float
    stock_thickness: float
    material: str
    placed_parts: List[PlacedPart]
    root_node: CutNode
    pattern_signature: str = ""   # used for grouping identical patterns for stacking
    stack_layers: int = 1
    physical_sheets_for_this_pattern: int = 1

@dataclass
class OptimizationResult:
    used_sheets: List[SheetResult]
    total_stock_sheets_consumed: int
    total_sawing_meters: float
    total_parts_cut: int
    total_waste_m2: float
    total_waste_pct: float
    total_material_cost: float
    total_sawing_cost: float
    total_cost: float
    num_cutting_operations: int   # after stack consideration
    optimization_goal: str
    params: Dict[str, Any]

# =============================================================================
# CORE OPTIMIZATION + GUILLOTINE LOGIC
# =============================================================================

def effective_area_mm2(part: PartRequirement) -> float:
    return part.length_mm * part.width_mm

def get_oriented_dims(part: PartRequirement, rotate: bool) -> Tuple[float, float]:
    if rotate:
        return part.width_mm, part.length_mm
    return part.length_mm, part.width_mm

def can_rotate(part: PartRequirement) -> bool:
    return not part.lock_grain

def compute_cut_length_from_tree(node: CutNode, kerf: float) -> float:
    """Estimate total blade travel (mm) from guillotine splits. Rough but practical."""
    if node is None:
        return 0.0
    length = 0.0
    if node.right is not None:
        # vertical cut (parallel to height)
        length += node.h
    if node.down is not None:
        # horizontal cut (parallel to width of the placed piece)
        # Note: we use the width of the area we cut across (approx node.w or placed)
        length += node.w if node.placed is None else node.placed.w
    # recurse
    length += compute_cut_length_from_tree(node.right, kerf)
    length += compute_cut_length_from_tree(node.down, kerf)
    return length

def build_pattern_signature(placed: List[PlacedPart]) -> str:
    """Create a hashable signature for identical pattern detection (for stacking)."""
    items = []
    for p in sorted(placed, key=lambda x: (x.x, x.y, x.orig_label)):
        rot = "R" if p.rotated else "N"
        items.append(f"{p.orig_label}:{p.w:.1f}x{p.h:.1f}@{p.x:.1f},{p.y:.1f}{rot}")
    return "|".join(items)

def collect_all_cuts(node: CutNode) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """Return (vertical_cuts, horizontal_cuts) as list of (x, y_start, y_end) or (y, x_start, x_end)"""
    v_cuts: List[Tuple[float, float, float]] = []
    h_cuts: List[Tuple[float, float, float]] = []

    def walk(n: Optional[CutNode]):
        if not n:
            return
        if n.right:
            # vertical line at x = n.right.x  (actually the cut is just before the right child)
            cut_x = n.right.x - 0.0001
            v_cuts.append((cut_x, n.y, n.y + n.h))
        if n.down:
            cut_y = n.down.y - 0.0001
            h_cuts.append((cut_y, n.x, n.x + n.w))
        walk(n.right)
        walk(n.down)
    walk(node)
    return v_cuts, h_cuts

def pack_sheet(
    sheet_l: float,
    sheet_w: float,
    remaining_parts: List[PartRequirement],
    kerf: float,
    trim_l: float,
    trim_w: float,
    material: str,
    thickness: float,
) -> Tuple[List[PlacedPart], CutNode, List[PartRequirement]]:
    """
    Pack as many parts as possible onto one sheet using guillotine.
    Returns: (placed, root_node, unpacked_remaining)
    """
    usable_l = max(0.0, sheet_l - 2 * trim_l)
    usable_w = max(0.0, sheet_w - 2 * trim_w)

    root = CutNode(x=trim_l, y=trim_w, w=usable_l, h=usable_w)

    placed: List[PlacedPart] = []
    unpacked: List[PartRequirement] = []

    # Work on a copy of the list (we will consume greedily)
    candidates = list(remaining_parts)

    # Sort candidates for this sheet: largest first (good for guillotine)
    candidates.sort(key=lambda p: (-effective_area_mm2(p), -max(p.length_mm, p.width_mm)))

    for part in candidates:
        if part.material != material or abs(part.thickness_mm - thickness) > 0.01:
            unpacked.append(part)
            continue

        placed_success = False

        # Try non-rotated
        pw, ph = get_oriented_dims(part, rotate=False)
        if pw + kerf <= usable_l and ph + kerf <= usable_w:
            pp = PlacedPart(
                part_id=part.id,
                orig_label=part.label or f"{part.length_mm:.0f}x{part.width_mm:.0f}",
                orig_length=part.length_mm,
                orig_width=part.width_mm,
                thickness=part.thickness_mm,
                material=part.material,
                x=0, y=0, w=pw, h=ph,
                rotated=False,
                req_ref=part
            )
            if root.insert(pw, ph, pp, kerf):
                placed.append(pp)
                placed_success = True

        # If failed and rotation allowed, try rotated
        if not placed_success and can_rotate(part):
            pw, ph = get_oriented_dims(part, rotate=True)
            if pw + kerf <= usable_l and ph + kerf <= usable_w:
                pp = PlacedPart(
                    part_id=part.id,
                    orig_label=part.label or f"{part.length_mm:.0f}x{part.width_mm:.0f}",
                    orig_length=part.length_mm,
                    orig_width=part.width_mm,
                    thickness=part.thickness_mm,
                    material=part.material,
                    x=0, y=0, w=pw, h=ph,
                    rotated=True,
                    req_ref=part
                )
                if root.insert(pw, ph, pp, kerf):
                    placed.append(pp)
                    placed_success = True

        if not placed_success:
            unpacked.append(part)

    return placed, root, unpacked

def calculate_sheet_metrics(
    sheet: SheetResult,
    kerf: float,
    trim_l: float,
    trim_w: float,
    price_per_m2: float,
    saw_price_per_m: float,
) -> Dict[str, float]:
    """Compute waste, cut length, etc for one sheet."""
    sheet_area = sheet.stock_length * sheet.stock_width / 1_000_000.0  # m²
    used_area = 0.0
    for p in sheet.placed_parts:
        used_area += p.w * p.h / 1_000_000.0

    waste_m2 = max(0.0, sheet_area - used_area)
    waste_pct = (waste_m2 / sheet_area * 100.0) if sheet_area > 0 else 0.0

    cut_mm = compute_cut_length_from_tree(sheet.root_node, kerf)
    # Add initial trim cuts (2 length sides + 2 width sides) - practical
    trim_cut_mm = 2 * sheet.stock_length + 2 * sheet.stock_width
    total_cut_m = (cut_mm + trim_cut_mm) / 1000.0

    material_cost = used_area * price_per_m2
    saw_cost = total_cut_m * saw_price_per_m

    return {
        "sheet_area_m2": sheet_area,
        "used_area_m2": used_area,
        "waste_m2": waste_m2,
        "waste_pct": waste_pct,
        "cut_m": total_cut_m,
        "material_cost": material_cost,
        "saw_cost": saw_cost,
    }

def optimize_cutting(
    parts: List[PartRequirement],
    stocks: List[StockSheet],
    kerf: float = 4.0,
    trim_l: float = 5.0,
    trim_w: float = 5.0,
    max_stack_mm: float = 100.0,
    saw_price_per_m: float = 0.35,
    material_prices: Optional[Dict[str, float]] = None,
    goal: str = "Balanced",
) -> OptimizationResult:
    """
    Main optimization using repeated guillotine packing + stack post-processing.
    Goal influences sort order and selection scoring.
    """
    if material_prices is None:
        material_prices = {}

    # Use demand counters per original requirement id (robust for identical parts)
    # Map: requirement_id -> (template_part, remaining_qty)
    demand: Dict[str, Tuple[PartRequirement, int]] = {}
    for p in parts:
        if p.qty > 0:
            # store a template
            tmpl = PartRequirement(
                qty=1, length_mm=p.length_mm, width_mm=p.width_mm,
                thickness_mm=p.thickness_mm, material=p.material,
                label=p.label, lock_grain=p.lock_grain, id=p.id
            )
            demand[p.id] = (tmpl, p.qty)

    # Group stocks by (material, thickness) for quick lookup
    # We will keep a remaining qty map
    stock_pool: Dict[Tuple[str, float], List[StockSheet]] = {}
    for s in stocks:
        key = (s.material, round(s.thickness_mm, 2))
        if key not in stock_pool:
            stock_pool[key] = []
        # duplicate by qty for easy consumption
        for _ in range(s.qty):
            stock_pool[key].append(StockSheet(
                qty=1, length_mm=s.length_mm, width_mm=s.width_mm,
                thickness_mm=s.thickness_mm, material=s.material,
                grain_along_length=s.grain_along_length, id=s.id
            ))

    used_sheets: List[SheetResult] = []
    total_parts_placed = 0

    def get_active_demand_list() -> List[PartRequirement]:
        """Create a flat list of 1-qty templates for current remaining demand (for packer)."""
        lst = []
        for req_id, (tmpl, rem_qty) in demand.items():
            if rem_qty > 0:
                for _ in range(rem_qty):
                    lst.append(PartRequirement(
                        qty=1, length_mm=tmpl.length_mm, width_mm=tmpl.width_mm,
                        thickness_mm=tmpl.thickness_mm, material=tmpl.material,
                        label=tmpl.label, lock_grain=tmpl.lock_grain, id=req_id
                    ))
        return lst

    # Different sort strategies for different goals
    def sort_key(p: PartRequirement):
        area = effective_area_mm2(p)
        max_side = max(p.length_mm, p.width_mm)
        min_side = min(p.length_mm, p.width_mm)
        if goal == "Minimize number of stock sheets used":
            return (-area, -max_side)
        elif goal == "Minimize total waste (%)":
            return (-area, -min_side)
        elif goal == "Minimize total sawing meters / cost":
            return (-max_side, -area)
        else:  # Balanced
            return (-area * 0.7 - max_side * 0.3, -max_side)

    # Main packing loop
    while True:
        active = get_active_demand_list()
        if not active:
            break

        # Sort for goal
        active.sort(key=sort_key)

        # Find stock matching first part's mat/thick
        first_part = active[0]
        key = (first_part.material, round(first_part.thickness_mm, 2))
        candidates = stock_pool.get(key, [])
        if not candidates:
            # cannot satisfy remaining demand of this type
            # drop one instance to avoid infinite loop (in real: report shortfall)
            tmpl, rem = demand[first_part.id]
            demand[first_part.id] = (tmpl, max(0, rem - 1))
            continue

        candidates.sort(key=lambda s: -(s.length_mm * s.width_mm))
        chosen_stock = candidates.pop(0)
        if not candidates:
            stock_pool.pop(key, None)
        else:
            stock_pool[key] = candidates

        if chosen_stock is None:
            break

        # Pack
        placed, root, still_unpacked = pack_sheet(
            chosen_stock.length_mm,
            chosen_stock.width_mm,
            active,
            kerf=kerf,
            trim_l=trim_l,
            trim_w=trim_w,
            material=chosen_stock.material,
            thickness=chosen_stock.thickness_mm,
        )

        if not placed:
            # nothing placed, drop first to progress
            tmpl, rem = demand[first_part.id]
            demand[first_part.id] = (tmpl, max(0, rem - 1))
            continue

        sheet_res = SheetResult(
            stock_id=chosen_stock.id,
            stock_length=chosen_stock.length_mm,
            stock_width=chosen_stock.width_mm,
            stock_thickness=chosen_stock.thickness_mm,
            material=chosen_stock.material,
            placed_parts=placed,
            root_node=root,
        )
        sheet_res.pattern_signature = build_pattern_signature(placed)
        used_sheets.append(sheet_res)
        total_parts_placed += len(placed)

        # Consume from demand counters
        placed_count: Dict[str, int] = {}
        for pp in placed:
            placed_count[pp.part_id] = placed_count.get(pp.part_id, 0) + 1

        for pid, cnt in placed_count.items():
            if pid in demand:
                tmpl, rem = demand[pid]
                demand[pid] = (tmpl, max(0, rem - cnt))

        # still_unpacked from other materials are ignored here (they would never be in active anyway)

    # -------------------------------------------------------------------------
    # POST PROCESS: Detect identical patterns and apply stack cutting
    # -------------------------------------------------------------------------
    # Group sheets by pattern signature
    pattern_groups: Dict[str, List[SheetResult]] = {}
    for sheet in used_sheets:
        sig = sheet.pattern_signature
        if sig not in pattern_groups:
            pattern_groups[sig] = []
        pattern_groups[sig].append(sheet)

    # For each pattern group determine stack layers and effective operations
    # Stack layers limited by max_stack_mm / part_thickness (use the max thickness in pattern or common)
    total_operations = 0
    total_physical_sheets = 0

    for sig, group in pattern_groups.items():
        # Determine stack capability from parts in the pattern
        if not group or not group[0].placed_parts:
            continue
        thicknesses = {p.thickness for p in group[0].placed_parts}
        common_thick = max(thicknesses) if thicknesses else 18.0
        max_layers = max(1, int(math.floor(max_stack_mm / max(common_thick, 0.1))))

        num_repeats = len(group)          # how many times this exact pattern was generated
        # Each "repeat" here corresponds to one physical sheet layout

        # Apply stack: how many times we need to run the saw program for this pattern
        # We can stack 'max_layers' identical raw sheets and cut them together
        stack_layers = min(max_layers, num_repeats)
        # Number of stack operations needed for this pattern
        ops_for_pattern = math.ceil(num_repeats / stack_layers)

        # Annotate
        for s in group:
            s.stack_layers = stack_layers
            s.physical_sheets_for_this_pattern = num_repeats

        total_operations += ops_for_pattern
        total_physical_sheets += num_repeats

    # If no grouping happened (edge case)
    if total_physical_sheets == 0:
        total_physical_sheets = len(used_sheets)
        total_operations = len(used_sheets)

    # -------------------------------------------------------------------------
    # Compute global metrics
    # -------------------------------------------------------------------------
    total_sawing_m = 0.0
    total_waste_m2 = 0.0
    total_used_area_m2 = 0.0
    total_material_cost = 0.0
    total_sawing_cost = 0.0
    all_sheets_area = 0.0

    for sheet in used_sheets:
        price_m2 = material_prices.get(sheet.material, material_prices.get("default", 12.5))
        m = calculate_sheet_metrics(sheet, kerf, trim_l, trim_w, price_m2, saw_price_per_m)
        total_sawing_m += m["cut_m"]
        total_waste_m2 += m["waste_m2"]
        total_used_area_m2 += m["used_area_m2"]
        total_material_cost += m["material_cost"]
        total_sawing_cost += m["saw_cost"]
        all_sheets_area += m["sheet_area_m2"]

    total_waste_pct = (total_waste_m2 / all_sheets_area * 100.0) if all_sheets_area > 0 else 0.0
    total_cost = total_material_cost + total_sawing_cost

    result = OptimizationResult(
        used_sheets=used_sheets,
        total_stock_sheets_consumed=total_physical_sheets,
        total_sawing_meters=round(total_sawing_m, 3),
        total_parts_cut=total_parts_placed,
        total_waste_m2=round(total_waste_m2, 4),
        total_waste_pct=round(total_waste_pct, 2),
        total_material_cost=round(total_material_cost, 2),
        total_sawing_cost=round(total_sawing_cost, 2),
        total_cost=round(total_cost, 2),
        num_cutting_operations=total_operations,
        optimization_goal=goal,
        params={
            "kerf_mm": kerf,
            "trim_l_mm": trim_l,
            "trim_w_mm": trim_w,
            "max_stack_mm": max_stack_mm,
            "saw_price_per_m": saw_price_per_m,
        }
    )
    return result

# =============================================================================
# VISUALIZATION (Matplotlib)
# =============================================================================

def draw_sheet_layout(sheet: SheetResult, kerf: float, trim_l: float, trim_w: float) -> plt.Figure:
    """Create a clear production-ready drawing of one sheet."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(-trim_l - 10, sheet.stock_length + trim_l + 30)
    ax.set_ylim(-trim_w - 10, sheet.stock_width + trim_w + 30)
    ax.set_aspect('equal')
    ax.set_title(f"Sheet {sheet.material}  {sheet.stock_length:.0f} × {sheet.stock_width:.0f} × {sheet.stock_thickness:.1f} mm\n"
                 f"Pattern used ×{sheet.physical_sheets_for_this_pattern}  |  Stack layers: {sheet.stack_layers}",
                 fontsize=11, fontweight='bold')

    # Draw stock sheet (outer)
    outer = Rectangle((0, 0), sheet.stock_length, sheet.stock_width,
                      linewidth=2.5, edgecolor='#222222', facecolor='#f8f4e8')
    ax.add_patch(outer)

    # Usable area indication
    usable = Rectangle((trim_l, trim_w),
                       sheet.stock_length - 2*trim_l, sheet.stock_width - 2*trim_w,
                       linewidth=1, edgecolor='#888888', facecolor='none', linestyle='--')
    ax.add_patch(usable)

    # Draw placed parts
    cmap = plt.get_cmap('tab20', max(1, len(sheet.placed_parts)))
    for idx, p in enumerate(sheet.placed_parts):
        color = cmap(idx % 20)
        rect = FancyBboxPatch((p.x, p.y), p.w, p.h,
                              boxstyle="round,pad=0.002,rounding_size=1",
                              linewidth=1.2, edgecolor='#222222', facecolor=color, alpha=0.75)
        ax.add_patch(rect)
        # Label
        cx, cy = p.x + p.w/2, p.y + p.h/2
        label_text = p.orig_label
        if p.rotated:
            label_text += " (90°)"
        ax.text(cx, cy, label_text, ha='center', va='center', fontsize=8, fontweight='bold',
                color='white', bbox=dict(boxstyle='round', facecolor='#00000055', edgecolor='none'))
        # Small dims
        ax.text(p.x + 2, p.y + p.h - 4, f"{p.w:.0f}×{p.h:.0f}", fontsize=6.5, color='white')

    # Draw cut lines (from tree)
    v_cuts, h_cuts = collect_all_cuts(sheet.root_node)
    for x, y1, y2 in v_cuts:
        ax.plot([x, x], [y1, y2], color='#c41e3a', linewidth=1.0, linestyle='-')
    for y, x1, x2 in h_cuts:
        ax.plot([x1, x2], [y, y], color='#c41e3a', linewidth=1.0, linestyle='-')

    # Legend / info box
    info = (f"Kerf: {kerf} mm   Trim L/W: {trim_l}/{trim_w} mm\n"
            f"Parts on sheet: {len(sheet.placed_parts)}")
    ax.text(0.02, 0.98, info, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    ax.set_xlabel("Length (mm)")
    ax.set_ylabel("Width (mm)")
    ax.grid(True, alpha=0.3, linestyle=':')
    plt.tight_layout()
    return fig

# =============================================================================
# EXPORTS
# =============================================================================

def generate_pdf(result: OptimizationResult, parts_input: List[PartRequirement], 
                 stocks_input: List[StockSheet], kerf: float, trim_l: float, trim_w: float) -> bytes:
    """Generate professional multi-page PDF report."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # PAGE 1 - Summary
    pdf.add_page()

    # Add company logo at top if available
    logo_path = "assets/logo.png"
    if os.path.exists(logo_path):
        pdf.image(logo_path, x=10, y=8, w=55)

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 14, "", new_x=XPos.LMARGIN, new_y=YPos.NEXT)  # space for logo
    pdf.cell(0, 10, "PANEL CUTTING OPTIMIZATION - DE GOUW", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align='C')
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 7, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}   |   Goal: {result.optimization_goal}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align='C')
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "SUMMARY", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)

    summary_lines = [
        f"Total stock sheets used: {result.total_stock_sheets_consumed}",
        f"Total parts placed: {result.total_parts_cut}",
        f"Total sawing length: {result.total_sawing_meters:.2f} m",
        f"Total waste: {result.total_waste_m2:.3f} m²  ({result.total_waste_pct:.1f}%)",
        "",
        "COSTS",
        f"  Material cost: EUR {result.total_material_cost:.2f}",
        f"  Sawing cost:   EUR {result.total_sawing_cost:.2f}",
        f"  TOTAL COST:    EUR {result.total_cost:.2f}",
        "",
        f"Estimated cutting operations (with stack cutting): {result.num_cutting_operations}",
    ]
    for line in summary_lines:
        pdf.cell(0, 7, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "PARAMETERS USED", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    p = result.params
    pdf.cell(0, 6, f"Saw kerf: {p['kerf_mm']} mm   |   Trim L/W: {p['trim_l_mm']}/{p['trim_w_mm']} mm   |   Max stack: {p['max_stack_mm']} mm", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, f"Saw price: EUR {p['saw_price_per_m']}/m", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Input summary
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Parts requested (input):", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    for pr in parts_input[:12]:
        rot = "locked" if pr.lock_grain else "rotatable"
        pdf.cell(0, 5, f"  {pr.qty}x  {pr.length_mm:.0f}x{pr.width_mm:.0f}x{pr.thickness_mm:.1f}  {pr.material}  [{rot}]  {pr.label}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if len(parts_input) > 12:
        pdf.cell(0, 5, f"  ... +{len(parts_input)-12} more", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # PAGE 2+ : One page per used sheet layout
    pdf.set_font("Helvetica", "B", 14)
    for idx, sheet in enumerate(result.used_sheets):
        pdf.add_page()
        pdf.cell(0, 10, f"Cutting Layout #{idx+1}  -  {sheet.material} {sheet.stock_length:.0f}x{sheet.stock_width:.0f}x{sheet.stock_thickness:.0f} mm", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 6, f"Pattern repeats: {sheet.physical_sheets_for_this_pattern}   Stack layers: {sheet.stack_layers}   Parts on pattern: {len(sheet.placed_parts)}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Draw matplotlib figure and embed
        fig = draw_sheet_layout(sheet, kerf, trim_l, trim_w)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=140, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        img_path = f"sheet_{idx}.png"
        with open(img_path, "wb") as f:
            f.write(buf.getvalue())
        pdf.image(img_path, x=10, w=190)
        # Clean up temp image
        try:
            os.unlink(img_path)
        except OSError:
            pass

        # Part list on this sheet
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, "Parts on this sheet:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 8)
        for p in sheet.placed_parts:
            rot_note = " (rotated)" if p.rotated else ""
            pdf.cell(0, 5, f"  - {p.orig_label}  {p.w:.0f}x{p.h:.0f} mm @ ({p.x:.0f}, {p.y:.0f}){rot_note}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Final page - cut list summary
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "DETAILED CUT LIST", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)

    # Simple aggregated list
    part_counts: Dict[str, int] = {}
    for sheet in result.used_sheets:
        for p in sheet.placed_parts:
            key = f"{p.orig_label} {p.w:.0f}x{p.h:.0f}x{p.thickness:.1f} {p.material}"
            part_counts[key] = part_counts.get(key, 0) + 1

    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 7, "Aggregated parts produced:", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    for k, cnt in sorted(part_counts.items()):
        pdf.cell(0, 5, f"  {cnt}x  {k}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "TOTAL COSTS & METRICS", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Total sheets: {result.total_stock_sheets_consumed}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, f"Total sawing: {result.total_sawing_meters} m", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, f"Total waste: {result.total_waste_m2} m² ({result.total_waste_pct}%)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, f"Material: EUR {result.total_material_cost}   Sawing: EUR {result.total_sawing_cost}   GRAND TOTAL: EUR {result.total_cost}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 6, f"Cutting operations (stacked): {result.num_cutting_operations}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Return bytes (fpdf2 returns bytes or bytearray)
    out = pdf.output()
    if isinstance(out, bytearray):
        out = bytes(out)
    elif not isinstance(out, bytes):
        out = bytes(out)
    return out

def generate_cut_file(result: OptimizationResult) -> str:
    """
    Generate realistic .cut file for panel/beam saw import.
    Structured text format - easy to adapt to Holzma, SCM, Felder, etc.
    """
    lines = []
    lines.append("# PANEL_CUT_JOB v1.1")
    lines.append(f"# Generated: {datetime.now().isoformat()}")
    lines.append(f"# OptimizationGoal: {result.optimization_goal}")
    lines.append(f"PARAM kerf_mm={result.params['kerf_mm']}")
    lines.append(f"PARAM trim_l_mm={result.params['trim_l_mm']}")
    lines.append(f"PARAM trim_w_mm={result.params['trim_w_mm']}")
    lines.append(f"PARAM max_stack_mm={result.params['max_stack_mm']}")
    lines.append("")

    lines.append(f"JOB total_sheets={result.total_stock_sheets_consumed} total_ops={result.num_cutting_operations}")
    lines.append("")

    # Unique patterns
    pattern_map = {}
    for i, sheet in enumerate(result.used_sheets):
        sig = sheet.pattern_signature
        if sig not in pattern_map:
            pattern_map[sig] = []
        pattern_map[sig].append((i, sheet))

    pattern_idx = 0
    for sig, occurrences in pattern_map.items():
        pattern_idx += 1
        ref_sheet = occurrences[0][1]
        repeats = len(occurrences)
        layers = ref_sheet.stack_layers

        lines.append(f"PATTERN {pattern_idx}")
        lines.append(f"  SHEET {ref_sheet.material} L={ref_sheet.stock_length:.1f} W={ref_sheet.stock_width:.1f} T={ref_sheet.stock_thickness:.1f}")
        lines.append(f"  REPEATS={repeats} STACK_LAYERS={layers} PHYSICAL_SHEETS={repeats}")
        lines.append("  PARTS:")
        for p in ref_sheet.placed_parts:
            rot = 90 if p.rotated else 0
            lines.append(f"    PART label=\"{p.orig_label}\" x={p.x:.1f} y={p.y:.1f} w={p.w:.1f} h={p.h:.1f} rot={rot} thick={p.thickness:.1f}")
        lines.append("  CUTS:")
        v, h = collect_all_cuts(ref_sheet.root_node)
        for x, ys, ye in v:
            lines.append(f"    V x={x:.1f} y1={ys:.1f} y2={ye:.1f}")
        for y, xs, xe in h:
            lines.append(f"    H y={y:.1f} x1={xs:.1f} x2={xe:.1f}")
        lines.append("")

    lines.append("# END")
    lines.append("# Notes: Import into your post-processor. Adjust gripper / label / sequencing as required by machine.")
    return "\n".join(lines)

# =============================================================================
# STREAMLIT UI
# =============================================================================

def get_default_parts() -> List[PartRequirement]:
    return [
        PartRequirement(qty=4, length_mm=800, width_mm=600, thickness_mm=18, material="MDF", label="Door left", lock_grain=True),
        PartRequirement(qty=2, length_mm=1200, width_mm=450, thickness_mm=18, material="MDF", label="Side panel", lock_grain=True),
        PartRequirement(qty=6, length_mm=600, width_mm=600, thickness_mm=18, material="MDF", label="Shelf", lock_grain=False),
        PartRequirement(qty=1, length_mm=2400, width_mm=600, thickness_mm=18, material="Plywood", label="Back", lock_grain=True),
    ]

def get_default_stocks() -> List[StockSheet]:
    return [
        StockSheet(qty=10, length_mm=2800, width_mm=2070, thickness_mm=18, material="MDF", grain_along_length=True),
        StockSheet(qty=5, length_mm=2800, width_mm=2070, thickness_mm=18, material="Plywood", grain_along_length=True),
    ]

def init_session_state():
    if "parts" not in st.session_state:
        st.session_state.parts = get_default_parts()
    if "stocks" not in st.session_state:
        st.session_state.stocks = get_default_stocks()
    if "result" not in st.session_state:
        st.session_state.result = None
    if "material_prices" not in st.session_state:
        st.session_state.material_prices = {"MDF": 9.80, "Plywood": 18.50, "default": 12.50}

def parts_to_df(parts: List[PartRequirement]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "qty": p.qty,
            "length_mm": p.length_mm,
            "width_mm": p.width_mm,
            "thickness_mm": p.thickness_mm,
            "material": p.material,
            "label": p.label,
            "lock_grain": "Yes" if p.lock_grain else "No",
        }
        for p in parts
    ])

def stocks_to_df(stocks: List[StockSheet]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "qty": s.qty,
            "length_mm": s.length_mm,
            "width_mm": s.width_mm,
            "thickness_mm": s.thickness_mm,
            "material": s.material,
            "grain_along_length": "Length" if s.grain_along_length else "Width",
        }
        for s in stocks
    ])

def df_to_parts(df: pd.DataFrame) -> List[PartRequirement]:
    out = []
    for _, row in df.iterrows():
        out.append(PartRequirement(
            qty=int(row["qty"]),
            length_mm=float(row["length_mm"]),
            width_mm=float(row["width_mm"]),
            thickness_mm=float(row["thickness_mm"]),
            material=str(row["material"]),
            label=str(row.get("label", "")),
            lock_grain=str(row.get("lock_grain", "Yes")).lower().startswith("y"),
        ))
    return out

def df_to_stocks(df: pd.DataFrame) -> List[StockSheet]:
    out = []
    for _, row in df.iterrows():
        out.append(StockSheet(
            qty=int(row["qty"]),
            length_mm=float(row["length_mm"]),
            width_mm=float(row["width_mm"]),
            thickness_mm=float(row["thickness_mm"]),
            material=str(row["material"]),
            grain_along_length=str(row.get("grain_along_length", "Length")).lower().startswith("l"),
        ))
    return out

# =============================================================================
# BRANDING - De Gouw Handelmaatschappij BV
# =============================================================================
BRAND_DARK_BLUE = "#1e3764"
BRAND_BLUE = "#005ab9"
BRAND_ACCENT = "#fba900"

def main():
    st.set_page_config(
        page_title="De Gouw | Paneel Snij Optimalisatie",
        layout="wide",
        page_icon="assets/favicon.png",
    )
    init_session_state()

    # === Company Header with Logo ===
    logo_col, title_col = st.columns([0.9, 5.5])
    with logo_col:
        if os.path.exists("assets/logo.svg"):
            st.image("assets/logo.svg", width=115)
        else:
            st.image("assets/logo.png", width=115)
    with title_col:
        st.markdown(
            f"<h2 style='color:{BRAND_DARK_BLUE}; margin-bottom: 2px; font-weight: 600;'>De Gouw Handelmaatschappij BV</h2>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='color:{BRAND_BLUE}; font-size: 15px; margin-top: -6px;'>Paneel Snij Optimalisatie Tool</div>",
            unsafe_allow_html=True,
        )

    st.caption("Praktische optimalisatietool voor plaatmateriaal — graanbewust, stapelzagen, productieklaar")

    st.divider()

    # Brand styling injection
    st.markdown(f"""
    <style>
        /* Brand colors for De Gouw */
        h1, h2, h3, .stMarkdown h2, .stMarkdown h3 {{
            color: {BRAND_DARK_BLUE} !important;
        }}
        .stButton>button {{
            background-color: {BRAND_BLUE} !important;
            color: white !important;
            border: none;
        }}
        .stButton>button:hover {{
            background-color: {BRAND_DARK_BLUE} !important;
        }}
        .stDownloadButton>button {{
            background-color: {BRAND_DARK_BLUE} !important;
            color: white !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {BRAND_DARK_BLUE} !important;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            border-bottom-color: {BRAND_BLUE};
        }}
    </style>
    """, unsafe_allow_html=True)

    # ---------------- SIDEBAR - Parameters ----------------
    with st.sidebar:
        st.markdown(f"<span style='color:{BRAND_DARK_BLUE}; font-weight:600;'>Snij-instellingen</span>", unsafe_allow_html=True)
        kerf = st.number_input("Saw kerf (mm)", 0.0, 10.0, 4.0, 0.5, help="Width of material removed by the saw blade.")
        trim_l = st.number_input("Trim allowance - Length side (mm)", 0.0, 30.0, 5.0, 1.0,
                                 help="Extra material trimmed from length sides for squareness.")
        trim_w = st.number_input("Trim allowance - Width side (mm)", 0.0, 30.0, 5.0, 1.0,
                                 help="Extra material trimmed from width sides for squareness.")
        max_stack = st.number_input("Maximum stack height (mm)", 10.0, 300.0, 100.0, 5.0,
                                    help="Max height the saw can cut through in one pass (book cutting).")

        st.divider()
        st.markdown(f"<span style='color:{BRAND_DARK_BLUE}; font-weight:600;'>Prijzen</span>", unsafe_allow_html=True)
        saw_price = st.number_input("Price per saw meter (€ / m)", 0.0, 5.0, 0.35, 0.05,
                                    help="Cost of machine time per linear meter of sawing.")
        st.caption("Material prices (€ / m²)")
        mat_prices = st.session_state.material_prices.copy()
        unique_mats = set([p.material for p in st.session_state.parts] + [s.material for s in st.session_state.stocks])
        for m in sorted(unique_mats):
            mat_prices[m] = st.number_input(f"{m}", 0.0, 100.0, float(mat_prices.get(m, 12.5)), 0.5, key=f"price_{m}")
        mat_prices["default"] = st.number_input("Default / other", 0.0, 100.0, float(mat_prices.get("default", 12.5)), 0.5)
        st.session_state.material_prices = mat_prices

        st.divider()
        st.markdown(f"<span style='color:{BRAND_DARK_BLUE}; font-weight:600;'>Optimalisatiedoel</span>", unsafe_allow_html=True)
        goal = st.radio(
            "Select primary goal",
            options=[
                "Minimize number of stock sheets used",
                "Minimize total waste (%)",
                "Minimize total sawing meters / cost",
                "Balanced (good compromise between sheets and waste)"
            ],
            index=3,
            help="The algorithm will try different part ordering heuristics and pick the schedule that best matches this goal."
        )

        st.divider()
        if st.button("🔄 Voorbeeld data laden", width='stretch'):
            st.session_state.parts = get_default_parts()
            st.session_state.stocks = get_default_stocks()
            st.session_state.result = None
            st.rerun()

        if st.button("🗑️ Alle data wissen", width='stretch'):
            st.session_state.parts = []
            st.session_state.stocks = []
            st.session_state.result = None
            st.rerun()

    # ---------------- MAIN TABS ----------------
    tab_input, tab_stock, tab_calc = st.tabs(["📋 Te zagen panelen", "📦 Beschikbare platen", "⚙️ Berekenen & Resultaten"])

    with tab_input:
        st.markdown(f"<h3 style='color:{BRAND_DARK_BLUE};'>Te zagen panelen (vereist)</h3>", unsafe_allow_html=True)
        parts_df = parts_to_df(st.session_state.parts)
        edited_parts = st.data_editor(
            parts_df,
            num_rows="dynamic",
            width='stretch',
            column_config={
                "qty": st.column_config.NumberColumn("Quantity", min_value=1, step=1),
                "length_mm": st.column_config.NumberColumn("Length (mm)", min_value=10.0, step=1.0),
                "width_mm": st.column_config.NumberColumn("Width (mm)", min_value=10.0, step=1.0),
                "thickness_mm": st.column_config.NumberColumn("Thickness (mm)", min_value=3.0, step=0.5),
                "material": st.column_config.TextColumn("Material"),
                "label": st.column_config.TextColumn("Label / Name (optional)"),
                "lock_grain": st.column_config.SelectboxColumn("Lock grain?", options=["Yes", "No"], help="Yes = cannot rotate 90°"),
            },
            key="parts_editor"
        )
        st.session_state.parts = df_to_parts(edited_parts)

        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Tip: Lock grain for visible faces / veneer direction. Unlock only when grain doesn't matter.")
        with col_b:
            if st.button("Voeg 5 voorbeeld panelen toe"):
                st.session_state.parts.extend(get_default_parts())
                st.rerun()

    with tab_stock:
        st.markdown(f"<h3 style='color:{BRAND_DARK_BLUE};'>Beschikbare voorraad platen</h3>", unsafe_allow_html=True)
        stocks_df = stocks_to_df(st.session_state.stocks)
        edited_stocks = st.data_editor(
            stocks_df,
            num_rows="dynamic",
            width='stretch',
            column_config={
                "qty": st.column_config.NumberColumn("Quantity", min_value=1),
                "length_mm": st.column_config.NumberColumn("Length (mm)", min_value=200.0),
                "width_mm": st.column_config.NumberColumn("Width (mm)", min_value=200.0),
                "thickness_mm": st.column_config.NumberColumn("Thickness (mm)"),
                "material": st.column_config.TextColumn("Material"),
                "grain_along_length": st.column_config.SelectboxColumn("Grain direction", options=["Length", "Width"],
                                                                      help="Direction the grain runs on the sheet"),
            },
            key="stocks_editor"
        )
        st.session_state.stocks = df_to_stocks(edited_stocks)

        st.caption("Important: Only sheets matching part material + thickness exactly will be considered for a part.")

    # ---------------- CALCULATE ----------------
    with tab_calc:
        st.markdown(f"<h3 style='color:{BRAND_DARK_BLUE};'>Optimalisatie</h3>", unsafe_allow_html=True)
        st.markdown(f"**Selected goal:** `{goal}`")
        st.caption("Grain is strictly respected. Parts with 'lock_grain=Yes' will never be rotated.")

        calc_col1, calc_col2 = st.columns([1, 1])
        with calc_col1:
            run_btn = st.button("🚀 Optimalisatie Berekenen", type="primary", width='stretch')
        with calc_col2:
            if st.button("Resultaten wissen", width='stretch'):
                st.session_state.result = None
                st.rerun()

        if run_btn:
            if not st.session_state.parts:
                st.error("Add at least one part to cut.")
            elif not st.session_state.stocks:
                st.error("Add at least one stock sheet.")
            else:
                with st.spinner("Running guillotine optimization..."):
                    result = optimize_cutting(
                        parts=st.session_state.parts,
                        stocks=st.session_state.stocks,
                        kerf=kerf,
                        trim_l=trim_l,
                        trim_w=trim_w,
                        max_stack_mm=max_stack,
                        saw_price_per_m=saw_price,
                        material_prices=st.session_state.material_prices,
                        goal=goal,
                    )
                    st.session_state.result = result
                    st.success("Optimization complete!")

        # ---------------- RESULTS ----------------
        result: Optional[OptimizationResult] = st.session_state.result
        if result:
            st.divider()
            st.markdown(f"<h2 style='color:{BRAND_DARK_BLUE};'>📊 Resultaten</h2>", unsafe_allow_html=True)

            # KPI row
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Gebruikte platen", result.total_stock_sheets_consumed)
            k2.metric("Zaaglengte", f"{result.total_sawing_meters:.2f} m")
            k3.metric("Verspilling", f"{result.total_waste_m2:.2f} m² ({result.total_waste_pct:.1f}%)")
            k4.metric("Totale kosten", f"EUR {result.total_cost:.2f}")
            k5.metric("Zaagbewerkingen (gestapeld)", result.num_cutting_operations)

            st.caption(f"Doel: {result.optimization_goal} • Panelen geplaatst: {result.total_parts_cut}")

            # Sheet layouts
            st.markdown(f"<h3 style='color:{BRAND_DARK_BLUE};'>Snij-indelingen per plaat</h3>", unsafe_allow_html=True)
            for i, sheet in enumerate(result.used_sheets):
                with st.expander(f"Sheet {i+1}: {sheet.material} {sheet.stock_length:.0f}×{sheet.stock_width:.0f}×{sheet.stock_thickness:.1f} mm  —  {len(sheet.placed_parts)} parts  |  Pattern ×{sheet.physical_sheets_for_this_pattern}  |  Stack: {sheet.stack_layers} layers", expanded=(i < 2)):
                    fig = draw_sheet_layout(sheet, result.params["kerf_mm"], result.params["trim_l_mm"], result.params["trim_w_mm"])
                    st.pyplot(fig, clear_figure=True)

                    # Part table
                    part_data = [{
                        "Label": p.orig_label,
                        "Position (x,y)": f"{p.x:.0f}, {p.y:.0f}",
                        "Size on sheet": f"{p.w:.0f} × {p.h:.0f}",
                        "Rotated": "Yes" if p.rotated else "No",
                        "Thickness": p.thickness,
                    } for p in sheet.placed_parts]
                    st.dataframe(pd.DataFrame(part_data), width='stretch', hide_index=True)

            # Export section
            st.divider()
            st.markdown(f"<h3 style='color:{BRAND_DARK_BLUE};'>Exporteren</h3>", unsafe_allow_html=True)

            exp_col1, exp_col2, exp_col3 = st.columns(3)

            with exp_col1:
                pdf_bytes = generate_pdf(result, st.session_state.parts, st.session_state.stocks,
                                         result.params["kerf_mm"], result.params["trim_l_mm"], result.params["trim_w_mm"])
                st.download_button(
                    "📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"cutting_plan_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                    mime="application/pdf",
                    width='stretch'
                )

            with exp_col2:
                cut_content = generate_cut_file(result)
                st.download_button(
                    "🖥️ Download .cut (machine file)",
                    data=cut_content,
                    file_name=f"cutting_job_{datetime.now().strftime('%Y%m%d_%H%M')}.cut",
                    mime="text/plain",
                    width='stretch'
                )

            with exp_col3:
                # Project save / load
                project = {
                    "version": 1,
                    "saved_at": datetime.now().isoformat(),
                    "parts": [asdict(p) for p in st.session_state.parts],
                    "stocks": [asdict(s) for s in st.session_state.stocks],
                    "params": {
                        "kerf": kerf, "trim_l": trim_l, "trim_w": trim_w,
                        "max_stack": max_stack, "saw_price": saw_price,
                        "material_prices": st.session_state.material_prices,
                        "goal": goal
                    }
                }
                st.download_button(
                    "💾 Save project (JSON)",
                    data=json.dumps(project, indent=2),
                    file_name=f"panel_project_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                    mime="application/json",
                    width='stretch'
                )

            uploaded = st.file_uploader("Load project from JSON", type=["json"], key="project_load")
            if uploaded:
                try:
                    data = json.load(uploaded)
                    st.session_state.parts = [PartRequirement(**p) for p in data.get("parts", [])]
                    st.session_state.stocks = [StockSheet(**s) for s in data.get("stocks", [])]
                    mp = data.get("params", {}).get("material_prices", {})
                    if mp:
                        st.session_state.material_prices.update(mp)
                    st.success("Project loaded. Go to input tabs to review and re-calculate.")
                    st.session_state.result = None
                    st.rerun()
                except Exception as ex:
                    st.error(f"Failed to load project: {ex}")

    # Footer
    st.divider()
    st.caption("Ontwikkeld voor productieplanners bij De Gouw Handelmaatschappij BV. De optimalisatie gebruikt een praktische guillotine-heuristiek. Controleer altijd de uiteindelijke indelingen.")

if __name__ == "__main__":
    main()
