"""0/1 Knapsack Dynamic Programming for optimal courier box/vehicle loading (Phase 2)."""

from __future__ import annotations

from typing import List, Sequence

from src.models import KnapsackResult, Parcel


def knapsack_01_dp(
    parcels: Sequence[Parcel],
    capacity: int,
    keep_table: bool = True,
) -> KnapsackResult:
    """Solve 0/1 Knapsack using bottom-up 2D Dynamic Programming.

    Time Complexity:  O(n * W), where n = len(parcels), W = capacity.
    Space Complexity: O(n * W) when keep_table=True (stores full DP table for inspection).

    Transition:
        dp[i][w] = max(dp[i-1][w], value[i-1] + dp[i-1][w - weight[i-1]])
                   if weight[i-1] <= w else dp[i-1][w]
    """
    if capacity < 0:
        raise ValueError(f"Vehicle capacity must be non-negative, got {capacity}")

    n = len(parcels)
    dp: List[List[int]] = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        parcel = parcels[i - 1]
        w_i = parcel.weight
        v_i = parcel.value
        prev_row = dp[i - 1]
        curr_row = dp[i]

        for w in range(capacity + 1):
            exclude_val = prev_row[w]
            if w_i <= w:
                include_val = v_i + prev_row[w - w_i]
                curr_row[w] = include_val if include_val > exclude_val else exclude_val
            else:
                curr_row[w] = exclude_val

    # Backtrack from dp[n][capacity] to determine selected and excluded parcels
    selected_indices = set()
    trace_steps: List[str] = []
    rem_w = capacity

    for i in range(n, 0, -1):
        parcel = parcels[i - 1]
        if dp[i][rem_w] != dp[i - 1][rem_w]:
            selected_indices.add(i - 1)
            trace_steps.append(
                f"Include {parcel.parcel_id} (dest={parcel.destination}, w={parcel.weight}kg, "
                f"val={parcel.value}): dp[{i}][{rem_w}]={dp[i][rem_w]} > dp[{i-1}][{rem_w}]={dp[i-1][rem_w]} "
                f"-> remaining capacity {rem_w - parcel.weight}kg"
            )
            rem_w -= parcel.weight
        else:
            reason = "too heavy" if parcel.weight > rem_w else "lower/equal optimal value"
            trace_steps.append(
                f"Exclude {parcel.parcel_id} (dest={parcel.destination}, w={parcel.weight}kg, "
                f"val={parcel.value}): dp[{i}][{rem_w}]==dp[{i-1}][{rem_w}]={dp[i][rem_w]} ({reason})"
            )

    trace_steps.reverse()
    selected = [p for idx, p in enumerate(parcels) if idx in selected_indices]
    excluded = [p for idx, p in enumerate(parcels) if idx not in selected_indices]
    total_weight = sum(p.weight for p in selected)
    total_value = dp[n][capacity]

    return KnapsackResult(
        selected_parcels=selected,
        excluded_parcels=excluded,
        total_value=total_value,
        total_weight=total_weight,
        capacity=capacity,
        dp_table=dp if keep_table else None,
        trace_steps=trace_steps,
    )


def knapsack_01_space_optimized(parcels: Sequence[Parcel], capacity: int) -> KnapsackResult:
    """Space-optimized O(W) 1D Dynamic Programming solver for 0/1 Knapsack.

    Iterates capacity backwards (W down to w_i) so each parcel is considered at most once,
    while tracking chosen parcel indices with an integer bitmask per capacity slot.
    """
    if capacity < 0:
        raise ValueError(f"Vehicle capacity must be non-negative, got {capacity}")

    dp = [0] * (capacity + 1)
    masks = [0] * (capacity + 1)

    for idx, parcel in enumerate(parcels):
        w_i = parcel.weight
        v_i = parcel.value
        if w_i > capacity:
            continue
        bit = 1 << idx
        for w in range(capacity, w_i - 1, -1):
            candidate = dp[w - w_i] + v_i
            if candidate > dp[w]:
                dp[w] = candidate
                masks[w] = masks[w - w_i] | bit

    chosen_mask = masks[capacity]
    selected: List[Parcel] = []
    excluded: List[Parcel] = []
    for idx, parcel in enumerate(parcels):
        if chosen_mask & (1 << idx):
            selected.append(parcel)
        else:
            excluded.append(parcel)

    return KnapsackResult(
        selected_parcels=selected,
        excluded_parcels=excluded,
        total_value=dp[capacity],
        total_weight=sum(p.weight for p in selected),
        capacity=capacity,
        dp_table=None,
        trace_steps=[],
    )


def format_dp_table(dp_table: List[List[int]], parcels: Sequence[Parcel], max_cols: int = 30) -> str:
    """Format the 2D Knapsack DP table as a readable ASCII matrix."""
    if not dp_table:
        return "(DP table not retained)"

    num_cols = len(dp_table[0])
    if num_cols - 1 > max_cols:
        return (
            f"(DP table has {len(dp_table)} rows x {num_cols} cols; "
            f"display truncated when capacity > {max_cols}. Final optimum = {dp_table[-1][-1]})"
        )

    header_cells = ["Item \\ Cap"] + [f"{w:>3}" for w in range(num_cols)]
    lines = [" ".join(header_cells), "-" * (10 + 4 * num_cols)]
    for i, row in enumerate(dp_table):
        label = "0 (none)" if i == 0 else f"{parcels[i - 1].parcel_id:<8}"
        row_str = f"{label:<10} " + " ".join(f"{val:>3}" for val in row)
        lines.append(row_str)
    return "\n".join(lines)
