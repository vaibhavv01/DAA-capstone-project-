"""Sorting algorithms for parcel prioritization (Phase 2).

Implements Merge Sort (primary, stable O(n log n)), Quick Sort (average O(n log n)),
and Insertion Sort (O(n^2) baseline) from scratch without delegating to built-in sort().
"""

from __future__ import annotations

import random
from typing import Callable, List, Sequence, Tuple, TypeVar

from src.models import Parcel

T = TypeVar("T")


def _identity(item: T) -> T:
    return item


def parcel_priority_key(parcel: Parcel) -> Tuple[int, int, int, int, str]:
    """Composite prioritization key for courier dispatch.

    Order of precedence:
        1. Priority tier (1 = Critical before 2 = Express before 3 = Standard ...)
        2. Earlier delivery deadline (smaller hours first)
        3. Higher parcel value (negated so higher value comes first)
        4. Lighter weight (easier to pack when value/priority/deadline tie)
        5. Deterministic parcel_id tie-breaker
    """
    return (parcel.priority, parcel.deadline, -parcel.value, parcel.weight, parcel.parcel_id)


def merge_sort(
    items: Sequence[T],
    key: Callable[[T], object] | None = None,
    reverse: bool = False,
) -> List[T]:
    """Sort items using stable bottom-up/top-down Merge Sort in O(n log n) time.

    Stability is preserved by taking from the left half whenever keys are equal
    (``left_key <= right_key`` for ascending, ``left_key >= right_key`` for descending).
    """
    n = len(items)
    if n <= 1:
        return list(items)

    key_fn = key or _identity
    decorated = [(key_fn(item), item) for item in items]

    def _merge_sort(arr: List[Tuple[object, T]]) -> List[Tuple[object, T]]:
        if len(arr) <= 1:
            return arr
        mid = len(arr) // 2
        left = _merge_sort(arr[:mid])
        right = _merge_sort(arr[mid:])
        return _merge(left, right)

    def _merge(
        left: List[Tuple[object, T]],
        right: List[Tuple[object, T]],
    ) -> List[Tuple[object, T]]:
        merged: List[Tuple[object, T]] = []
        i = 0
        j = 0
        while i < len(left) and j < len(right):
            take_left = (left[i][0] >= right[j][0]) if reverse else (left[i][0] <= right[j][0])  # type: ignore[operator]
            if take_left:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
        if i < len(left):
            merged.extend(left[i:])
        if j < len(right):
            merged.extend(right[j:])
        return merged

    return [pair[1] for pair in _merge_sort(decorated)]


def quick_sort(
    items: Sequence[T],
    key: Callable[[T], object] | None = None,
    reverse: bool = False,
    seed: int = 42,
) -> List[T]:
    """Sort items using randomized 3-way iterative Quick Sort.

    3-way partitioning handles duplicate keys efficiently in O(n) on equal keys,
    and an explicit stack avoids recursion-depth overflow on large inputs.
    """
    n = len(items)
    if n <= 1:
        return list(items)

    key_fn = key or _identity
    arr = [(key_fn(item), item) for item in items]
    rng = random.Random(seed)
    stack: List[Tuple[int, int]] = [(0, n - 1)]

    while stack:
        low, high = stack.pop()
        if low >= high:
            continue

        pivot_idx = rng.randint(low, high)
        pivot_key = arr[pivot_idx][0]

        # Dutch National Flag 3-way partition around pivot_key
        lt = low
        i = low
        gt = high
        while i <= gt:
            curr_key = arr[i][0]
            if curr_key == pivot_key:
                i += 1
            else:
                goes_before = (curr_key > pivot_key) if reverse else (curr_key < pivot_key)  # type: ignore[operator]
                if goes_before:
                    arr[lt], arr[i] = arr[i], arr[lt]
                    lt += 1
                    i += 1
                else:
                    arr[i], arr[gt] = arr[gt], arr[i]
                    gt -= 1

        # Push larger sub-range first so smaller sub-range is processed next
        left_size = lt - 1 - low
        right_size = high - (gt + 1)
        if left_size > right_size:
            if low < lt - 1:
                stack.append((low, lt - 1))
            if gt + 1 < high:
                stack.append((gt + 1, high))
        else:
            if gt + 1 < high:
                stack.append((gt + 1, high))
            if low < lt - 1:
                stack.append((low, lt - 1))

    return [pair[1] for pair in arr]


def insertion_sort(
    items: Sequence[T],
    key: Callable[[T], object] | None = None,
    reverse: bool = False,
) -> List[T]:
    """Sort items using stable Insertion Sort in O(n^2) worst-case time."""
    n = len(items)
    if n <= 1:
        return list(items)

    key_fn = key or _identity
    arr = [(key_fn(item), item) for item in items]

    for i in range(1, n):
        current = arr[i]
        curr_key = current[0]
        j = i - 1
        while j >= 0:
            should_shift = (arr[j][0] < curr_key) if reverse else (arr[j][0] > curr_key)  # type: ignore[operator]
            if not should_shift:
                break
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = current

    return [pair[1] for pair in arr]


def prioritize_parcels(parcels: Sequence[Parcel], algorithm: str = "merge") -> List[Parcel]:
    """Prioritize parcels using the chosen sorting algorithm."""
    algo = algorithm.lower().strip()
    if algo == "merge":
        return merge_sort(parcels, key=parcel_priority_key)
    if algo == "quick":
        return quick_sort(parcels, key=parcel_priority_key)
    if algo == "insertion":
        return insertion_sort(parcels, key=parcel_priority_key)
    raise ValueError(f"Unsupported sorting algorithm '{algorithm}'. Choose 'merge', 'quick', or 'insertion'.")
