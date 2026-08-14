"""
data_structures.py
-------------------
Demonstrates the "cache-conscious / data-locality-aware data structure
design" optimization technique identified in:

    Azad, M. A. K., Iqbal, N., Hassan, F., & Roy, P. (2023). An empirical
    study of high performance computing (HPC) performance bugs. In
    Proceedings of the 20th IEEE/ACM International Conference on Mining
    Software Repositories (MSR 2023).

That study found that "locality enhancement" was the single largest
sub-category of performance fix (42 of 186 commits, ~22.6%), and that
replacing pointer-chasing containers with contiguous containers was a
recurring real-world fix pattern -- e.g. TileDB replacing std::forward_list
with std::vector to improve cache locality on read queries.

This module implements two data structures that hold the *same logical
information* (an ordered sequence of integers) but use two different memory
layouts:

    1. LinkedList  -- a classic singly linked list. Each element is a
       separately-allocated Node object. Traversal requires "pointer
       chasing": the CPU cannot know the address of node[i+1] until it has
       loaded node[i], so the hardware prefetcher cannot reliably hide
       memory latency and each hop is a likely cache miss on large inputs.

    2. ContiguousArray -- a thin wrapper around Python's built-in list
       (which itself stores a contiguous, resizable array of object
       pointers -- CPython's PyListObject). Sequential access walks a
       contiguous block of memory, which is friendly to hardware cache-line
       prefetching.

Both structures expose the same three operations so they can be benchmarked
head-to-head: append(), traverse(), and contains().
"""

from __future__ import annotations
from typing import Iterable, Optional


class _Node:
    """A single node in the linked list. Allocated individually on the
    heap, so consecutive nodes are NOT guaranteed to be adjacent in
    physical memory -- this is what causes poor spatial locality."""

    __slots__ = ("value", "next")

    def __init__(self, value: int, next_: "Optional[_Node]" = None) -> None:
        self.value = value
        self.next = next_


class LinkedList:
    """Singly linked list: O(1) append (tail-tracked), O(n) traversal,
    O(n) search. Represents the "pointer-chasing" / poor-locality design
    flagged as an anti-pattern in the empirical study (analogous to
    std::forward_list)."""

    def __init__(self, values: Iterable[int] = ()) -> None:
        self._head: Optional[_Node] = None
        self._tail: Optional[_Node] = None
        self._size = 0
        for v in values:
            self.append(v)

    def append(self, value: int) -> None:
        node = _Node(value)
        if self._tail is None:
            self._head = self._tail = node
        else:
            self._tail.next = node
            self._tail = node
        self._size += 1

    def traverse(self) -> int:
        """Walk every node once and return a checksum (sum of values).
        This is the operation that suffers most from pointer chasing."""
        total = 0
        node = self._head
        while node is not None:
            total += node.value
            node = node.next
        return total

    def contains(self, target: int) -> bool:
        node = self._head
        while node is not None:
            if node.value == target:
                return True
            node = node.next
        return False

    def __len__(self) -> int:
        return self._size


class ContiguousArray:
    """Array-backed sequence (thin wrapper around a Python list).
    Represents the "contiguous storage" design recommended by the
    empirical study (analogous to std::vector / std::array)."""

    def __init__(self, values: Iterable[int] = ()) -> None:
        self._data: list[int] = list(values)

    def append(self, value: int) -> None:
        self._data.append(value)

    def traverse(self) -> int:
        total = 0
        for v in self._data:
            total += v
        return total

    def contains(self, target: int) -> bool:
        return target in self._data

    def __len__(self) -> int:
        return len(self._data)
