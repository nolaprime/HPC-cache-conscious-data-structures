"""
tests.py
--------
Lightweight correctness checks for the two data-locality demonstrations.
Run with: python3 tests.py
These are not performance tests -- they verify that the "optimized" and
"unoptimized" layouts in each demo compute identical results, which is a
precondition for any speedup measurement to be meaningful.
"""

from data_structures import LinkedList, ContiguousArray
from particle_layout import make_aos, kinetic_energy_aos, ParticlesSoA, kinetic_energy_soa
import numpy as np


def test_linked_list_basic_operations():
    ll = LinkedList([1, 2, 3, 4, 5])
    assert len(ll) == 5
    assert ll.traverse() == 15
    assert ll.contains(3) is True
    assert ll.contains(99) is False
    ll.append(6)
    assert len(ll) == 6
    assert ll.traverse() == 21
    print("PASS: LinkedList basic operations")


def test_contiguous_array_basic_operations():
    arr = ContiguousArray([1, 2, 3, 4, 5])
    assert len(arr) == 5
    assert arr.traverse() == 15
    assert arr.contains(3) is True
    assert arr.contains(99) is False
    arr.append(6)
    assert len(arr) == 6
    assert arr.traverse() == 21
    print("PASS: ContiguousArray basic operations")


def test_linked_list_and_array_agree():
    values = list(range(1000))
    ll = LinkedList(values)
    arr = ContiguousArray(values)
    assert ll.traverse() == arr.traverse() == sum(values)
    for target in (0, 500, 999, -1, 1000):
        assert ll.contains(target) == arr.contains(target)
    print("PASS: LinkedList and ContiguousArray agree on results")


def test_aos_and_soa_agree():
    rng = np.random.default_rng(seed=7)
    particles = make_aos(2000, rng)
    soa = ParticlesSoA.from_aos(particles)
    ke_aos = kinetic_energy_aos(particles)
    ke_soa = kinetic_energy_soa(soa)
    rel_err = abs(ke_aos - ke_soa) / ke_aos
    assert rel_err < 1e-9, f"relative error too large: {rel_err}"
    print(f"PASS: AoS and SoA agree (KE_AoS={ke_aos:.6f}, KE_SoA={ke_soa:.6f})")


if __name__ == "__main__":
    test_linked_list_basic_operations()
    test_contiguous_array_basic_operations()
    test_linked_list_and_array_agree()
    test_aos_and_soa_agree()
    print("\nAll tests passed.")
