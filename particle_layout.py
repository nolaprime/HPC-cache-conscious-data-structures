"""
particle_layout.py
-------------------
Second, higher-impact demonstration of the same optimization technique
(data-locality-aware layout), modeled on the "data type / memory layout"
fixes reported in the empirical study -- e.g. GROMACS-85c36b9, which
shrank a per-element struct from a 16-byte float3 to a 4-byte float and
measured a 1.25x-1.4x speedup by improving memory density and locality.

We simulate a tiny "physics kernel" that computes the total kinetic
energy of N particles, each with a mass and a 3D velocity (vx, vy, vz).
Two memory layouts are compared:

    1. Array of Structures (AoS): one Python object per particle,
       stored in a Python list. This mirrors how most object-oriented
       code naturally represents "a list of things." Each field access
       means: follow a pointer to the object, then read an attribute --
       two levels of indirection, and objects for different particles
       are scattered across the heap.

    2. Structure of Arrays (SoA): one NumPy array per *field*
       (mass[], vx[], vy[], vz[]), each a single contiguous, densely
       packed, homogeneous block of memory. The kinetic-energy
       computation becomes a vectorized NumPy expression that operates
       on contiguous memory using SIMD instructions under the hood --
       directly analogous to the vectorization / contiguous-storage
       techniques the empirical study associates with HPC locality
       fixes.

Both layouts compute the exact same physical quantity:
    KE = sum( 0.5 * m_i * (vx_i^2 + vy_i^2 + vz_i^2) )
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class ParticleAoS:
    """One particle as a Python object (Array-of-Structures element)."""
    mass: float
    vx: float
    vy: float
    vz: float


def make_aos(n: int, rng: np.random.Generator) -> list[ParticleAoS]:
    """Build an Array-of-Structures particle list of size n."""
    masses = rng.uniform(0.5, 5.0, size=n)
    vel = rng.uniform(-10.0, 10.0, size=(n, 3))
    return [
        ParticleAoS(mass=float(masses[i]), vx=float(vel[i, 0]),
                    vy=float(vel[i, 1]), vz=float(vel[i, 2]))
        for i in range(n)
    ]


def kinetic_energy_aos(particles: list[ParticleAoS]) -> float:
    """Pure-Python loop over Python objects (pointer chasing + attribute
    lookups per particle, per field)."""
    total = 0.0
    for p in particles:
        total += 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz)
    return total


class ParticlesSoA:
    """Structure-of-Arrays particle set: each field is its own contiguous
    NumPy array."""

    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.mass = rng.uniform(0.5, 5.0, size=n)
        self.vx = rng.uniform(-10.0, 10.0, size=n)
        self.vy = rng.uniform(-10.0, 10.0, size=n)
        self.vz = rng.uniform(-10.0, 10.0, size=n)

    @classmethod
    def from_aos(cls, particles: list[ParticleAoS]) -> "ParticlesSoA":
        """Convert an AoS list into an SoA layout (used so both layouts
        benchmark the identical underlying data)."""
        obj = cls.__new__(cls)
        obj.mass = np.array([p.mass for p in particles])
        obj.vx = np.array([p.vx for p in particles])
        obj.vy = np.array([p.vy for p in particles])
        obj.vz = np.array([p.vz for p in particles])
        return obj


def kinetic_energy_soa(particles: ParticlesSoA) -> float:
    """Vectorized computation over contiguous NumPy arrays."""
    speed_sq = particles.vx**2 + particles.vy**2 + particles.vz**2
    return float(np.sum(0.5 * particles.mass * speed_sq))
