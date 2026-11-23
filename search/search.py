"""Hospital resource allocation using uniform-cost search and A*."""

from __future__ import annotations

import heapq
import time
from itertools import product
from typing import Dict, Iterable, Optional, Tuple

from environment.models import State


def _is_waiting(pid: str, requirement: dict, state: State) -> bool:
    patient = state.patients.get(pid)
    return (
        patient is not None
        and requirement.get("waiting", True)
        and patient.status == "waiting"
    )


def _doctor_options(
    requirement: dict, state: State, pid: str
) -> Iterable[Tuple[str, int]]:
    occupied = {
        assignment["doctor"]
        for other, assignment in state.assignments.items()
        if other != pid and assignment.get("doctor")
    }
    specialty = requirement.get("specialty", "General")
    for doctor in state.doctors.values():
        already_assigned = (
            pid in state.assignments
            and state.assignments[pid].get("doctor") == doctor.id
        )
        if not doctor.available and not already_assigned:
            continue
        if doctor.id not in occupied:
            yield doctor.id, 0 if doctor.specialty == specialty else 20


def _bed_options(
    requirement: dict, state: State, pid: str
) -> Iterable[Tuple[Optional[str], int]]:
    bed_type = "ICU" if requirement.get("icu") else requirement.get("bed")
    if bed_type is None:
        yield None, 0
        return

    occupied = {
        assignment["bed"]
        for other, assignment in state.assignments.items()
        if other != pid and assignment.get("bed")
    }
    for bed in state.beds.values():
        already_assigned = (
            pid in state.assignments
            and state.assignments[pid].get("bed") == bed.id
        )
        if bed.type == bed_type and (bed.available or already_assigned):
            if bed.id not in occupied:
                yield bed.id, 0


def _room_options(
    requirement: dict, state: State, pid: str
) -> Iterable[Tuple[Optional[str], int]]:
    room_type = requirement.get("room")
    if room_type is None:
        yield None, 0
        return

    occupied = {
        assignment["room"]
        for other, assignment in state.assignments.items()
        if other != pid and assignment.get("room")
    }
    for room in state.rooms.values():
        already_assigned = (
            pid in state.assignments
            and state.assignments[pid].get("room") == room.id
        )
        if room.type == room_type and (room.available or already_assigned):
            if room.id not in occupied:
                yield room.id, 0


def _skip_penalty(requirement: dict) -> int:
    """Make omitted high-priority and resource-dependent patients costly."""
    priority = requirement.get("priority", 1)
    required_resources = sum(
        (
            bool(requirement.get("urgent")),
            bool(requirement.get("icu") or requirement.get("bed")),
            bool(requirement.get("room")),
            requirement.get("specialty", "General") != "General",
        )
    )
    return priority * 1000 + required_resources * 25


def _assignment_cost(
    requirement: dict, doctor_cost: int, bed_cost: int, room_cost: int
) -> int:
    priority = requirement.get("priority", 1)
    waiting_cost = max(1, priority // 2)
    return waiting_cost + doctor_cost + bed_cost + room_cost


def search(requirements: dict, state: State, method: str = "astar") -> dict:
    """Find the lowest-cost feasible partial allocation for waiting patients.

    Patients that cannot be served with the available resources are reported
    in ``unallocated`` rather than causing the whole search to fail.
    """
    if method not in {"ucs", "astar"}:
        raise ValueError("method must be 'ucs' or 'astar'")

    started = time.perf_counter()
    patients = sorted(
        (
            pid
            for pid, requirement in requirements.items()
            if _is_waiting(pid, requirement, state)
        ),
        key=lambda pid: (
            -requirements[pid].get("priority", 1),
            -_skip_penalty(requirements[pid]),
            pid,
        ),
    )

    options = {}
    minimum_cost = {}
    for pid in patients:
        requirement = requirements[pid]
        doctor_choices = list(_doctor_options(requirement, state, pid))
        bed_choices = list(_bed_options(requirement, state, pid))
        room_choices = list(_room_options(requirement, state, pid))
        choices = []
        if doctor_choices and bed_choices and room_choices:
            choices = [
                (doctor, bed, room, _assignment_cost(
                    requirement, doctor_cost, bed_cost, room_cost
                ))
                for (doctor, doctor_cost), (bed, bed_cost), (room, room_cost)
                in product(doctor_choices, bed_choices, room_choices)
            ]
        options[pid] = choices
        minimum_cost[pid] = min(
            (choice[3] for choice in choices),
            default=float("inf"),
        )

    def heuristic(index: int) -> int:
        return sum(
            min(
                minimum_cost[pid],
                _skip_penalty(requirements[pid]),
            )
            for pid in patients[index:]
        )

    initial_assignments = tuple()
    initial_doctors = frozenset()
    initial_beds = frozenset()
    initial_rooms = frozenset()
    initial_served = frozenset()
    initial_key = (
        0,
        initial_served,
        initial_doctors,
        initial_beds,
        initial_rooms,
    )
    best_cost = {initial_key: 0}
    serial = 0
    expanded = 0
    frontier = [
        (
            heuristic(0) if method == "astar" else 0,
            0,
            serial,
            0,
            initial_assignments,
            initial_doctors,
            initial_beds,
            initial_rooms,
            initial_served,
        )
    ]

    while frontier:
        _, cost, _, index, assignments, used_doctors, used_beds, used_rooms, served = (
            heapq.heappop(frontier)
        )
        key = (index, served, used_doctors, used_beds, used_rooms)
        if cost != best_cost.get(key):
            continue
        expanded += 1

        if index == len(patients):
            allocation: Dict[str, object] = {
                pid: {"doctor": doctor, "bed": bed}
                for pid, doctor, bed, room in assignments
            }
            for pid, _, _, room in assignments:
                if room is not None:
                    allocation[pid]["room"] = room
            allocation.update(
                {
                    "unallocated": [
                        pid for pid in patients if pid not in served
                    ],
                    "cost": cost,
                    "expanded": expanded,
                    "duration_ms": round(
                        (time.perf_counter() - started) * 1000, 3
                    ),
                    "method": method,
                }
            )
            return allocation

        pid = patients[index]
        requirement = requirements[pid]
        next_index = index + 1

        transitions = []
        for doctor, bed, room, assignment_cost in options[pid]:
            if doctor in used_doctors:
                continue
            if bed is not None and bed in used_beds:
                continue
            if room is not None and room in used_rooms:
                continue
            transitions.append(
                (
                    assignments + ((pid, doctor, bed, room),),
                    used_doctors | {doctor},
                    used_beds | ({bed} if bed else set()),
                    used_rooms | ({room} if room else set()),
                    served | {pid},
                    assignment_cost,
                )
            )

        transitions.append(
            (
                assignments,
                used_doctors,
                used_beds,
                used_rooms,
                served,
                _skip_penalty(requirement),
            )
        )

        for (
            next_assignments,
            next_doctors,
            next_beds,
            next_rooms,
            next_served,
            transition_cost,
        ) in transitions:
            next_cost = cost + transition_cost
            next_key = (
                next_index,
                frozenset(next_served),
                frozenset(next_doctors),
                frozenset(next_beds),
                frozenset(next_rooms),
            )
            if next_cost >= best_cost.get(next_key, float("inf")):
                continue
            best_cost[next_key] = next_cost
            serial += 1
            estimate = (
                heuristic(next_index) if method == "astar" else 0
            )
            heapq.heappush(
                frontier,
                (
                    next_cost + estimate,
                    next_cost,
                    serial,
                    next_index,
                    next_assignments,
                    frozenset(next_doctors),
                    frozenset(next_beds),
                    frozenset(next_rooms),
                    frozenset(next_served),
                ),
            )

    raise RuntimeError("Search frontier exhausted without a terminal state.")
