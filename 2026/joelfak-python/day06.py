#!/usr/bin/env python3

import helpfunctions as hf
import sys, pytest, logging
from collections import defaultdict
import math
from pprint import pprint
import numpy as np

logger = logging.getLogger(__name__)

def print_grid(grid):
    for row in grid:
        print(*row, sep=",")

def create_grid(data):
    light_connections = defaultdict(list)
    for line in data:
        light, connected_lights_string = line.split("-")
        connected_lights = connected_lights_string.split(",")
        light_connections[int(light)].extend(int(connected_light) for connected_light in connected_lights)
        for connected_light in connected_lights:
            light_connections[int(connected_light)].append(int(light))

    corners = [light for light, connections in light_connections.items() if len(connections) == 2]
    edges = set(light for light, connections in light_connections.items() if len(connections) == 3)
    borders = edges | set(corners)
    print(corners)
    # pprint(light_connections)

    placed_lights = set()
    grid = [[]]
    grid[0].append(corners[0])
    placed_lights.add(grid[0][0])
    row = 0
    col = 0
    while True:
        light = grid[row][col]
        neighbors = light_connections[light]
        # print(f"neighbors: {neighbors}", end=", ")
        right_neighbor = [n for n in neighbors if len(light_connections[n]) < 4 and n not in placed_lights][0]
        # print(f"right_neighbor: {right_neighbor}", end=", ")
        grid[row].append(right_neighbor)
        placed_lights.add(right_neighbor)
        col +=1
        # print()
        if right_neighbor in corners:
            break

    grid_width = len(grid[0])
    grid_height = len(light_connections.keys()) // grid_width
    print(f"{grid_height=}, {grid_width=}")

    for row in range(1, grid_height):
        neighbor_top_connections = set(light_connections[grid[row - 1][0]])
        grid.append([[n for n in neighbor_top_connections if n in borders and n not in placed_lights][0]])
        placed_lights.add(grid[row][0])
        for col in range(1, grid_width):
            # pprint(grid)
            neighbor_top_connections = set(light_connections[grid[row - 1][col]])
            neighbor_left_connections = set(light_connections[grid[row][col - 1]])
            common_neighbors = neighbor_top_connections.intersection(neighbor_left_connections)
            # print(row, col, neighbor_top_connections, neighbor_left_connections, common_neighbors)
            grid[row].append([n for n in common_neighbors if n not in placed_lights][0])
            placed_lights.add(grid[row][col])
    return grid, grid_height, grid_width

@hf.timing
def part1(data):
    grid, grid_height, grid_width = create_grid(data)
    return grid[grid_height // 2][grid_width // 2]

@hf.timing
def part2(connections, known_coordinates, searched_light):
    grid, _, _ = create_grid(connections)
    grid_np = np.array(grid)

    for grid_np in (grid_np, np.flip(grid_np, 0)):
        print(f"Searching grid:\n{grid_np}")
        known_lights = list(known_coordinates.keys())
        light_a = known_lights[0]
        light_a_coord = np.argwhere(grid_np == light_a)[0]
        light_a_target = np.array(known_coordinates[light_a])
        translation = light_a_target - light_a_coord
        print(f"{light_a=}, {light_a_target=}, {light_a_coord=}, {translation=}")

        light_b = known_lights[1]
        light_b_coord = np.argwhere(grid_np == light_b)[0]
        light_b_translated = light_b_coord + translation
        light_b_target = np.array(known_coordinates[light_b])
        rotation = None
        # for rot, candidate in get_rotatated_candidates(light_a_target, light_b_translated).items():
        rotated_candidates = {rot: rotate_quarters(light_a_target, light_b_translated, rot) for rot in range(0,4)}
        # print(f"{rotated_candidates=}")
        for rot, candidate in rotated_candidates.items():
            # print(f"{rot=}, {candidate=}, {light_b_target=}")
            if np.all(candidate == light_b_target):
                print(f"Rotation found: {rot}")
                rotation = rot
                break
        if not rotation:
            print("No rotation found")
            continue
        print(f"{light_b=}, {light_b_target=}, {light_b_coord=}, {light_b_translated=}, {rotation=}")

        searched_light_coord = np.argwhere(grid_np == searched_light)[0]
        searched_light_translated = searched_light_coord + translation
        searched_light_translated_and_rotated = rotate_quarters(light_a_target, searched_light_translated, rotation)
        print(f"{searched_light=}, {searched_light_coord=}, {searched_light_translated=}, {searched_light_translated_and_rotated=}")
        break

    return searched_light_translated_and_rotated

def get_rotatated_candidates(pivot, coord_to_rotate):
    diff = coord_to_rotate - pivot
    print(f"{diff=}")
    candidates = {
        0: pivot + ( diff[0],  diff[1]),
        1: pivot + ( diff[1], -diff[0]),
        2: pivot + (-diff[0], -diff[1]),
        3: pivot + (-diff[1],  diff[1]),
    }
    return candidates

def rotate_quarters(pivot, coord_to_rotate, num_quarters):
    diff = coord_to_rotate - pivot
    match num_quarters:
        case 0: return pivot + ( diff[0],  diff[1]),
        case 1: return pivot + ( diff[1], -diff[0]),
        case 2: return pivot + (-diff[0], -diff[1]),
        case 3: return pivot + (-diff[1],  diff[1]),
    return np.array([0, 0])

## Unit tests ########################################################

@pytest.fixture
def test_input():
    return ["7-8",
            "6-9,8",
            "1-4,6",
            "5-7,6,2",
            "9-2,4",
            "3-1",
            "8-3"]

def test_part1(test_input):
    assert part1(test_input) == 6

def test_part2(test_input):
    result = part2(test_input, {1:(11,20), 2: (10,22), 3:(12,20)}, 7)
    assert np.all(result == np.array([12,22]))

def test_part2_flipped(test_input):
    result = part2(test_input, {1:(11,20), 2: (12,22), 3:(10,20)}, 7)
    assert np.all(result == np.array([10,22]))

## Main ########################################################

if __name__ == '__main__':

    with open(sys.argv[1]) as f:
        input = [line.strip() for line in f.readlines()]

    print("Advent of code day X")
    print(f"Part1 result: {part1(input.copy())}")
    print(f"Part2 result: {part2(input.copy(), {1: (47,30), 2: (29,59), 3: (56,35)}, 2026)}")
