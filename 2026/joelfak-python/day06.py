#!/usr/bin/env python3

import helpfunctions as hf
import sys, pytest, logging
from collections import defaultdict
import math
from pprint import pprint

logger = logging.getLogger(__name__)

def print_grid(grid):
    for row in grid:
        print(*row, sep=",")

@hf.timing
def part1(data):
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


    print_grid(grid)

    return grid[grid_height // 2][grid_width // 2]

@hf.timing
def part2(data):
    return 0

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

## Main ########################################################

if __name__ == '__main__':

    with open(sys.argv[1]) as f:
        input = [line.strip() for line in f.readlines()]

    print("Advent of code day X")
    print(f"Part1 result: {part1(input.copy())}")
    print(f"Part2 result: {part2(input.copy())}")
