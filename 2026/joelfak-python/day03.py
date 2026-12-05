#!/usr/bin/env python3

import helpfunctions as hf
import sys, pytest, logging

logger = logging.getLogger(__name__)

@hf.timing
def part1(data):
    num_squares = 0
    for row_idx, row in enumerate(data):
        for col_idx, value in enumerate(row):
            if value == "#":
                search_col = col_idx + 1
                while search_col < len(row):
                    next_idx = row.find("#", search_col)
                    square_size = next_idx - col_idx
                    if next_idx == -1:
                        break
                    if row_idx + square_size >= len(data):
                        break
                    if data[row_idx+square_size][col_idx] == "#" and data[row_idx+square_size][next_idx] == "#":
                        num_squares += 1
                    search_col = next_idx + 1
    return num_squares

def has_square(data, row_idx, col_idx, delta_row, delta_col):
    corner_3_row = row_idx + delta_row + delta_col
    corner_3_col = col_idx + delta_col - delta_row
    corner_4_row = row_idx + delta_col
    corner_4_col = col_idx - delta_row
    if 0 <= corner_3_row < len(data) and 0 <= corner_3_col < len(data[0]) and 0 <= corner_4_row < len(data) and 0 <= corner_4_col < len(data[0]):
        return data[corner_3_row][corner_3_col] == "#" and data[corner_4_row][corner_4_col] == "#"

@hf.timing
def part2(data):
    num_squares = 0
    for row_idx, row in enumerate(data):
        for col_idx, value in enumerate(row):
            if value == "#":
                for search_row_idx, search_row in enumerate(data[row_idx:], start=row_idx):
                    delta_row = search_row_idx - row_idx
                    search_col = col_idx + 1
                    while search_col < len(row):
                        next_col_idx = search_row.find("#", search_col)
                        delta_col = next_col_idx - col_idx
                        if next_col_idx == -1:
                            break
                        if has_square(data, row_idx, col_idx, delta_row, delta_col):
                            num_squares += 1
                        search_col = next_col_idx + 1
    return num_squares

## Unit tests ########################################################

@pytest.fixture
def test_input():
    return 0

@pytest.mark.parametrize("test_input,expected", [(["#...#",
                                                   ".....",
                                                   ".....",
                                                   ".....",
                                                   "#...#"], 1),
                                                  ([".#..#",
                                                    ".....",
                                                    ".....",
                                                    ".#..#",
                                                    "....."], 1),
                                                  ([".#..#",
                                                    ".....",
                                                    ".....",
                                                    ".#..#",
                                                    "....."], 1),
                                                  ([".....",
                                                    ".....",
                                                    ".##..",
                                                    ".##..",
                                                    "....."], 1),
                                                  (["#.###",
                                                    ".##.#",
                                                    "##.##",
                                                    ".#.#.",
                                                    ".##.#"], 1),
                                                  (["#..#",
                                                    ".##.",
                                                    ".##.",
                                                    "#..#"], 2),
                                                  (["#...#",
                                                    ".....",
                                                    "..#.#",
                                                    ".....",
                                                    "#.#.#"], 2),
                                                  (["#...#..",
                                                    ".......",
                                                    "..#...#",
                                                    ".......",
                                                    "#...#..",
                                                    ".......",
                                                    "..#...#"], 2),
                                                  ([".##..",
                                                    ".##.#",
                                                    ".....",
                                                    "#.##.",
                                                    "..##."], 2),
                                                  (["#.#.#",
                                                    ".....",
                                                    "#.#.#",
                                                    ".....",
                                                    "#.#.#"], 5),
                                                  (["#####",
                                                    "#####",
                                                    "#####",
                                                    "#####",
                                                    "#####"], 30)])
def test_part1(test_input, expected):
    assert part1(test_input) == expected

@pytest.mark.parametrize("test_input,expected", [ (["#...#",
                                                    ".....",
                                                    ".....",
                                                    ".....",
                                                    "#...#"], 1),
                                                  ([".#...",
                                                    "....#",
                                                    ".....",
                                                    "#....",
                                                    "...#."], 1),
                                                  (["..#..",
                                                    ".....",
                                                    "#...#",
                                                    ".....",
                                                    "..#.."], 1),
                                                  (["....#..",
                                                    ".......",
                                                    "#......",
                                                    ".......",
                                                    "......#",
                                                    ".......",
                                                    "..#...."], 1),
                                                   (["#..#..#",
                                                    ".......",
                                                    ".......",
                                                    "#..#..#",
                                                    ".......",
                                                    ".......",
                                                    "#..#..#"], 6),
                                                   (["..#....",
                                                    "....#..",
                                                    ".#....#",
                                                    "...#...",
                                                    "#....#.",
                                                    "..#....",
                                                    "....#.."], 6),
                                                  (["#.###",
                                                    ".##.#",
                                                    "##.##",
                                                    ".#.#.",
                                                    ".##.#"], 5),
                                                  (["#######",
                                                    "#######",
                                                    "#######",
                                                    "#######",
                                                    "#######",
                                                    "#######",
                                                    "#######"], 196)
                                                    ])
def test_part2(test_input, expected):
    assert part2(test_input) == expected

## Main ########################################################

if __name__ == '__main__':

    with open(sys.argv[1]) as f:
        input = [line.strip() for line in f.readlines()]

    print("Advent of code day 3")
    print(f"Part1 result: {part1(input.copy())}")
    print(f"Part2 result: {part2(input.copy())}")
