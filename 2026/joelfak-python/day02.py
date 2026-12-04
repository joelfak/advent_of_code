#!/usr/bin/env python3

import helpfunctions as hf
import sys, pytest, logging

logger = logging.getLogger(__name__)

colors = "roygbv"

def calculate_distance_to_waypoint(current_color, next_color):
    if current_color is None:
        current_color = colors[0]
    current_index = colors.index(current_color)
    next_index = colors.index(next_color)
    distance = (next_index - current_index) % len(colors)
    if distance == 0:
        distance = len(colors)
    return distance
    
@hf.timing
def part1(program):
    distance = 0
    previous_color = None
    for next_color in program:
        distance += calculate_distance_to_waypoint(previous_color, next_color)
        previous_color = next_color
    return distance

@hf.timing
def part2(program):
    reversed_colors = colors[::-1]
    shifted_colors = reversed_colors[-1] + reversed_colors[:-1]
    program = sorted(list(program), key=lambda x: shifted_colors.index(x))
    distance = 0
    previous_color = None
    for next_color in program:
        distance += calculate_distance_to_waypoint(previous_color, next_color)
        previous_color = next_color
    return distance

## Unit tests ########################################################

@pytest.mark.parametrize("test_input,expected", [(35, 35),
                                                 (26, 26)])
def test_help_function(test_input, expected):
    assert test_input == expected

@pytest.mark.parametrize("program,expected", [('roygbv', 11),
                                              ('vbgyor', 30),
                                              ('vvvvvv', 35)])
def test_part1(program, expected):
    assert part1(program) == expected

@pytest.mark.parametrize("program,expected", [('vrvbvg', 33),
                                              ('groovyyoyo', 55),
                                              ('roygbvroygbvroygbv', 103)])
def test_part2(program, expected):
    assert part2(program) == expected

## Main ########################################################

if __name__ == '__main__':

    with open(sys.argv[1]) as f:
        input = f.readline().strip()

    print("Advent of code day 2")
    print(f"Part1 result: {part1(input)}")
    print(f"Part2 result: {part2(input)}")
