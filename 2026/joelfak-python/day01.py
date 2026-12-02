#!/usr/bin/env python3

import helpfunctions as hf
import sys, pytest, logging

from collections import Counter
import math

logger = logging.getLogger(__name__)

@hf.timing
def part1(data):
    return math.prod((int(id) for id, c in sorted(Counter(data).items(), key=lambda x: x[1], reverse=True)[:3]))

@hf.timing
def part2(data):
    return math.prod((int(id) for id, c in sorted(Counter(data).items(), key=lambda x: x[1])[:3]))

## Unit tests ########################################################

@pytest.fixture
def test_input():
    return ["57","57","55","57","76","78","57","45","43","78","43","76","43","78","57","45","57","76","43","43","76"]

@pytest.mark.parametrize("test_input,expected", [(35, 35),
                                                 (26, 26)])
def test_help_function(test_input, expected):
    assert test_input == expected

def test_part1(test_input):
    assert part1(test_input) == 186276

def test_part2(test_input):
    assert part2(test_input) == 193050

## Main ########################################################

if __name__ == '__main__':

    with open(sys.argv[1]) as f:
        input = [line.strip() for line in f.readlines()]

    print("Advent of code day 1")
    print(f"Part1 result: {part1(input.copy())}")
    print(f"Part2 result: {part2(input.copy())}")
