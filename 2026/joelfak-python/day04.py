#!/usr/bin/env python3

import helpfunctions as hf
import sys, pytest, logging, re
from collections import defaultdict
import itertools
from pprint import pprint

logger = logging.getLogger(__name__)

def calculate_minimum_instruction_length(barcode):
    color_positions = defaultdict(list)
    min_instruction_length = len(set(barcode.replace("?", "")))
    max_instruction_length = len(barcode)
    # print(barcode)
    for i, color in enumerate(barcode):
        if color != "?":
            color_positions[color].append(i)
    # pprint(color_positions)
    for instruction_length in range(min_instruction_length, max_instruction_length + 1):
        # print(f"Instruction length: {instruction_length}", end=": ")

        position_sets = [set(pos % instruction_length for pos in positions) for positions in color_positions.values()]
        summed_number_of_positions = sum(len(position_set) for position_set in position_sets)
        total_positions = set(itertools.chain.from_iterable(position_sets))
        # print(f"total_positions: {total_positions}")
        number_of_total_positions = len(total_positions)
        # print(f"Summed number of positions: {summed_number_of_positions}, Number of total positions: {number_of_total_positions}")
        if summed_number_of_positions == number_of_total_positions:
            # print(f"Found minimum instruction length: {instruction_length}")
            return max(instruction_length, 1)
    return 0

@hf.timing
def part1(data):
    return sum(calculate_minimum_instruction_length(barcode) for barcode in data)

@hf.timing
def part2(data):
    return calculate_minimum_instruction_length("".join(data))

## Unit tests ########################################################

test_barcodes = [("rgbrgbrgbr", 3),
                 ("?rv", 2),
                 ("r?v", 3),
                 ("o??v???y", 5),
                 ("??bg?v??", 4),
                 ("??b?????", 1),
                 ("???", 1)
                 ]

@pytest.mark.parametrize("test_input,expected", test_barcodes)
def test_help_function(test_input, expected):
    assert calculate_minimum_instruction_length(test_input) == expected

def test_part1():
    assert part1(i for i, _ in test_barcodes) == sum(l for _, l in test_barcodes)


@pytest.fixture
def test_input():
    return ["rro???g?g?????r???????g???yy", "?v?o???vb?g???y??v?or????r?o????????r??v?r"]

def test_part2(test_input):
    assert part2(test_input) == 16

## Main ########################################################

if __name__ == '__main__':

    with open(sys.argv[1]) as f:
        input = [line.strip() for line in f.readlines()]

    print("Advent of code day X")
    print(f"Part1 result: {part1(input.copy())}")
    print(f"Part2 result: {part2(input.copy())}")
