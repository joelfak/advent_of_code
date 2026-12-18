#!/usr/bin/env python3

import helpfunctions as hf
import sys, pytest, logging
from enum import Enum
import re

logger = logging.getLogger(__name__)

class InstructionType(Enum):
    ABSOLUTE = 1
    RELATIVE = 2
    BETWEEN = 3

class Instruction():

    def __init__(self, name, type:InstructionType, row=None, col=None, dependencies=None):
        self.name = name
        self.type = type
        self.row = int(row) if row else None
        self.col = int(col) if col else None
        self.dependencies:list[str] = dependencies if dependencies else []

    def __repr__(self):
        return f"{self.name=}, {self.type=}, {self.row=}, {self.col=}, {self.dependencies=}"

    def get_position(self, other_nodes: dict[str, 'Instruction']) -> tuple[int, int]:
        match self.type:
            case InstructionType.ABSOLUTE:
                if self.row is None or self.col is None:
                    raise ValueError(f"Absolute instruction without position: {self}")
                return (self.row, self.col)
            case InstructionType.RELATIVE:
                if self.row is None or self.col is None:
                    raise ValueError(f"Relative instruction without position: {self}")
                other_pos = other_nodes[self.dependencies[0]].get_position(other_nodes)
                return (other_pos[0] + self.row, other_pos[1] + self.col)
            case InstructionType.BETWEEN:
                pos_a = other_nodes[self.dependencies[0]].get_position(other_nodes)
                pos_b = other_nodes[self.dependencies[1]].get_position(other_nodes)
                return ((pos_a[0] + pos_b[0]) // 2, (pos_a[1] + pos_b[1]) // 2)

        return (0, 0)
        
    @staticmethod
    def parse_string(instruction_str: str) -> 'Instruction':
        name, instr = instruction_str.split(" is ")
        # print(f"{name=}, {instr=}")
        instr_split = re.split(' |,', instr)
        # print(instr_split)
        match instr_split:
            case "at", row, col:
                return Instruction(name, InstructionType.ABSOLUTE, row, col)

            case "between", pos_a, "and", pos_b:
                return Instruction(name, InstructionType.BETWEEN, dependencies=[pos_a, pos_b])

            case row_delta, col_delta, "from", pos:
                return Instruction(name, InstructionType.RELATIVE, row=row_delta, col=col_delta, dependencies=[pos])

            case _:
                raise TypeError("invalid instruction")

@hf.timing
def part1(instruction_strings):
    instructions:list[Instruction] = [Instruction.parse_string(instr) for instr in instruction_strings]
    instructions_dict = {instr.name: instr for instr in instructions}
    print("Number of instructions:", len(instructions), len(instructions_dict.keys()))
    # print(*instructions, sep="\n")
        
    return instructions_dict["SHOVEL"].get_position(instructions_dict)

@hf.timing
def part2(instruction_strings):
    instructions:list[Instruction] = [Instruction.parse_string(instr) for instr in instruction_strings]
    instructions_dict = {instr.name: instr for instr in instructions}
    print(*instructions_dict.items(), sep="\n")
    for instr in instructions:
        if instr.type == InstructionType.RELATIVE and instr.row is not None and instr.col is not None:
            reversed_instruction = Instruction(instr.dependencies[0], InstructionType.RELATIVE, -instr.row, -instr.col, [instr.name])
            print(f"{reversed_instruction=}")
            instructions_dict[reversed_instruction.name] = reversed_instruction
    print("Number of instructions:", len(instructions), len(instructions_dict.keys()))
    print(*instructions_dict.items(), sep="\n")
        
    return instructions_dict["X"].get_position(instructions_dict)

## Unit tests ########################################################

# def test_part1():
#     instruction_strings = [ "A is at 10606,13707",
#                             "B is +17,-161 from A",
#                             "C is -91,+60 from D",
#                             "E is at 10379,13888",
#                             "G is +0,-0 from H",
#                             "SHOVEL is between F and C",
#                             "F is at 9960,13817",
#                             "D is between E and B"]
#     assert part1(instruction_strings) == (10185,13797)

def test_part2():
    instruction_strings = [ "A is at 10606,13707",
                            "B is +17,-161 from A",
                            "D is +91,-60 from C",
                            "E is at 10379,13888",
                            "G is +0,-0 from H",
                            "X is between F and C",
                            "F is at 9960,13817",
                            "D is between E and B"]
    assert part2(instruction_strings) == (10185,13797)

## Main ########################################################

if __name__ == '__main__':

    with open(sys.argv[1]) as f:
        input = [line.strip() for line in f.readlines()]

    print("Advent of code day X")
    print(f"Part1 result: {part1(input.copy())}")
    print(f"Part2 result: {part2(input.copy())}")
