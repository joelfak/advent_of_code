#!/usr/bin/env python3

from abc import abstractmethod

import helpfunctions as hf
import sys, pytest, logging
import itertools
from pprint import pprint
from collections import deque

logger = logging.getLogger(__name__)

class Button:
    @abstractmethod
    def press(self, currentNumber : int) -> int:
        pass

    @staticmethod
    def createButton(buttonString : str) -> 'Button':
        buttonString = buttonString.strip("[]")
        if buttonString.isdigit():
            return NumericButton(int(buttonString))
        elif buttonString.startswith("*"):
            return MultiplicationButton(int(buttonString[1:]))
        elif buttonString.startswith("/"):
            return DivisionButton(int(buttonString[1:]))
        elif "->" in buttonString:
            from_value, to_value = buttonString.split("->")
            return ReplacementButton(from_value, to_value)
        elif buttonString == "oct":
            return OctalButton()
        elif buttonString == "bksp":
            return BackspaceButton()
        else:
            raise ValueError(f"Unknown button string: {buttonString}")

class NumericButton(Button):
    def __init__(self, number):
        self.number = number

    def __repr__(self) -> str:
        return f"[{self.number}]"

    def press(self, currentNumber : int) -> int:
        if currentNumber == 0:
            return self.number
        return currentNumber * 10 + self.number

class MultiplicationButton(Button):
    def __init__(self, factor):
        self.factor = factor

    def __repr__(self) -> str:
        return f"[*{self.factor}]"

    def press(self, currentNumber : int) -> int:
        return currentNumber * self.factor

class DivisionButton(Button):
    def __init__(self, divisor):
        self.divisor = divisor

    def __repr__(self) -> str:
        return f"[/{self.divisor}]"

    def press(self, currentNumber : int) -> int:
        return currentNumber // self.divisor

class ReplacementButton(Button):
    def __init__(self, from_value, to_value):
        self.from_value = str(from_value)
        self.to_value = str(to_value)

    def __repr__(self) -> str:
        return f"[{self.from_value}->{self.to_value}]"

    def press(self, currentNumber : int) -> int:
        return int(str(currentNumber).replace(self.from_value, self.to_value))

class OctalButton(Button):
    def __repr__(self) -> str:
        return "[oct]"
    
    def press(self, currentNumber : int) -> int:
        hex_str = ""
        while True:
            hex_str = str(currentNumber % 8) + hex_str
            # print(f"{currentNumber // 8}, {currentNumber % 8}, {hex_str}")
            currentNumber //= 8
            if currentNumber == 0:
                return int(hex_str)

class BackspaceButton(Button):
    def __repr__(self) -> str:
        return "bksp"

    def press(self, currentNumber : int) -> int:
        return currentNumber // 10
    
@hf.timing
def part1(data):
    buttons = [Button.createButton(button_str) for button_str in data.split()]
    numbers = set()
    for sequence in (itertools.product(buttons, repeat=3)):
        number = 0
        for button in sequence:
            number = button.press(number)
        numbers.add(number)
    # print(sorted(numbers))
    return sum(numbers)


@hf.timing
def part2(data):
    buttons = [Button.createButton(button_str) for button_str in data.split()]
    visited_numbers = set()

    queue = deque([0])
    while queue:
        number = queue.popleft()
        if number not in visited_numbers:
            visited_numbers.add(number)
            # print(number)
            for button in buttons:
                next_number = button.press(number)
                if next_number not in visited_numbers and next_number not in queue and next_number < 10000:
                    queue.append(next_number)

    return sum(visited_numbers)

## Unit tests ########################################################

@pytest.fixture
def test_input():
    return 0


@pytest.mark.parametrize("test_input, expected_type", [ ("[9]",NumericButton),
                                                        ("[*9]",MultiplicationButton),
                                                        ("[/2]",DivisionButton),
                                                        ("[1->9]",ReplacementButton),
                                                        ("[oct]",OctalButton),
                                                        ("[bksp]",BackspaceButton)])
def test_button_factory(test_input, expected_type):
    assert isinstance(Button.createButton(test_input), expected_type)

@pytest.mark.parametrize("current_number, button, expected_result", [(0, NumericButton(3), 3),
                                                                     (2, NumericButton(3), 23),
                                                                     (0, MultiplicationButton(3), 0),
                                                                     (2, MultiplicationButton(3), 6),
                                                                     (6, DivisionButton(2), 3),
                                                                     (7, DivisionButton(2), 3),
                                                                     (757, ReplacementButton(7, 8), 858),
                                                                     (123, OctalButton(), 173),
                                                                     (173, OctalButton(), 255),
                                                                     (1234, BackspaceButton(), 123)])
def test_button_functions(current_number, button: Button, expected_result):
    assert button.press(current_number) == expected_result

def test_part1():
    assert part1("[9] [*9] [/2] [1->9] [oct] [bksp]") == 4268

def test_part2():
    assert part2("[9] [*9] [/2] [1->9] [oct] [bksp]") == 35332647

## Main ########################################################

if __name__ == '__main__':

    with open(sys.argv[1]) as f:
        input = f.readline().strip()
        print(input)

    print("Advent of code day X")
    print(f"Part1 result: {part1(input)}")
    print(f"Part2 result: {part2(input)}")
