from enum import Enum


class EventType(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
