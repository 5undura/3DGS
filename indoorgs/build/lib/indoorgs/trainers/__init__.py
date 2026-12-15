"""Trainer adapters. New trainers follow base.TrainerAdapter and are added to REGISTRY."""
from .brush import Brush
from .lichtfeld import LichtFeld

REGISTRY = {"brush": Brush(), "lichtfeld": LichtFeld()}
