from pathlib import Path

from credcheck.engine import audit
from credcheck.engine.model import ModelError, Reading, Ruling, Rulings
from credcheck.engine.offline import OfflineModel
from credcheck.engine.outside import WorldOutside
from credcheck.engine.paper import load_file

EVAL = Path(__file__).parent.parent / "eval"


def load(name):
    return load_file(EVAL / "papers" / f"{name}.txt", name)


def world(name):
    return WorldOutside(EVAL / "worlds" / f"{name}.json")


class Scripted(OfflineModel):
    """The rule-based model, with chosen answers changed. Keeps what it was asked."""

    def __init__(self, change_reading=None, holds=True, fail=()):
        self.change_reading, self.holds, self.fail = change_reading, holds, fail
        self.asked = []

    def ask(self, job, system, text, answer, usage, context=None):
        self.asked.append((job, text))
        if job in self.fail:
            raise ModelError(f"{job} failed")
        if job == "verify":
            return Rulings(rulings=[Ruling(number=n, holds=self.holds, reason="it is a rounding", what="Plain finding.",
                                           open_question="Which run?") for n, _ in enumerate(context[2], start=1)])
        reading: Reading = super().ask(job, system, text, answer, usage, context)
        if self.change_reading:
            self.change_reading(job, reading)
        return reading

    def jobs(self):
        return [job for job, _ in self.asked]


def check(name, world_name, model=None):
    return audit.run(load(name), world(world_name), model or OfflineModel())
