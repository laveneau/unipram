"""La réécriture des instructions pour les machines asynchrones."""

import inspect

from unipram import SimulatedPRAM
from unipram.synchronous import StepCache, rewrite


def add_next(pe, jump, t):
    t[pe] += t[pe + jump]


def increment_through(pe, index, t):
    t[index[pe]] += 1
    index[pe] = 0


def names_like_copies(pe, t):
    old_t = t[pe]
    old_t_ = old_t
    t[pe] = old_t_ + 1


def test_reads_use_the_copy_made_at_the_start_of_the_step():
    step = rewrite(add_next)
    assert step.instruction.parameters == ("pe", "jump", "t")
    assert step.copies == ("old_t",)
    assert "t[pe] = old_t[pe] + old_t[pe + jump]" in inspect.getsource(step.function)
    new, old = [0, 0, 0], [1, 2, 3]
    step.function(0, 2, new, old)
    assert (new, old) == ([4, 0, 0], [1, 2, 3])


def test_an_index_can_be_read_in_a_written_array():
    step = rewrite(increment_through)
    assert step.rewritten_parameters == ("pe", "index", "t", "old_index", "old_t")
    source = inspect.getsource(step.function)
    assert "t[old_index[pe]] = old_t[old_index[pe]] + 1" in source


def test_a_copy_never_hides_a_variable():
    step = rewrite(names_like_copies)
    assert step.copies == ("old_t__",)
    new = [0]
    step.function(0, new, [5])
    assert new == [6]


def test_variables_of_a_closure_are_kept():
    increment = 5

    def add_increment(pe, t):
        t[pe] = t[pe] + increment

    new = [0]
    rewrite(add_increment).function(0, new, [1])
    assert new == [6]


def test_written_arrays():
    array = SimulatedPRAM().array([1])
    assert rewrite(add_next).written_arrays((1, array)) == [array]


def test_a_step_is_rebuilt_only_when_a_captured_variable_changes():
    increment = 1

    def add_increment(pe, t):
        t[pe] = t[pe] + increment

    built = []

    def build(step):
        built.append(step)
        return len(built)

    cache = StepCache(build)
    assert [cache.get(add_increment), cache.get(add_increment)] == [1, 1]
    increment = 1000
    assert [cache.get(add_increment), cache.get(add_increment)] == [2, 2]
    assert cache.get(add_next) == 3
    assert built[1].environment["increment"] == 1000
