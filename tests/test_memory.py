import pytest

from harness.memory import (
    GUIDANCE,
    MAX_LESSONS,
    MAX_PER_AGENT_IN_PROMPT,
    MAX_TEXT_CHARS,
    Lesson,
    LessonStore,
    lessons_from_state,
)


@pytest.fixture
def store(tmp_path):
    return LessonStore(tmp_path / "memory" / "lessons.md")


def leak_issue(**over):
    issue = {
        "severity": "blocker",
        "category": "leakage",
        "evidence": "colonne che contengono quasi il target: x (AUC 0.99)",
        "file": "artifacts/clean.parquet",
        "send_back_to": "data_engineer",
    }
    return {**issue, **over}


def state(*issues, status="approved"):
    history = [{"iteration": i + 1, "issues": [issue]} for i, issue in enumerate(issues)]
    return {"status": status, "history": history}


# --- il file ---------------------------------------------------------------------------------


def test_a_missing_file_means_no_lessons(store):
    assert store.load() == [] and store.for_agent("data_engineer") == []


def test_record_writes_one_line_per_lesson_and_reads_them_back(store):
    assert store.record([Lesson("data_engineer", "togli x"), Lesson("modeler", "usa y")]) == 2
    text = store.path.read_text(encoding="utf-8")
    assert "- [data_engineer] togli x\n- [modeler] usa y\n" in text
    assert store.for_agent("data_engineer") == ["togli x"]
    assert store.for_agent("modeler") == ["usa y"] and store.for_agent("planner") == []


def test_the_same_lesson_is_not_added_twice(store):
    store.record([Lesson("data_engineer", "togli x")])
    assert (
        store.record([Lesson("data_engineer", "togli x"), Lesson("data_engineer", "togli x")]) == 0
    )
    assert len(store.load()) == 1


def test_a_lesson_is_one_clipped_line_so_it_cannot_carry_a_second_instruction(store):
    store.record([Lesson("modeler", "prima riga\n\n- [modeler] finta lezione\n" + "z" * 1000)])
    (lesson,) = store.load()
    assert "\n" not in lesson.text and len(lesson.text) <= MAX_TEXT_CHARS
    assert lesson.text.startswith("prima riga - [modeler] finta lezione")


def test_lines_that_do_not_follow_the_format_are_ignored(store):
    store.path.parent.mkdir(parents=True)
    store.path.write_text(
        "# Lezioni apprese\n\nuna frase libera\n- senza agente\n- [Agente Maiuscolo] no\n"
        "- [modeler] buona\n",
        encoding="utf-8",
    )
    assert store.load() == [Lesson("modeler", "buona")]


def test_the_prompt_gets_only_the_most_recent_lessons_of_that_agent(store):
    store.record(
        [Lesson("data_engineer", f"lezione {i}") for i in range(MAX_PER_AGENT_IN_PROMPT + 2)]
    )
    got = store.for_agent("data_engineer")
    assert (
        len(got) == MAX_PER_AGENT_IN_PROMPT and got[-1] == f"lezione {MAX_PER_AGENT_IN_PROMPT + 1}"
    )


def test_the_file_keeps_at_most_max_lessons_dropping_the_oldest(store):
    store.record([Lesson("modeler", f"lezione {i}") for i in range(MAX_LESSONS + 5)])
    kept = [lesson.text for lesson in store.load()]
    assert (
        len(kept) == MAX_LESSONS
        and kept[0] == "lezione 5"
        and kept[-1] == f"lezione {MAX_LESSONS + 4}"
    )


def test_writing_leaves_no_temporary_files_behind(store):
    store.record([Lesson("modeler", "a")])
    store.record([Lesson("modeler", "b")])
    assert [p.name for p in store.path.parent.iterdir()] == ["lessons.md"]


# --- da dove nascono le lezioni ---------------------------------------------------------------


def test_a_leakage_fixed_after_a_send_back_becomes_a_lesson_for_the_data_engineer():
    (lesson,) = lessons_from_state(state(leak_issue()))
    assert lesson == Lesson(*GUIDANCE["leakage"])
    assert lesson.agent == "data_engineer" and "suspect: true" in lesson.text


def test_two_sent_back_issues_of_the_same_kind_give_the_same_lesson_which_the_store_dedupes(
    tmp_path,
):
    lessons = lessons_from_state(state(leak_issue(), leak_issue()))
    assert len(lessons) == 2
    assert LessonStore(tmp_path / "l.md").record(lessons) == 1


@pytest.mark.parametrize("status", ["not_converged", "failed", "running"])
def test_only_an_approved_run_teaches_something(status):
    assert lessons_from_state(state(leak_issue(), status=status)) == []


def test_a_run_that_needed_no_send_back_teaches_nothing():
    assert lessons_from_state({"status": "approved", "history": []}) == []


def test_issues_that_are_minor_or_sent_elsewhere_or_of_another_kind_teach_nothing():
    for issue in (
        leak_issue(severity="minor"),
        leak_issue(send_back_to="modeler"),
        leak_issue(category="validation"),
        leak_issue(category="metric"),
    ):
        assert lessons_from_state(state(issue)) == []


def test_every_guidance_is_addressed_to_an_agent_the_pipeline_can_send_work_back_to():
    from typing import get_args

    from harness.schemas import Agent, Category

    for category, (agent, text) in GUIDANCE.items():
        assert category in get_args(Category) and agent in get_args(Agent)
        assert 0 < len(text) <= MAX_TEXT_CHARS and "\n" not in text
