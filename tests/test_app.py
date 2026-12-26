"""Checks that need no GPU. Run from the repo root: python -m pytest tests"""

import os
import re
import socket
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

os.environ["FLUXXEN_DRY_RUN"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from PIL import Image

import app
import launch
import runtime
from scripts import install_packages
from engine import loras, prompt_helper
from engine.generate import MAX_SEED, GenerationRequest, estimate_seconds
from engine.metadata import read_png
from engine.models import CONFIG, DEFAULT_MODEL, MODELS, SHARED, ZEROGPU_PLAN, MemoryPlan
from engine.presets import ASPECTS, CUSTOM, DEFAULT_ASPECT, DEFAULT_QUALITY, QUALITIES, fit_size, steps_for
from engine.styles import STYLES, apply_styles
from ui import theme
from ui.session import Session


@pytest.fixture(autouse=True)
def outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "outputs_dir", lambda: tmp_path)
    monkeypatch.setattr(app.time, "sleep", lambda seconds: None)
    return tmp_path


REPOS = {
    "me/many": loras.Found("me/many", {f"many_{n:09}.safetensors": 3e8 for n in (500, 3000, 1000)}, "abc", "M4NY", ("black-forest-labs/FLUX.1-dev",)),
    "me/one": loras.Found("me/one", {"One.safetensors": 3e8, "one_000000900.safetensors": 3e8}, "def"),
    "me/other": loras.Found("me/other", {"x.safetensors": 3e8}, "123", "xyz", ("krea/Krea-2-Raw",)),
    "me/huge": loras.Found("me/huge", {"model.safetensors": 2e10}, "456"),
}


@pytest.fixture(autouse=True)
def hugging_face(monkeypatch):
    def find(source):
        if source not in REPOS:
            raise loras.LoraError(f"Can't find {source}.")
        return REPOS[source]

    monkeypatch.setattr(loras, "find", find)


def request(**changes):
    values = dict(prompt="a cat", model=DEFAULT_MODEL, width=1024, height=1024, steps=4, guidance=0.0, seed=1)
    return GenerationRequest(**values | changes)


def create(prompt, session=None, **changes):
    """Run a job the way the page does, and return the session."""
    session = session or Session()
    app.begin(session)
    values = dict(
        model_key=DEFAULT_MODEL, aspect=DEFAULT_ASPECT, width=None, height=None, count=1, quality=DEFAULT_QUALITY,
        custom_steps=None, styles=[], random_seed=True, seed=None, guidance=None, loras=[],
    )
    *values, slots = (values | changes).values()
    for _ in app.create(session, prompt, *values, *[value for slot in slots for value in slot]):
        pass
    app.finish(session)
    return session


def test_every_model_has_its_config():
    assert DEFAULT_MODEL in MODELS
    for key, model in MODELS.items():
        assert (CONFIG / "transformers" / key / "config.json").is_file()
        assert model.family in SHARED
        assert set(model.steps) == set(QUALITIES)
        assert set(model.files) == {"Q8", "Q6", "Q5"}


def test_gradio_is_pinned_to_one_version():
    root = CONFIG.parent
    readme = re.search(r"^sdk_version: (.+)$", (root / "README.md").read_text(encoding="utf-8"), re.M)[1]
    assert f"\ngradio=={readme}\n" in (root / "requirements.txt").read_text(encoding="utf-8")


def test_image_carries_its_settings():
    session = create("  un café 猫 ")
    item = session.shown()
    settings = read_png(item["path"])
    assert settings["prompt"] == "un café 猫"
    assert settings["model"] == DEFAULT_MODEL
    assert settings == item["settings"]
    assert str(settings["seed"]) in app.describe_view(session.batch, item)


def test_history_is_newest_batch_first_and_in_order_within_it():
    session = create("one", count=2)
    create("two", session, count=3)
    prompts = [item["settings"]["prompt"] for item in session.items()]
    assert prompts == ["two"] * 3 + ["one"] * 2
    seeds = [item["settings"]["seed"] for item in session.items()[:3]]
    assert seeds == [(seeds[0] + i) % (MAX_SEED + 1) for i in range(3)]


def test_empty_prompt_makes_nothing(outputs):
    assert create("   ").items() == []
    assert not list(outputs.iterdir())


def test_each_image_has_its_own_seed():
    assert [one.seed for one in request(seed=MAX_SEED, count=2).each()] == [MAX_SEED, 0]


def test_default_gpu_reservation_is_short():
    assert estimate_seconds(request()) <= 20


def test_visitor_images_are_removed_only_on_a_space(monkeypatch):
    session = create("one")
    path = Path(session.shown()["path"])
    app.forget(session)
    assert path.exists()
    monkeypatch.setattr(runtime, "ON_SPACE", True)
    app.forget(session)
    assert not path.exists()


@pytest.mark.parametrize("driver_sees_gpu, message", [(True, "driver is probably too old"), (False, "can't find one")])
def test_unusable_gpu_is_explained(monkeypatch, driver_sees_gpu, message):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(runtime, "ON_ZEROGPU", False)
    monkeypatch.setattr(runtime, "DRY_RUN", False)
    monkeypatch.setattr(runtime, "_driver_sees_gpu", lambda: driver_sees_gpu)
    with pytest.raises(SystemExit, match=message):
        runtime.memory_plan()


def test_busy_port_is_explained():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        port = other.getsockname()[1]
        other.listen()
        with pytest.raises(SystemExit, match="may already be running"):
            launch.check_port("127.0.0.1", port)
    launch.check_port("127.0.0.1", port)


@pytest.mark.parametrize(
    "total_gb, env, expected",
    [
        (33.7, {}, MemoryPlan("Q8", False)),  # 5090
        (25.3, {}, MemoryPlan("Q8", True)),  # 3090
        (16.7, {}, MemoryPlan("Q6", True)),
        (12.5, {}, MemoryPlan("Q5", True)),  # 3060
        (33.7, {"FLUXXEN_LOWVRAM": "1"}, MemoryPlan("Q8", True)),
        (25.3, {"FLUXXEN_LOWVRAM": "0", "FLUXXEN_COPY": "Q6"}, MemoryPlan("Q6", False)),
    ],
)
def test_memory_plan_suits_the_card(monkeypatch, total_gb, env, expected):
    device = SimpleNamespace(total_memory=total_gb * 1e9)
    cuda = SimpleNamespace(is_available=lambda: True, get_device_properties=lambda index: device)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(runtime, "ON_ZEROGPU", False)
    monkeypatch.setattr(runtime, "DRY_RUN", False)
    for name in ("FLUXXEN_LOWVRAM", "FLUXXEN_COPY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert runtime.memory_plan() == expected


def test_zerogpu_uses_its_own_plan(monkeypatch):
    monkeypatch.setattr(runtime, "ON_ZEROGPU", True)
    monkeypatch.setenv("FLUXXEN_COPY", "Q5")
    assert runtime.memory_plan() == ZEROGPU_PLAN


def test_shapes_suit_every_model():
    for model in MODELS.values():
        for size in ASPECTS.values():
            assert fit_size(*size, model.max_megapixels) == size


@pytest.mark.parametrize("size", [(1, 1), (1000, 1000), (5000, 5000), (100000, 300), (300, 100000), (1456, 1441)])
def test_custom_sizes_are_made_to_fit(size):
    width, height = fit_size(*size, 2.0)
    assert width % 16 == height % 16 == 0
    assert min(width, height) >= 256
    assert width * height <= 2 * 1024**2


def test_setup_choices_reach_the_image():
    session = create("a cat", model_key="flux1-dev", aspect=CUSTOM, width=700, height=1000, quality="Quality", count=3)
    assert len(session.items()) == 3
    path = session.items()[0]["path"]
    settings = read_png(path)
    assert (settings["model"], settings["steps"], settings["guidance"]) == ("flux1-dev", 50, 3.5)
    with Image.open(path) as image:
        assert image.size == (settings["width"], settings["height"]) == fit_size(700, 1000, 2.0)


@pytest.mark.parametrize("model, asked, used", [("flux1-dev", 35, 35), ("flux1-dev", 500, 60), ("flux1-schnell", 35, 12), ("flux1-schnell", None, 1)])
def test_custom_steps_stay_within_the_model(model, asked, used):
    assert steps_for(MODELS[model], CUSTOM, asked) == used


def test_stop_keeps_finished_images_and_drops_empty_slots(monkeypatch):
    images = iter([app.generate_placeholder(request()), app.generate_placeholder(request()), None])
    monkeypatch.setattr(app, "make_image", lambda *args: next(images))
    session = create("a cat", count=4)
    assert (len(session.items()), session.batch.slots) == (2, 2)


def test_stop_before_the_first_image_returns_to_the_previous_batch(monkeypatch):
    session = create("one", count=2)
    monkeypatch.setattr(app, "make_image", lambda *args: None)
    create("two", session, count=4)
    assert len(session.batches) == 1
    assert session.batch is session.batches[0]


def test_stop_button_leaves_a_message_for_the_gpu():
    session = Session()
    app.begin(session)
    assert not runtime.stop_file(session.job).exists()
    app.stop(session)
    assert runtime.stop_file(session.job).exists()


def test_stop_fills_as_steps_finish(monkeypatch):
    session, filled = Session(), []

    def make_image(request, stop_file, steps_file):
        for _ in range(request.steps):
            app.note_step(steps_file)
            filled.append(float(re.search(r"--made: ([\d.]+)%", app.show_progress(session))[1]))
        return app.generate_placeholder(request)

    monkeypatch.setattr(app, "make_image", make_image)
    create("a cat", session, count=2)
    assert filled == [12.5, 25, 37.5, 50, 62.5, 75, 87.5, 100]
    assert "--made: 0.0%" in app.show_progress(session)  # empty again once the job is over


def test_opening_an_older_image_survives_a_running_batch():
    session = create("one", count=2)
    app.begin(session)
    job = app.create(session, "two", DEFAULT_MODEL, DEFAULT_ASPECT, None, None, 3, DEFAULT_QUALITY, None, [], True, None, None)
    next(job), next(job)
    old = session.items()[-1]
    session.open(old)
    list(job)
    app.finish(session)
    assert session.shown() is old
    session.close()
    assert [item["settings"]["prompt"] for item in session.batch.items] == ["one", "one"]
    assert len(session.items()) == 5


def test_neighbouring_batches_have_different_colours():
    session = Session()
    for number in range(len(theme.BATCH_COLOURS) + 1):
        create(str(number), session)
    colours = re.findall(r"nth-child\(\d+\) .thumbnail-item { border-color: (#\w+)", theme.batch_css(session))
    assert len(colours) == len(session.batches)
    assert all(a != b for a, b in zip(colours, colours[1:]))


def test_every_style_keeps_the_prompt():
    for name, template in STYLES.items():
        assert template.count("{prompt}") == 1, name


def test_styles_stack_in_file_order_and_are_saved():
    session = create("a {cat}", styles=["Cyberpunk", "Cinematic"])
    settings = session.shown()["settings"]
    assert settings["prompt"] == "a {cat}"
    assert settings["styles"] == ["Cinematic", "Cyberpunk"]
    assert settings["final_prompt"] == apply_styles("a {cat}", ["Cinematic", "Cyberpunk"])
    assert settings["final_prompt"].startswith("a {cat}, cinematic")
    assert "cyberpunk style" in settings["final_prompt"]


def test_the_model_gets_the_final_prompt():
    assert request(styles=("Anime",)).final_prompt == apply_styles("a cat", ["Anime"])


def test_fixed_seed_is_used():
    session = create("a cat", random_seed=False, seed=42, count=2)
    assert [item["settings"]["seed"] for item in session.items()] == [42, 43]


@pytest.mark.parametrize("model, asked, used", [("flux1-dev", 5, 5), ("flux1-dev", 99, 10), ("flux1-dev", None, 3.5), ("flux1-krea-dev", None, 4.5), ("flux1-schnell", 5, 0)])
def test_guidance_suits_the_model(model, asked, used):
    session = create("a cat", model_key=model, guidance=asked)
    assert session.shown()["settings"]["guidance"] == used


@pytest.mark.parametrize(
    "choices",
    [
        dict(model_key="flux1-dev", aspect="Portrait 2:3", quality="Quality", styles=["Anime"], guidance=6.0, count=3),
        dict(model_key="flux1-krea-dev"),
        dict(model_key="flux1-dev", aspect=CUSTOM, width=640, height=960, quality=CUSTOM, custom_steps=33),
        dict(model_key="flux1-schnell"),
        dict(model_key="flux1-dev", loras=[("me/many", "many_000000500.safetensors", 0.8), ("me/one", None, -1.5)]),
    ],
)
def test_reuse_settings_makes_the_same_image(choices):
    session = create("a cat", **choices)
    original = session.items()[-1]
    session.open(original)
    values = [v.get("value") if isinstance(v, dict) else v for v in app.reuse_settings(session)][:-1]
    app.begin(session)
    list(app.create(session, *values))
    app.finish(session)
    assert session.shown()["settings"] == original["settings"]


@pytest.mark.parametrize(
    "typed, expected",
    [
        ("me/lora", ("me/lora", "")),
        (" https://huggingface.co/me/lora/ ", ("me/lora", "")),
        ("https://huggingface.co/me/lora/blob/main/sub/a.safetensors?download=true", ("me/lora", "sub/a.safetensors")),
        ("me/lora/a.safetensors", ("me/lora", "a.safetensors")),
        ("mine.safetensors", ("mine.safetensors", "mine.safetensors")),
    ],
)
def test_lora_can_be_typed_in_several_ways(typed, expected):
    assert loras.parse_source(typed) == expected


@pytest.mark.parametrize("typed", ["", "lora", "../secrets", "https://example.com/a/b", "../../a.safetensors", "a b/c"])
def test_other_lora_text_is_refused(typed):
    with pytest.raises(loras.LoraError):
        loras.choose(typed, None, 1, download=False)


def test_the_finished_file_is_chosen():
    assert REPOS["me/one"].best_file == "One.safetensors"
    assert REPOS["me/many"].best_file == "many_000003000.safetensors"


def test_loras_are_saved_and_empty_slots_skipped():
    session = create("a cat", loras=[(None, None, 1.0), ("me/many", None, 5), ("me/one", None, 0)])
    assert session.shown()["settings"]["loras"] == [
        {"source": "me/many", "file": "many_000003000.safetensors", "revision": "abc", "weight": loras.MAX_WEIGHT}
    ]


@pytest.mark.parametrize("slots", [[("me/gone", None, 1)], [("me/huge", None, 1)], [("me/one", "no.safetensors", 1)], [("me/one", None, 1)] * 2])
def test_lora_problems_are_explained(slots):
    with pytest.raises(app.gr.Error):
        create("a cat", loras=slots)


def test_lora_details_are_shown():
    files, hint, remove = app.look_up_lora("me/many")
    assert remove["visible"] and not app.look_up_lora(None)[2]["visible"]
    assert files["value"] == "many_000003000.safetensors" and files["visible"]
    assert "M4NY" in hint
    assert app.look_up_lora("me/many", "many_000000500.safetensors")[0]["value"] == "many_000000500.safetensors"
    assert "Krea-2" in app.look_up_lora("me/other")[1]
    assert app.look_up_lora("me/gone")[1].startswith("⚠")


def test_trigger_words_are_added_once():
    prompt, added = app.add_triggers("a cat", [], "me/many", None, "me/one")
    assert (prompt, added) == ("M4NY, a cat", ["M4NY"])
    assert app.add_triggers(prompt, added, "me/many") == (prompt, added)


@pytest.mark.parametrize(
    "prompt, left",
    [("M4NY, a cat", "a cat"), ("M4NY", ""), ("OTHER, M4NY, a cat", "OTHER, a cat"), ("a cat, M4NY", "a cat")],
)
def test_added_trigger_words_leave_with_their_lora(prompt, left):
    assert app.drop_triggers(prompt, ["M4NY"], None, "me/one") == (left, [])


def test_other_trigger_words_stay():
    skip = app.gr.skip()
    assert app.drop_triggers("M4NY, a cat", [], None) == (skip, skip)  # typed, not added by the button
    assert app.drop_triggers("M4NY, a cat", ["M4NY"], "me/many", None) == (skip, skip)  # still in use
    assert app.drop_triggers("a M4NY cat", ["M4NY"], None) == (skip, [])  # part of a sentence by now


def test_steps_left_over_from_another_model_are_not_an_error():
    slider = app.gr.Slider(1, 12)
    assert (slider.preprocess(28), slider.preprocess(5)) == (12, 5)


def test_steps_show_their_number():
    assert app.step_choices("flux1-dev") == [("Speed (20)", "Speed"), ("Balanced (28)", "Balanced"), ("Quality (50)", "Quality"), CUSTOM]


def test_a_batch_downloads_as_one_file():
    session = create("a cat", count=3)
    with zipfile.ZipFile(session.batch.zip) as file:
        assert file.testzip() is None
        assert file.namelist() == [Path(item["path"]).name for item in session.items()]
    assert create("a cat").batch.zip is None
    session.batch.running = True
    assert app.batch_zip(session.batch) is None


def wave(prompt, rewrite=("", "")):
    """Click the wand, and return the new prompt and what Undo remembers."""
    *_, last = app.improve(prompt, rewrite)
    return last[0].get("value"), last[-1]


def test_wand_rewrites_the_visitors_own_words():
    first, rewrite = wave("a cat")
    assert first.startswith("a cat, ") and rewrite == ("a cat", first)
    assert app.undo_improve(rewrite)[0] == "a cat"
    again, rewrite = wave(first, rewrite)
    assert again.startswith("a cat, ") and again.count("as the prompt helper") == 1  # not a rewrite of a rewrite
    assert wave(again + " at sea", rewrite)[1][0] == again + " at sea"  # an edit is the new starting point


def test_wand_failure_leaves_the_prompt_alone(monkeypatch):
    monkeypatch.setattr(app, "enhance_prompt", lambda *args: "")
    first, *_, last = app.improve("a cat", ("", ""))
    assert not first[0]["interactive"] and not first[2]["interactive"]
    assert last[0]["interactive"] and last[2]["interactive"] and "value" not in last[0]


def test_the_slot_being_made_fills_only_while_it_is_on_screen():
    session = create("one")
    app.begin(session)
    job = app.create(session, "two", DEFAULT_MODEL, DEFAULT_ASPECT, None, None, 2, DEFAULT_QUALITY, None, [], True, None, None)
    next(job), next(job)  # the first of two is done
    runtime.steps_file(session.job).write_bytes(b"." * 6)
    assert "nth-child(2) img { --slot: 50.0%" in app.show_progress(session) and "--made: 75.0%" in app.show_progress(session)
    session.open(session.items()[-1])
    assert "--slot" not in app.show_progress(session) and "--made: 75.0%" in app.show_progress(session)


@pytest.mark.parametrize(
    "raw, clean",
    [
        ('**Prompt:** "A cat on a wall."', "A cat on a wall."),
        ("A cat.\n\nIt sits on a", "A cat."),
        ('A sign says "OPEN"', 'A sign says "OPEN"'),
        ('"OPEN" glows beside "LATE"', '"OPEN" glows beside "LATE"'),
        ("a cat", "a cat"),
    ],
)
def test_helper_replies_are_tidied(raw, clean):
    assert prompt_helper.tidy(raw) == clean


def test_unwanted_sentences_are_removed():
    drop = prompt_helper.drop_unwanted
    text = 'A singer on stage. Text "ELECTRO VOTER" appears across her chest. The light is blue.'
    assert drop(text, "a singer") == "A singer on stage. The light is blue."
    assert drop(text, 'a singer, "electro voter" on her shirt') == text
    assert drop("A singer. No text appears anywhere. There are no other people. Northern light.", "a singer") == "A singer. Northern light."
    assert drop('A sign reads "OPEN LATE." It glows.', 'a sign saying "open late"') == 'A sign reads "OPEN LATE." It glows.'


def test_lost_trigger_words_are_put_back():
    keep = prompt_helper.keep_words
    assert keep("A knight.", "M4NY, a knight", ["M4NY", "xyz"]) == "M4NY, A knight."
    assert keep("A m4ny knight.", "M4NY, a knight", ["M4NY"]) == "A m4ny knight."


def test_loras_reserve_more_gpu_time():
    lora = loras.Lora("me/one", "One.safetensors", "", 1.0, "")
    assert estimate_seconds(request(loras=(lora,))) > estimate_seconds(request())


def test_the_page_recovers_after_an_error():
    after = [d for d in app.demo.fns.values() if d.fn is not None and d.fn.__name__ == "finish"]
    assert {(d.trigger_only_on_success, d.trigger_only_on_failure) for d in after} == {(True, False), (False, True)}


@pytest.mark.parametrize("driver, windows, expected", [(595, True, "cu130"), (580, False, "cu130"), (570, False, "cu129")])
def test_installer_picks_a_pytorch_the_driver_can_run(driver, windows, expected):
    assert install_packages.choose_backend(driver, windows) == expected


@pytest.mark.parametrize("driver, windows", [(576, True), (565, False)])
def test_installer_explains_an_old_driver(driver, windows):
    with pytest.raises(SystemExit, match="too old"):
        install_packages.choose_backend(driver, windows)


@pytest.mark.parametrize("output, expected", [("591.44, 16311\n", (591, 15.9)), ("570.86.10, 24576\n591.44, 8192\n", (570, 24.0)), ("No devices were found\n", None)])
def test_installer_reads_the_card(monkeypatch, output, expected):
    monkeypatch.setattr(install_packages.shutil, "which", lambda name: name)
    monkeypatch.setattr(install_packages.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=output))
    found = install_packages.find_gpu()
    assert found == expected or (found[0], round(found[1], 1)) == expected


def test_installer_leaves_the_cuda_packages_to_uv():
    names = [line.split("==")[0] for line in install_packages.packages()]
    assert "torch" in names and "diffusers" in names
    assert not any(name.startswith(("nvidia-", "cuda-", "triton")) for name in names)


def test_token_file_is_used_unless_the_variable_is_set(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "TOKEN_FILE", tmp_path / "hf_token.txt")
    monkeypatch.setenv("HF_TOKEN", "")
    launch.read_token()
    assert not os.environ["HF_TOKEN"]
    launch.TOKEN_FILE.write_text("\ufeffhf_file\r\n", encoding="utf-8")  # as Notepad may save it
    launch.read_token()
    assert os.environ["HF_TOKEN"] == "hf_file"
    monkeypatch.setenv("HF_TOKEN", "hf_variable")
    launch.read_token()
    assert os.environ["HF_TOKEN"] == "hf_variable"
