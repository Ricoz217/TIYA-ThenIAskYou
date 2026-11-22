import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest

import TIYA.agent.agent as agent_module
import TIYA.agent.agent_skill as skill_module
from TIYA.agent.agent import BaseAgent
from TIYA.agent.agent_skill import SkillManager, SkillUninstalledError
from TIYA.agent.group_chat_agent import GroupChatAgent
from TIYA.agent.private_chat_agent import PrivateChatAgent


@pytest.mark.parametrize(("agent_class", "chat_skill", "override_level"), [
    (BaseAgent, None, None),
    (GroupChatAgent, "group_chat", None),
    (PrivateChatAgent, "private_chat", None),
    (GroupChatAgent, None, "general"),
    (PrivateChatAgent, None, "general"),
])
def test_chat_skill_visibility_matches_agent_level(tmp_path, monkeypatch, agent_class, chat_skill, override_level):
    def init_base(agent, *, host_id, data_path, agent_level="UNDEFINED", **kwargs):
        agent.display_uid = host_id
        agent.functions_default_setting = {}
        agent._functions = {}
        agent._functions_name_mapping = {}
        agent._functions_source_mapping = {}
        agent._skills = SkillManager(data_path, agent_level, agent.register_function, lambda _: None)

    monkeypatch.setattr(BaseAgent, "__init__", init_base)
    monkeypatch.setattr(GroupChatAgent, "update_config", lambda _: None)
    host = Mock(group_id="group", user_id="user", data_path=tmp_path)
    if agent_class is BaseAgent:
        agent = agent_class(host_id="generic", data_path=tmp_path)

    else:
        agent = agent_class(host=host)

    if override_level is not None:
        agent._skills.agent_level = override_level

    agent.register_prompt = Mock()
    asyncio.run(agent.before_initiate())
    agent._skills.initiate()

    chat_skills = {"group_chat", "private_chat"}
    visible = {name for entry in agent._skills.list_skills() for name in entry}
    expected = {chat_skill} if chat_skill else set()
    assert visible & chat_skills == expected
    assert "object_tools" in visible
    external = agent.list_external_tools()["external tools"]
    assert external.keys() & chat_skills == expected
    for name in chat_skills - expected:
        with pytest.raises(SkillUninstalledError):
            agent._skills.get_skill_content(name, {})

        assert isinstance(agent.load_external_tool(name, "get_single_message"), str)


def test_skill_level_filters_external_skills_and_docs_only_skills(tmp_path):
    general = SkillManager(tmp_path / "general", "general", Mock(), Mock())
    specialist = SkillManager(tmp_path / "specialist", "specialist", Mock(), Mock())
    for name, has_tools in (("docs_only", False), ("with_tools", True)):
        source = tmp_path / name
        source.mkdir()
        (source / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Example\n---\n# Example\n", encoding="utf-8")
        (source / "tools.json").write_text('{"agent_levels": ["specialist"]}', encoding="utf-8")
        if has_tools:
            tools = source / "tools"
            tools.mkdir()
            (tools / "__init__.py").write_text("def example() -> str:\n    return 'ready'\n", encoding="utf-8")

        with pytest.raises(ValueError, match=name):
            general.install_skill(str(source))

        assert not (general.skills_dir / name).exists()
        specialist.install_skill(str(source))
        assert specialist.load_skill(name)

    assert general.list_skills() == []
    assert specialist.skills["with_tools"].tools["example"]() == "ready"


def test_skill_paths_share_the_basic_ops_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manager = SkillManager(Path("agent"), "general", Mock(), Mock())
    (manager.temp_dir / "SKILL.md").write_text("---\nname: root_skill\ndescription: Example\n---\n", encoding="utf-8")
    assert manager.is_skill(".")
    assert {"root_skill": "Example"} in manager.install_skill(".")

    nested = manager.temp_dir / "my_skill"
    nested.mkdir()
    (nested / "SKILL.md").write_text("---\nname: my_skill\ndescription: Example\n---\n", encoding="utf-8")
    assert manager.is_skill("my_skill")
    assert {"my_skill": "Example"} in manager.install_skill("./my_skill")

    outside = tmp_path / "agent" / "outside"
    outside.mkdir()
    (outside / "SKILL.md").write_text("---\nname: outside\ndescription: Example\n---\n", encoding="utf-8")
    assert not manager.is_skill("../outside")
    with pytest.raises(PermissionError):
        manager.install_skill("../outside")

    assert manager.is_skill(str(outside))
    assert {"outside": "Example"} in manager.install_skill(str(outside))
    with pytest.raises(FileNotFoundError, match=r": missing$") as error:
        manager.install_skill("./missing")

    assert str(manager.temp_dir) not in str(error.value)

    reopened = SkillManager(Path("agent"), "general", Mock(), Mock())
    reopened.initiate()
    assert {"root_skill", "my_skill", "outside"} <= reopened.skills.keys()


def test_level_gate_applies_to_builtin_manual_registration(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    for name in ("skill_installer", "websearch"):
        source = bundled / name
        source.mkdir(parents=True)
        (source / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Example\n---\n# Example\n", encoding="utf-8")
        (source / "tools.json").write_text('{"agent_levels": ["specialist"]}', encoding="utf-8")

    monkeypatch.setattr(agent_module, "BASE_SKILL_DIR", bundled)
    monkeypatch.setattr(skill_module, "BASE_SKILL_DIR", bundled)
    agent = object.__new__(BaseAgent)
    agent.register_function = Mock()
    agent._websearch = Mock()
    agent._skills = SkillManager(tmp_path / "general", "general", agent.register_function, Mock())

    agent._skills.initiate()
    agent._load_websearch()

    assert agent._skills.list_skills() == []
    agent.register_function.assert_not_called()


def test_shared_external_skill_loads_in_place_for_each_allowed_agent(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    shared = tmp_path / "data" / "skill"
    source = shared / "demo"
    tools = source / "tools"
    tools.mkdir(parents=True)
    (source / "SKILL.md").write_text("---\nname: demo\ndescription: Shared demo\n---\n# Demo\n", encoding="utf-8")
    (source / "tools.json").write_text(
        '{"agent_levels": ["specialist"], "whitelist": ["ready"]}', encoding="utf-8"
    )
    (tools / "__init__.py").write_text(
        "def ready() -> str:\n    return 'ready'\n\ndef skip() -> str:\n    return 'skip'\n", encoding="utf-8"
    )
    monkeypatch.setattr(skill_module, "BASE_SKILL_DIR", bundled)
    monkeypatch.setattr(skill_module, "EXTERNAL_SKILL_DIR", shared, raising=False)

    blocked_registration = Mock()
    general = SkillManager(tmp_path / "general", "general", blocked_registration, Mock())
    general.initiate()
    assert general.list_skills() == []
    blocked_registration.assert_not_called()

    agent_path = tmp_path / "specialist"
    for _ in range(2):
        register = Mock()
        specialist = SkillManager(agent_path, "specialist", register, Mock())
        specialist.initiate()
        skill = specialist.skills["demo"]
        assert skill.root == source
        assert set(skill.tools) == {"ready"}
        assert skill.tools["ready"]() == "ready"
        assert register.call_count == 1
        assert register.call_args.kwargs["source"] == tools
        assert not (specialist.skills_dir / "demo").exists()
        with pytest.raises(PermissionError):
            specialist.uninstall_skill("demo")

    assert source.is_dir()


def test_shared_external_skills_are_fallbacks_for_existing_skill_names(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    shared = tmp_path / "data" / "skill"
    manager = SkillManager(tmp_path / "agent", "general", Mock(), Mock())
    monkeypatch.setattr(skill_module, "BASE_SKILL_DIR", bundled)
    monkeypatch.setattr(skill_module, "EXTERNAL_SKILL_DIR", shared, raising=False)
    for root, folder, name in (
        (bundled, "bundled_first", "built_in"),
        (shared, "shared_built_in", "built_in"),
        (manager.skills_dir, "local_first", "local"),
        (shared, "shared_local", "local"),
        (shared, "shared_only", "shared"),
    ):
        source = root / folder
        source.mkdir(parents=True)
        (source / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Example\n---\n# Example\n", encoding="utf-8")

    manager.initiate()

    assert manager.skills["built_in"].root == bundled / "bundled_first"
    assert manager.skills["local"].root == manager.skills_dir / "local_first"
    assert manager.skills["shared"].root == shared / "shared_only"
