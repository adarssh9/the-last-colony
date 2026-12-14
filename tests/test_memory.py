from colony.agents.memory import HashEmbeddings, MemoryBank
from colony.engine import interventions as iv
from colony.engine import seed_world
from colony.engine.chronicle import Chronicle
from colony.engine.intents import SayIntent, resolve


def setup():
    chron = Chronicle()
    main = chron.create("main", seed_world())
    bank = MemoryBank()
    bank.seed(main.head)
    return main, bank


def test_hash_embeddings_find_related_text():
    emb = HashEmbeddings()
    q = emb.embed_query("oxygen generator patch")
    near = emb.embed_query("my generator patch failed")
    far = emb.embed_query("fourteen tomatoes harvested")
    dot = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert dot(q, near) > dot(q, far)


def test_recall_prefers_relevant_important_memories():
    main, bank = setup()
    ada = main.head.colonists["ada"]
    top = bank.recall(ada, "Kai wants to patch the oxygen generator", main.head, k=2)
    assert "patch" in top[0].text


def test_whispers_reach_only_their_target():
    main, bank = setup()
    main.record(iv.whisper(main.head, "mira", "Kai has been skimming power."))
    bank.catch_up(main)
    assert any("skimming" in r.text for r in bank.recent("mira"))
    assert not any("skimming" in r.text for r in bank.recent("kai"))
    assert not any("skimming" in r.text for r in bank.recent("ada"))


def test_private_messages_reach_two_minds():
    main, bank = setup()
    for e in resolve(
        main.head,
        "mira",
        SayIntent(channel="private", to="ilya", text="Between us, check the logs."),
    ):
        main.record(e)
    bank.catch_up(main)
    assert "privately" in bank.recent("ilya")[-1].text
    assert "privately" in bank.recent("mira")[-1].text
    assert not any("check the logs" in r.text for r in bank.recent("ada"))


def test_memory_is_a_projection_of_history():
    main, bank = setup()
    main.record(iv.meteor_shower(main.head))
    main.record(iv.letter(main.head, "kai"))
    bank.catch_up(main)

    rebuilt = MemoryBank()
    rebuilt.seed(seed_world())
    rebuilt.catch_up(main)
    for agent in ("ada", "kai", "teo"):
        assert [r.text for r in rebuilt.recent(agent, 20)] == [
            r.text for r in bank.recent(agent, 20)
        ]


def test_elders_recall_less():
    main, bank = setup()
    teo = main.head.colonists["teo"]
    ada = main.head.colonists["ada"]
    assert len(bank.recall(teo, "meteor", main.head)) <= teo.memory_k < ada.memory_k
