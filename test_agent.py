import asyncio

import pytest

import agent as agent_module
from agent import Agent, extract_code_blocks


class TestAgent(Agent):
    __test__ = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.loop = asyncio.new_event_loop()

    def llm_says(self, reply):
        return self.loop.run_until_complete(super().llm_says(reply))


def make_agent(namespace=None):
    return TestAgent(namespace=namespace)


class FakeChat:
    """Scripted Chat: replies maps a substring expected in the incoming message to the reply to give."""

    def __init__(self, replies, cost_per_turn=0.001):
        self.replies = replies
        self.received = []
        self.context = 10
        self.cost = 0.0
        self.cost_per_turn = cost_per_turn
        self.compacted = None

    @property
    def stats(self):
        return {"context": self.context, "generated": 0, "cost": round(self.cost, 4), "seconds": 0.0}

    def compact(self, summary):
        self.compacted = summary

    async def send(self, content, role="user"):
        self.received.append(content)
        self.cost += self.cost_per_turn
        for query, response in self.replies.items():
            if query in content:
                return response
        raise KeyError(f"no scripted reply matches: {content!r}")


def test_AgentRuntime_WhenReplyHasNoBlockAndNothingRuns_ConversationIsOver():
    agent = make_agent()

    assert agent.llm_says("The answer is 42.") is None


def test_AgentRuntime_WhenBlockPrints_OutputComesBackToLLM():
    agent = make_agent()

    answer = agent.llm_says('<run_code>\nprint("hello")\n</run_code>')

    assert "<run_code_result id=b1" in answer
    assert "hello" in answer


def test_AgentRuntime_WhenBlockRaises_TracebackComesBackToLLM():
    agent = make_agent()

    answer = agent.llm_says('<run_code>\nraise ValueError("boom")\n</run_code>')

    assert "ValueError: boom" in answer


def test_AgentRuntime_WhenBlocksRunInSequence_NamespacePersists():
    agent = make_agent()

    agent.llm_says('<run_code>\nx = 41\n</run_code>')
    answer = agent.llm_says('<run_code>\nprint(x + 1)\n</run_code>')

    assert "42" in answer


def test_AgentRuntime_WhenBlockUsesTopLevelAwait_RunsToCompletion():
    agent = make_agent()

    answer = agent.llm_says('<run_code>\nawait asyncio.sleep(0)\nprint("awaited")\n</run_code>')

    assert "awaited" in answer


def test_AgentRuntime_WhenBlockExceedsTimeout_LLMSeesTimedOut():
    agent = make_agent()

    answer = agent.llm_says('<run_code timeout=0.2s>\nawait asyncio.sleep(5)\n</run_code>')

    assert "[timed out]" in answer


def test_AgentRuntime_WhenObjectInNamespace_BlockCanCallIt():
    def double(n):
        return n * 2

    agent = make_agent({"double": double})

    answer = agent.llm_says('<run_code>\nprint(double(21))\n</run_code>')

    assert "42" in answer


def test_AgentRuntime_WhenTwoBlocksInOneReply_ResultsArriveAsEachFinishes():
    agent = make_agent()

    first = agent.llm_says('<run_code>\nprint("fast")\n</run_code>\n'
                           '<run_code>\nawait asyncio.sleep(0.3)\nprint("slow")\n</run_code>')
    second = agent.llm_says("Waiting for the slow block.")

    assert "fast" in first
    assert "slow" not in first
    assert "slow" in second


def test_AgentRuntime_WhenSameIdLaunchedTwice_SecondGetsErrorWithoutRestart():
    agent = make_agent()

    first = agent.llm_says('<run_code id=a timeout=5s>\nawait asyncio.sleep(0.3)\nprint("first done")\n</run_code>\n'
                           '<run_code id=a>\nprint("second")\n</run_code>')
    second = agent.llm_says("Waiting for a.")

    assert "<error id=a>" in first
    assert "first done" in second
    assert "second" not in second


def test_AgentRuntime_WhenMonitorSet_LLMSeesRunningUpdateThenResult():
    agent = make_agent()

    update = agent.llm_says('<run_code monitor=0.3s>\nawait asyncio.sleep(0.5)\nprint("finished")\n</run_code>')
    result = agent.llm_says("Still waiting.")

    assert "<running id=b1" in update
    assert "finished" in result


def test_AgentRuntime_WhenSteeredBetweenTurns_NoteArrivesWithNextEvents():
    agent = make_agent()
    agent.steer("focus on item 3")

    answer = agent.llm_says('<run_code>\nprint("hi")\n</run_code>')

    assert "<steer>focus on item 3</steer>" in answer


def test_AgentRuntime_WhenRunAgentTagGiven_StartsSubAgentAndReturnsResult(monkeypatch):
    def fake_create_agent(functions=None, namespace=None, display=None, role="", parent_roles=None, depth=0, max_depth=3, name="main", context="", model=None):
        assert namespace == {"tool_value": 21}
        assert role == "worker role"
        assert parent_roles
        return Agent(chat=FakeChat({"Use the tool": "child done"}), namespace=namespace, display=display, role=role, parent_roles=parent_roles, depth=depth, max_depth=max_depth, name=name, context=context)

    parent = make_agent({"tool_value": 21})
    monkeypatch.setattr(agent_module, "create_agent", fake_create_agent)

    answer = parent.llm_says('<run_agent name=scout namespace=tool_value role="worker role">Use the tool</run_agent>')

    assert "<agent_result name=scout" in answer
    assert "child done" in answer


def test_Agent_WhenTaskSolvedImmediately_ReturnsFinalAnswer():
    fake = FakeChat({"task": "The answer is 42."})

    result = asyncio.run(Agent(chat=fake).run("task"))

    assert result == "The answer is 42."
    assert len(fake.received) == 1


def test_Agent_WhenTurnEnds_StatusNoteReportsContextAndSpend():
    fake = FakeChat({
        "task": '<run_code>\nx = 1\n</run_code>',
        "<run_code_result": "Done.",
    }, cost_per_turn=0.002)

    asyncio.run(Agent(chat=fake).run("task"))

    assert "<status context_tokens=10 spent=$0.0020/>" in fake.received[1]


def test_Agent_WhenBlockCallsCompactKnowledge_ChatReceivesSummary():
    fake = FakeChat({
        "task": '<run_code>\nself.compact_knowledge("all I know")\n</run_code>',
        "<run_code_result": "Done.",
    })

    asyncio.run(Agent(chat=fake).run("task"))

    assert fake.compacted == "all I know"


def test_Agent_WhenMaxMessagesReached_RaisesRuntimeError():
    looping_block = '<run_code>\nx = 1\n</run_code>'
    fake = FakeChat({"task": looping_block, "<run_code_result": looping_block})

    with pytest.raises(RuntimeError, match="unfinished"):
        asyncio.run(Agent(chat=fake).run("task", max_messages=3))


def test_Agent_WhenStartedAsSubAgent_ReportsResultAndCanBeRetasked():
    async def scenario():
        parent = Agent()
        child = Agent(chat=FakeChat({"first": "one", "second": "two"}), name="sub")
        child.start_task("first", monitor=None, on_progress=parent.on_progress, supervisor=parent)
        parent.sub_agents.append(child)

        first = await parent.llm_says("Waiting for sub.")
        assert child.result() == "one"

        child.new_task("second")
        second = await parent.llm_says("Waiting for sub again.")
        assert child.result() == "two"

        assert "<agent_result name=sub" in first
        assert "one" in first
        assert "<agent_result name=sub" in second
        assert "two" in second

    asyncio.run(scenario())


def test_ExtractCodeBlocks_WhenAttributesGiven_ParsesIdTimeoutAndProgress():
    blocks = extract_code_blocks('<run_code id=a timeout=30s monitor=5s>\nprint(1)\n</run_code>')

    assert blocks[0].id == "a"
    assert blocks[0].timeout == 30
    assert blocks[0].monitor == 5


def test_AgentRuntime_WhenRunCodeAttributeMalformed_NotifiesAgentInsteadOfCrashing():
    agent = make_agent()

    answer = agent.llm_says('<run_code monitor="5p">\nprint("ran")\n</run_code>')

    assert "<error>" in answer
    assert "ran" not in answer


def test_AgentRuntime_WhenAttributeMalformedThenCorrected_NextReplyRunsNormally():
    agent = make_agent()

    agent.llm_says('<run_code monitor="5p">\nprint("nope")\n</run_code>')
    answer = agent.llm_says('<run_code monitor="5s">\nprint("fixed")\n</run_code>')

    assert "fixed" in answer


def test_ExtractCodeBlocks_WhenNoAttributes_UsesDefaultTimeout():
    blocks = extract_code_blocks("<run_code>\nprint(1)\n</run_code>")

    assert blocks[0].id.startswith("b")
    assert blocks[0].timeout == 10
    assert blocks[0].monitor is None


def test_ExtractCodeBlocks_WhenSeveralBlocks_ReturnsAllInOrder():
    blocks = extract_code_blocks("<run_code>\nprint(1)\n</run_code>\ntext\n<run_code>\nprint(2)\n</run_code>")

    assert len(blocks) == 2
    assert "print(2)" in blocks[1].code


def test_ExtractCodeBlocks_WhenPlainText_ReturnsEmpty():
    assert extract_code_blocks("Just waiting for results.") == []


def test_ExtractCodeBlocks_WhenTagsMentionedInline_IgnoresThem():
    blocks = extract_code_blocks('Review the `<run_code>` and `<run_agent>` contracts.\n<run_code>\nprint(1)\n</run_code>')

    assert len(blocks) == 1
    assert blocks[0].code.strip() == "print(1)"


def test_ExtractAgents_WhenRunAgentTagGiven_ParsesAttributesAndTask():
    agents = Agent.find_all('<run_agent name=scout namespace="http_get, download" role="read pages" monitor=5s>Read this</run_agent>')

    assert len(agents) == 1
    assert agents[0].name == "scout"
    assert agents[0].namespace_names == ["http_get", "download"]
    assert agents[0].role == "read pages"
    assert agents[0].monitor == "5s"
    assert agents[0].assignment == "Read this"


def test_ExtractAgents_WhenTagsMentionedInline_IgnoresThem():
    agents = Agent.find_all('Review the `<run_agent>` contract.\n<run_agent name=scout>Read this</run_agent>')

    assert len(agents) == 1
    assert agents[0].assignment == "Read this"
