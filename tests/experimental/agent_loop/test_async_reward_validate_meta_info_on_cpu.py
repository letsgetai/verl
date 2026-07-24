# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU test: async reward path must forward the `validate` flag via DataProto.meta_info.

Regression test for https://github.com/volcengine/verl/issues/7121:
AgentLoopWorker._compute_score built the reward DataProto without meta_info,
so custom reward managers on the agent_loop async reward path could never
read data.meta_info.get("validate").
"""

import asyncio

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker


class _FakeRemoteMethod:
    """Mimics a ray actor remote method, capturing the DataProto it receives."""

    def __init__(self, handle: "_FakeRewardLoopHandle"):
        self._handle = handle

    async def remote(self, data):
        self._handle.captured_data = data
        return {"reward_score": 1.0, "reward_extra_info": {}}


class _FakeRewardLoopHandle:
    """Mimics a ray actor handle for a reward loop worker."""

    def __init__(self):
        self.captured_data = None
        self.compute_score = _FakeRemoteMethod(self)


def _make_minimal_worker(handle: _FakeRewardLoopHandle) -> AgentLoopWorker:
    """Build an AgentLoopWorker shell without running heavy __init__ (no config/tokenizer/ray needed)."""
    worker = AgentLoopWorker.__new__(AgentLoopWorker)
    worker.reward_loop_worker_handles = [handle]
    worker.mm_processor_kwargs = {}
    worker.processor = None  # skip multi-modal input processing
    return worker


def _make_output() -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[4, 5],
        response_mask=[1, 1],
        metrics=AgentLoopMetrics(),
    )


def _run_compute_score(validate: bool) -> _FakeRewardLoopHandle:
    handle = _FakeRewardLoopHandle()
    worker = _make_minimal_worker(handle)
    asyncio.run(worker._compute_score([_make_output()], kwargs={"raw_prompt": "test"}, validate=validate))
    return handle


def test_async_reward_forwards_validate_true():
    handle = _run_compute_score(validate=True)
    assert handle.captured_data is not None
    assert handle.captured_data.meta_info.get("validate") is True


def test_async_reward_forwards_validate_false():
    handle = _run_compute_score(validate=False)
    assert handle.captured_data is not None
    assert handle.captured_data.meta_info.get("validate") is False


def test_async_reward_validate_defaults_to_false():
    handle = _FakeRewardLoopHandle()
    worker = _make_minimal_worker(handle)
    # Call without validate argument: must default to False (training path).
    asyncio.run(worker._compute_score([_make_output()], kwargs={"raw_prompt": "test"}))
    assert handle.captured_data.meta_info.get("validate") is False
